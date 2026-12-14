"""Check that model selection and filter calibration use the same original pixels."""

import json
import os
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
import tifffile

from cellmatchr import model_wizard_compute as wizard
from cellmatchr import model_wizard_archive as archives
from cellmatchr import parameter_wizard_compute as parameters
from cellmatchr.config import DEFAULT_CONFIG, channel_model_groups, channel_model_passes, channel_model_run_identity
from cellmatchr.launcher import CellMatchrLauncher, _model_wizard_options
from cellmatchr.model_wizard import ModelWizard


class ModelWizardTests(unittest.TestCase):
    def test_channel_profiles_group_all_channels_for_each_model(self):
        cfg = dict(DEFAULT_CONFIG, seg_channels="2,0,1,2", seg_per_channel_models_enabled=True,
                   seg_per_channel_models={
                       "2": {"seg_backend": "microsam2", "seg_microsam2_preprocess_mode": "local_bg_subtract"},
                       "0": {"seg_backend": "cellpose", "seg_preprocess_mode": "native"},
                       "1": {"seg_backend": "microsam2", "seg_microsam2_preprocess_mode": "local_bg_subtract"},
                   })
        groups = channel_model_groups(cfg)
        self.assertEqual([channels for channels, _ in groups], [[2, 1], [0]])
        self.assertEqual(channel_model_run_identity(cfg, groups)["channels"], [2, 0, 1])
        self.assertEqual(groups[0][1]["seg_microsam2_preprocess_mode"], "local_bg_subtract")
        self.assertEqual(groups[1][1]["seg_preprocess_mode"], "native")
        self.assertEqual(channel_model_groups(dict(cfg, seg_channels="2")), [])
        cfg["seg_per_channel_models"]["1"]["seg_microsam2_preprocess_mode"] = "native"
        passes = channel_model_passes(channel_model_groups(cfg))
        self.assertEqual([list(model_pass) for model_pass in passes], [[2, 1], [0]])
        self.assertEqual(passes[0][2]["seg_microsam2_preprocess_mode"], "local_bg_subtract")
        self.assertEqual(passes[0][1]["seg_microsam2_preprocess_mode"], "native")

    def test_all_preprocessing_results_survive_reopening_without_automatic_suggestions(self):
        run = self.root / "preprocessing"
        run.mkdir()
        raw = np.zeros((64, 64), dtype=np.uint16)
        raw[21:29, 21:29] = 900
        source = run / "source.tif"
        tifffile.imwrite(source, raw)
        settings = {"seg_backend": "microsam2", "seg_microsam2_preprocess_mode": "native"}

        def simulate_worker(command, **_):
            plan_path = Path(command[-1])
            plan = json.loads(plan_path.read_text())
            results = []
            for index, variant in enumerate(plan["variants"]):
                labels = np.zeros_like(raw)
                labels[21:29, 21:29] = 1
                path = plan_path.parent / f"labels-{index}.tif"
                overlay = plan_path.parent / f"overlay-{index}.png"
                tifffile.imwrite(path, labels)
                count = wizard._overlay(raw, path, overlay)
                results.append({**variant, "raw": str(source), "labels": str(path),
                                "overlay": str(overlay), "count": count})
            wizard.write_json(plan_path.parent / "results.json", results)

        request = dict(config=self.cfg, brightfield=False, source={"path": str(source)},
                       box=[0, 0, 64, 64], models=[("SAM2", settings)], compare_preprocessing=True)
        with patch.object(wizard.subprocess, "run", side_effect=simulate_worker) as start:
            wizard.compare(request, run)
        start.assert_called_once()
        results = json.loads((run / "progress.json").read_text())["results"]
        self.assertGreater(len(results), 2)
        self.assertFalse(any("suggested" in result for result in results))
        alternate = next(item for item in results if item["preprocessing"] == "native")
        comparison = {"original": str(run / "original.png"), "results": results,
                      "models": {item["name"]: item["settings"] for item in results}, "box": request["box"],
                      "channel": 0, "preview": {"sample": "fixture", "brightfield": False,
                                                "source_path": wizard.file_identity(source), "scene": None}}
        folder = run / "archive"
        archives.capture(folder, comparison, alternate, alternate["settings"], None)
        restored = archives.load(folder)
        self.assertEqual(restored["models"][restored["chosen"]]["seg_microsam2_preprocess_mode"], "native")
        self.assertEqual([item["preprocessing"] for item in restored["results"]],
                         [item["preprocessing"] for item in results])

    def test_microsam_fallback_checks_mirror_hash_and_reuses_cache(self):
        import pooch
        import requests
        from cellmatchr import model_download

        encoder = b"encoder bytes"
        decoder = b"decoder bytes"
        files = {"vit_b_lm": encoder, "vit_b_lm_decoder": decoder}
        primary = "https://primary.example/"
        mirror = "https://mirror.example/"
        mirrors = {name: mirror + name for name in files}
        primary_hashes = {name: f"md5:{hashlib.md5(data).hexdigest()}" for name, data in files.items()}
        mirror_hashes = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}

        with tempfile.TemporaryDirectory() as folder:
            registry = pooch.create(path=folder, base_url=primary, registry=primary_hashes)
            attempts = []

            def download(url, output, _registry):
                attempts.append(url)
                if url.startswith(primary):
                    raise requests.ConnectionError("connection refused")
                Path(output).write_bytes(files[url.rsplit("/", 1)[-1]])

            with (patch.object(model_download, "MICROSAM_MIRRORS", mirrors),
                  patch.object(model_download, "MICROSAM_MIRROR_SHA256", mirror_hashes),
                  patch.object(pooch, "HTTPDownloader", return_value=download)):
                for name, expected in files.items():
                    path = Path(model_download.fetch_microsam_weight(registry, name))
                    self.assertEqual(path.read_bytes(), expected)
                    self.assertEqual(model_download.fetch_microsam_weight(registry, name), str(path))
                self.assertEqual(attempts, [primary + "vit_b_lm", mirror + "vit_b_lm",
                                            primary + "vit_b_lm_decoder", mirror + "vit_b_lm_decoder"])
                self.assertEqual(registry.get_url("vit_b_lm"), primary + "vit_b_lm")

                (registry.abspath / "vit_b_lm").unlink()
                mirror_hashes["vit_b_lm"] = hashlib.sha256(b"different bytes").hexdigest()
                with self.assertRaisesRegex(RuntimeError, "Import Micro-SAM weights"):
                    model_download.fetch_microsam_weight(registry, "vit_b_lm")
                self.assertFalse((registry.abspath / "vit_b_lm").exists())

    def test_parameter_wizard_no_pick_leaves_launcher_filter_controls_alone(self):
        launcher = CellMatchrLauncher.__new__(CellMatchrLauncher)
        launcher.config = dict(self.cfg, project_output_folder=str(self.root),
                               seg_min_object_size=70, seg_per_channel_filters_enabled=False)
        launcher.root = Mock()
        launcher.root.after.side_effect = lambda _delay, callback, *args: callback(*args)
        launcher._is_running = Mock(return_value=False)
        launcher._sync_vars_to_config = Mock()
        launcher._matching_model_preview = Mock(return_value={"channel": 1, "manifest": "cached.json",
                                                              "box": [0, 0, 16, 16]})
        launcher._track_proc = Mock()
        launcher._wizard_status = Mock()
        launcher._wizard_btn = Mock()
        launcher._wizard_progress = Mock()
        launcher._per_ch_filt_enabled = Mock()
        launcher._toggle_per_ch_filters = Mock()
        process = Mock(stdout=[], returncode=0)
        with (patch("cellmatchr.launcher.save_config"), patch("cellmatchr.launcher.save_project_config"),
              patch("cellmatchr.launcher.load_config", return_value=dict(launcher.config)),
              patch("cellmatchr.launcher.subprocess.Popen", return_value=process) as launch,
              patch("cellmatchr.launcher.threading.Thread",
                    side_effect=lambda target, daemon: SimpleNamespace(start=target))):
            launcher._launch_parameter_wizard()
        self.assertEqual(launch.call_count, 2)
        self.assertEqual(launch.call_args_list[0].args[0][-2:], ["--reuse-manifest", "cached.json"])
        launcher._per_ch_filt_enabled.set.assert_not_called()
        launcher._toggle_per_ch_filters.assert_not_called()
        self.assertEqual(launcher.config["seg_min_object_size"], 70)
        self.assertEqual(launcher._wizard_status.config.call_args.kwargs["text"], "Filter settings unchanged.")

    def test_confirming_a_preview_applies_exact_settings_and_can_retry_failure(self):
        dialog = ModelWizard.__new__(ModelWizard)
        result = {"name": "Micro-SAM"}
        settings = {"seg_backend": "microsam", "seg_model_type": "vit_b_lm"}
        dialog.applying = False
        dialog._selected_result = dialog._selected_tile = None
        dialog.comparison_results = [result]
        dialog.result_models = {result["name"]: settings}
        dialog.job = Path("comparison")
        dialog.box = (0, 0, 32, 32)
        dialog.channel = SimpleNamespace(get=lambda: "0")
        dialog.preview = {}
        for control in ("primary", "change_button", "close_button", "status"):
            setattr(dialog, control, Mock())
        dialog.apply_model = Mock()
        dialog.close = Mock()

        dialog._apply_selection()
        dialog.apply_model.assert_not_called()
        tile = Mock()
        dialog._select_result(tile, result)
        dialog.apply_model.assert_not_called()
        tile.itemconfigure.assert_called_once_with("selection", state="normal")
        dialog._apply_selection()
        self.assertTrue(dialog.applying)
        self.assertEqual(dialog.apply_model.call_args.args[:2], (settings, result))
        dialog._apply_selection()
        dialog.apply_model.assert_called_once()
        dialog.close.assert_not_called()
        dialog.apply_model.call_args.args[-1]("Preview could not be written")
        self.assertFalse(dialog.applying)
        dialog.close.assert_not_called()
        self.assertIn("Preview could not be written", dialog.status.configure.call_args.kwargs["text"])

        dialog._apply_selection()
        dialog.apply_model.call_args.args[-1]()
        dialog.close.assert_called_once()

    def test_patch_move_skips_redraw_and_resize_coalesces_events(self):
        dialog = ModelWizard.__new__(ModelWizard)
        dialog.window = Mock()
        dialog.window.after.side_effect = ("first", "last")
        dialog._patch_redraw_job = None
        dialog._rendered_canvas_sizes = ((400, 400), (400, 400))
        dialog._canvas_sizes = Mock(return_value=dialog._rendered_canvas_sizes)
        dialog._redraw_patch = Mock()

        dialog._schedule_patch_redraw()
        dialog.window.after.assert_not_called()
        dialog._canvas_sizes.return_value = ((410, 410), (410, 410))
        dialog._schedule_patch_redraw()
        dialog._canvas_sizes.return_value = ((420, 420), (420, 420))
        dialog._schedule_patch_redraw()
        dialog.window.after_cancel.assert_called_once_with("first")
        dialog.window.after.call_args.args[-1]()
        dialog._redraw_patch.assert_called_once()

    def test_scroll_from_download_toplevel_leaves_main_canvas_unchanged(self):
        app = CellMatchrLauncher.__new__(CellMatchrLauncher)
        app.root = object()
        app._canvas = Mock()
        for window in (object(), app.root):
            widget = SimpleNamespace(winfo_toplevel=lambda: window)
            app._on_scroll(SimpleNamespace(widget=widget, num=5, delta=0))
        app._canvas.yview_scroll.assert_called_once_with(2, "units")

    def test_download_size_and_file_stages_are_labelled(self):
        from cellmatchr.model_download import model_choice_label, model_stage

        self.assertIn("626 MB", model_choice_label(
            "micro-SAM2 · hvit_b_cells",
            {"seg_backend": "microsam2", "seg_microsam2_model": "hvit_b_cells"}))
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "download.log"
            log.write_text("Downloading file 'hvit_b_cells'\n100%|####\n"
                           "Downloading file 'hvit_b_cells_decoder'\n 3%|#\n")
            self.assertIn("decoder (file 2 of 2) (3%)", model_stage(log))
            log.write_text("[MODEL] Downloading hvit_b_cells encoder (file 1 of 2) — 60% (0.8 MB/s)\n",
                           encoding="utf-8")
            self.assertEqual(model_stage(log), "Downloading hvit_b_cells encoder (file 1 of 2) — 60% (0.8 MB/s)")

    def test_model_status_and_verified_offline_import(self):
        import hashlib
        import tempfile
        from cellmatchr.model_download import import_microsam_weights, model_stage
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights = root / "weights.pt"
            decoder = root / "decoder.pt"
            weights.write_bytes(b"upstream weight")
            decoder.write_bytes(b"upstream decoder")
            names = ["vit_t_lm", "vit_t_lm_decoder"]
            registry = SimpleNamespace(abspath=root / "cache", registry={
                name: hashlib.sha256(file.read_bytes()).hexdigest()
                for name, file in zip(names, (weights, decoder))})
            with patch("cellmatchr.model_download.microsam_weights", return_value=(registry, names)):
                with self.assertRaisesRegex(ValueError, "published checksum"):
                    import_microsam_weights(names[0], [weights])
                self.assertFalse((registry.abspath / names[0]).exists())
                import_microsam_weights(names[0], [decoder, weights])
            self.assertEqual((registry.abspath / names[0]).read_bytes(), weights.read_bytes())
            log = root / "run.log"
            log.write_text("[MODEL] Downloading weights\n 42%|####\n")
            self.assertEqual(model_stage(log), "Downloading weights (42%)")

    def test_download_inventory_uses_each_cache_and_requires_all_weight_files(self):
        from cellmatchr.model_download import model_is_downloaded

        cases = [
            ("microsam", "seg_model_type", "vit_b_lm", "sam/models/vit_b_lm", "sam/models/vit_b_lm_decoder"),
            ("microsam2", "seg_microsam2_model", "hvit_b_cells",
             "sam2/model-cache/models/hvit_b_cells", "sam2/model-cache/models/hvit_b_cells_decoder"),
            ("microsam2", "seg_microsam2_model", "hvit_b", "sam2/model-cache/models/hvit_b", ""),
            ("cellpose", "seg_cellpose_variant", "cpsam", "cellpose/models/cpsam", ""),
            ("cellpose", "seg_cellpose_variant", "cyto2", "legacy/models/cyto2torch_0", ""),
        ]
        env = {"MICROSAM_CACHEDIR": str(self.root / "sam"),
               "CELLMATCHR_MICROSAM2_HOME": str(self.root / "sam2"),
               "CELLPOSE_LOCAL_MODELS_PATH": str(self.root / "cellpose" / "models"),
               "CELLMATCHR_LEGACY_CELLPOSE_HOME": str(self.root / "legacy"),
               "KERAS_HOME": str(self.root / "keras")}
        with patch.dict(os.environ, env):
            for backend, key, model, checkpoint, decoder in cases:
                with self.subTest(model=model):
                    settings = {"seg_backend": backend, key: model}
                    self.assertFalse(model_is_downloaded(settings))
                    path = self.root / checkpoint
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(b"checkpoint")
                    if decoder:
                        self.assertFalse(model_is_downloaded(settings))
                        (self.root / decoder).write_bytes(b"")
                        self.assertFalse(model_is_downloaded(settings))
                        (self.root / decoder).write_bytes(b"decoder")
                    self.assertTrue(model_is_downloaded(settings))

            stardist = {"seg_backend": "stardist"}
            archive = self.root / "keras/models/StarDist2D/2D_versatile_fluo/2D_versatile_fluo.zip"
            archive.parent.mkdir(parents=True)
            archive.write_bytes(b"incomplete archive")
            self.assertFalse(model_is_downloaded(stardist))
            with ZipFile(archive, "w") as complete:
                complete.writestr("weights_best.h5", b"weights")
            self.assertTrue(model_is_downloaded(stardist))

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.inputs = self.root / "inputs"
        self.inputs.mkdir()
        self.crop = self.root / "crop"
        self.crop.mkdir()
        self.cfg = dict(DEFAULT_CONFIG, input_type="vsi", input_root_folder=str(self.inputs),
                        project_output_folder=str(self.root), seg_channels="1")
        self.source = self.inputs / "slide.tif"
        self.pixels = np.arange(2*51*60, dtype=np.uint16).reshape((2, 51, 60))
        tifffile.imwrite(self.source, self.pixels, photometric="minisblack",
                         metadata={"axes": "CYX"})

    def test_crop_maps_original_channel_and_clamps_at_edge(self):
        wizard.prepare(self.cfg, self.crop)
        data = json.loads((self.crop / "preview.json").read_text())
        source = data["channels"]["1"]
        box = wizard.crop_box(59, 2, 32, source["width"], source["height"])
        self.assertEqual(box, (28, 0, 60, 32))
        np.testing.assert_array_equal(wizard.patch_pixels(source, box),
                                      self.pixels[1, :32, 28:60])
        self.assertFalse(list(self.crop.glob("*.tif")))
        self.assertEqual(wizard.calibration_box(box, 60, 51), (0, 0, 60, 51))
        self.assertEqual(wizard.calibration_box((42, 0, 60, 16), 60, 51), (24, 0, 60, 32))

    def test_float_comparison_and_calibration_do_not_reuse_truncated_pixels(self):
        pixels = self.pixels.astype(np.float32) / 16 - 300
        tifffile.imwrite(self.source, pixels, photometric="minisblack", metadata={"axes": "CYX"})
        wizard.prepare(self.cfg, self.crop)
        preview = json.loads((self.crop / "preview.json").read_text())
        box = (0, 0, 60, 51)
        patch = wizard.patch_pixels(preview["channels"]["1"], box)
        np.testing.assert_array_equal(patch, pixels[1])
        self.assertEqual(patch.dtype, np.float32)

        calibration = self.root / "calibration"
        calibration.mkdir()
        old = self.crop / "old_raw.tif"
        tifffile.imwrite(old, np.zeros(patch.shape, np.uint16))
        reused = {1: {"raw": str(old)}}
        channels, _, _ = parameters._prepare_calibration_patch(
            str(self.source), None, "slide", str(calibration), [1],
            {"channel": 1, "box": box}, reused, brightfield=False, native_color=False,
        )
        self.assertFalse(reused)
        saved = tifffile.imread(channels[1])
        self.assertEqual(saved.dtype, np.float32)
        np.testing.assert_array_equal(saved, pixels[1])

    def test_brightfield_crop_keeps_original_planar_rgb(self):
        self.cfg["slide_signal_type"] = "brightfield"
        stained = np.stack([self.pixels[0] + delta for delta in (0, 500, 1000)])
        tifffile.imwrite(self.source, stained, photometric="minisblack",
                         metadata={"axes": "CYX"}, compression="zlib")
        wizard.prepare(self.cfg, self.crop)
        data = json.loads((self.crop / "preview.json").read_text())
        preview = wizard.patch_pixels(data["channels"]["0"], (12, 11, 38, 37))
        np.testing.assert_array_equal(preview, np.moveaxis(stained[:, 11:37, 12:38], 0, -1))
        calibration = self.root / "calibration"
        calibration.mkdir()
        reused = {0: {"model_preview": True}}
        channels, rgb_path, native = parameters._prepare_calibration_patch(
            str(self.source), None, "slide", str(calibration), [0],
            {"channel": 0, "box": [14, 12, 30, 28]}, reused, True, True)
        self.assertFalse(reused)
        np.testing.assert_array_equal(native, np.moveaxis(stained[:, 4:36, 6:38], 0, -1))
        np.testing.assert_array_equal(tifffile.imread(rgb_path), native)
        np.testing.assert_array_equal(tifffile.imread(channels[0]), parameters.seg._brightfield_gray(native, "YXS"))

    def test_calibration_reuses_prediction_if_preview_already_covers_image(self):
        config = self.root / "settings.json"
        config.write_text(json.dumps(self.cfg))
        labels = self.root / "labels.tif"
        raw = self.root / "raw.tif"
        tifffile.imwrite(raw, self.pixels[1])
        tifffile.imwrite(labels, np.zeros_like(self.pixels[1]))
        entry = {"channel": 1, "raw": str(raw), "labels": str(labels), "model_preview": True}
        cached = self.root / "reuse.json"
        cached.write_text(json.dumps({
            "channels": [entry], "comparison": {"channel": 1, "box": [0, 0, 60, 51],
                                                 "source": wizard.file_identity(self.source), "scene": None},
        }))
        target = self.root / "calibration"
        with (patch.object(parameters, "_setup_backend") as setup,
              patch.object(parameters.seg, "segment_by_tiling") as predict,
              patch("sys.argv", ["wizard", "--config", str(config), "--out-dir", str(target),
                                 "--reuse-manifest", str(cached)])):
            parameters.main()
        setup.assert_not_called()
        predict.assert_not_called()
        manifest = json.loads((target / "parameter_wizard_manifest.json").read_text())
        self.assertEqual(manifest["channels"], [entry])

    def test_calibration_loads_a_missing_channel_from_the_next_sample(self):
        first_plane = self.pixels[0]
        tifffile.imwrite(self.source, first_plane, photometric="minisblack")
        second = self.source.with_name("zz_multichannel.tif")
        tifffile.imwrite(second, self.pixels, photometric="minisblack", metadata={"axes": "CYX"})
        config = self.root / "settings.json"
        config.write_text(json.dumps(dict(self.cfg, seg_channels="0,1,5")))
        target = self.root / "calibration"
        with (patch.object(parameters, "_setup_backend", return_value=(None,) * 5),
              patch.object(parameters.seg, "segment_by_tiling",
                           side_effect=lambda _p, _s, pixels, *a, **kw: np.zeros_like(pixels)),
              patch("sys.argv", ["wizard", "--config", str(config), "--out-dir", str(target)])):
            parameters.main()
        entries = json.loads((target / "parameter_wizard_manifest.json").read_text())["channels"]
        self.assertEqual([entry["channel"] for entry in entries], [0, 1, 5])
        np.testing.assert_array_equal(tifffile.imread(entries[0]["raw"]), first_plane)
        np.testing.assert_array_equal(tifffile.imread(entries[1]["raw"]), self.pixels[1])
        self.assertEqual(entries[1]["sample"], second.stem)
        self.assertIsNone(entries[2]["raw"])

    def test_fluorescence_slide_calibrates_each_selected_plane_in_order(self):
        from cellmatchr.vsi_converter import write_multichannel_tiff

        third_plane = self.pixels[0, ::-1] + 12000
        pixels = np.concatenate((self.pixels, third_plane[None]))
        write_multichannel_tiff(str(self.source), np.moveaxis(pixels, 0, -1), brightfield=False)
        config = self.root / "settings.json"
        config.write_text(json.dumps(dict(self.cfg, slide_signal_type="fluorescence", seg_channels="2,0")))
        target = self.root / "calibration"
        seg = parameters.seg
        with (patch.object(parameters, "_setup_backend", return_value=(None,) * 5),
              patch.object(seg, "_free_memory"),
              patch.object(seg, "segment_by_tiling", return_value=np.zeros_like(third_plane)) as predict,
              patch("sys.argv", ["wizard", "--config", str(config), "--out-dir", str(target)])):
            parameters.main()

        manifest = json.loads((target / "parameter_wizard_manifest.json").read_text())
        self.assertEqual(manifest["slide_signal_type"], "fluorescence")
        self.assertEqual([channel["channel"] for channel in manifest["channels"]], [2, 0])
        self.assertEqual(predict.call_count, 2)
        for call, entry in zip(predict.call_args_list, manifest["channels"]):
            expected = pixels[entry["channel"]]
            np.testing.assert_array_equal(call.args[2], expected)
            np.testing.assert_array_equal(tifffile.imread(entry["raw"]), expected)

    def test_model_failure_preserves_success_and_cache_paths(self):
        wizard.prepare(self.cfg, self.crop)
        preview = json.loads((self.crop / "preview.json").read_text())
        run = self.root / "run"
        run.mkdir()
        choices, defaults = _model_wizard_options(self.cfg)
        request = {"config": self.cfg, "source": preview["channels"]["1"], "box": [14, 12, 30, 28],
                   "brightfield": False, "models": [(label, choices[label]) for label in defaults]}
        seen = []

        def fake_run(command, stdout, **_kwargs):
            config = json.loads(Path(command[-1]).read_text())
            seen.append(config["seg_backend"])
            expected_preprocess = ("raw_percentile" if config["seg_backend"] == "cellpose"
                                   else self.cfg["seg_preprocess_mode"])
            self.assertEqual(config["seg_preprocess_mode"], expected_preprocess)
            if config["seg_backend"] == "stardist":
                stdout.write(b"No module named 'stardist'")
                return subprocess.CompletedProcess(command, 1)
            self.assertEqual(config["seg_min_object_size"], 0)
            self.assertFalse(config["seg_per_channel_filters_enabled"])
            raw = tifffile.imread(Path(config["input_root_folder"]) / "patch.tif")
            np.testing.assert_array_equal(raw, self.pixels[1, 12:28, 14:30])
            out = Path(config["output_root_folder"]) / "patch"
            out.mkdir(parents=True)
            labels = np.zeros_like(raw)
            labels[5:12, 6:13] = 1
            tifffile.imwrite(out / "patch_split_ch0.tif", raw)
            tifffile.imwrite(out / "patch_predict_original_ch0_model.tif", labels)
            return subprocess.CompletedProcess(command, 0)

        with patch.object(wizard.subprocess, "run", side_effect=fake_run):
            wizard.compare(request, run)
        progress = json.loads((run / "progress.json").read_text())
        self.assertEqual(seen, ["microsam", "microsam2", "cellpose", "stardist"])
        self.assertEqual(progress["total"], 4)
        self.assertEqual(progress["current"], "")
        first, *_, last = progress["results"]
        self.assertEqual(first["count"], 1)
        self.assertIn("Open the log", last["error"])
        self.assertIn("No module named 'stardist'", Path(last["log"]).read_text())

        launcher = object.__new__(CellMatchrLauncher)
        launcher.config = self.cfg
        comparison = {"original": str(run / "original.png"), "results": progress["results"],
                      "models": choices, "box": request["box"], "channel": 1, "preview": preview}
        launcher._cache_selected_model_preview(choices[defaults[0]], first, 1, preview, comparison)
        self.addCleanup(launcher._model_preview_cache["directory"].cleanup)
        self.assertIsNone(launcher._matching_model_preview(self.cfg, {0}))
        self.assertIsNone(launcher._matching_model_preview(dict(self.cfg, seg_model_type="vit_l"), {1}))
        self.assertIsNotNone(launcher._matching_model_preview(dict(self.cfg, seg_min_object_size=500), {1}))

        # Every requested channel uses the enlarged area in the original image.
        supplied = launcher._model_preview_cache["manifest"]
        target = self.root / "calibration"
        config = self.root / "multi.json"
        config.write_text(json.dumps(dict(self.cfg, seg_channels="1,0")))
        seg = parameters.seg
        with patch.multiple(seg, SKIP_SUBDIRS=False, PREPROCESS_MODE="local_bg_subtract",
                            SLIDE_SIGNAL_TYPE="fluorescence", SEG_BACKEND="microsam",
                            CELLPOSE_VARIANT="cpsam", CELLPOSE_DIAMETER=0, CELLPOSE_FLOW_THRESHOLD=0.4,
                            CELLPOSE_CELLPROB_THRESHOLD=0, TILE_SHAPE_2D=(2048, 2048), HALO_2D=(256, 256),
                            MIN_OBJECT_SIZE=0, MAX_OBJECT_SIZE=0, MAX_MAJOR_MINOR_RATIO=0,
                            RAW_MEAN_MIN=0, RAW_MEAN_MAX=0), \
                patch.object(parameters, "_setup_backend", return_value=(None,) * 5), \
                patch.object(seg, "_free_memory"), \
                patch.object(seg, "segment_by_tiling", return_value=np.zeros((32, 32), dtype=np.uint16)) as predict, \
                patch("sys.argv", ["wizard", "--config", str(config), "--out-dir", str(target),
                                   "--reuse-manifest", supplied]):
            parameters.main()
        self.assertEqual(predict.call_count, 2)
        for call, channel in zip(predict.call_args_list, (1, 0)):
            np.testing.assert_array_equal(call.args[2], self.pixels[channel, 4:36, 6:38])
        manifest = json.loads((target / "parameter_wizard_manifest.json").read_text())
        self.assertEqual([row["channel"] for row in manifest["channels"]], [1, 0])
        for row in manifest["channels"]:
            np.testing.assert_array_equal(tifffile.imread(row["raw"]), self.pixels[row["channel"], 4:36, 6:38])

        logs = []
        output = self.root / "Segmentation"
        self.cfg["seg_test_run"] = True
        launcher._archive_model_preview(output, logs.append)
        self.assertFalse((self.root / archives.FOLDER).exists())
        self.cfg["seg_test_run"] = False
        launcher._archive_model_preview(output, logs.append)
        launcher._archive_model_preview(output, logs.append)
        saved, = archives.saved(self.root)
        self.assertEqual(saved["chosen"], defaults[0])
        self.assertEqual(len(saved["results"]), 4)
        self.assertFalse(output.exists())
        relocated = self.root / "moved-comparison"
        shutil.copytree(saved["folder"], relocated)
        copied = archives.load(relocated)
        self.assertEqual(Path(copied["original"]).parent, relocated.resolve())

        reopened = object.__new__(CellMatchrLauncher)
        reopened.config = self.cfg
        self.assertIsNone(reopened._matching_model_preview(self.cfg, {0}))
        self.assertIsNone(reopened._matching_model_preview(dict(self.cfg, seg_model_type="vit_l"), {1}))
        restored = reopened._matching_model_preview(self.cfg, {1})
        self.addCleanup(restored["directory"].cleanup)
        restored_manifest = json.loads(Path(restored["manifest"]).read_text())
        self.assertEqual(restored_manifest["comparison"]["box"], request["box"])
        raw = restored_manifest["channels"][0]
        np.testing.assert_array_equal(tifffile.imread(raw["labels"]), tifffile.imread(first["labels"]))

        self.source.unlink()
        self.assertIsNone(launcher._matching_model_preview(self.cfg, {1}))


if __name__ == "__main__":
    unittest.main()
