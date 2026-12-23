"""Compatibility checks for brightfield display, filtering, and training presets."""

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from cellmatchr import segmentation as seg
from cellmatchr.config import load_project_config
from cellmatchr.launcher import (_brightfield_preprocess_for_model,
                                 _registered_cellpose_inference)
from cellmatchr.parameter_wizard import (ParameterWizardApp, _apply_margin,
                                         _original_color_view)
from cellmatchr.retraining import (TRAINING_PRESETS, _prepare_tiles,
                                   _accepted_manual_additions,
                                   registered_microsam_foreground_threshold,
                                   training_recipe, validate_advanced)
from cellmatchr.roi_editor import RoiEditorApp


class BrightfieldCompatibilityTests(unittest.TestCase):
    def test_old_project_keeps_fluorescence_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            (project / "cellmatchr_project.json").write_text(json.dumps({
                "project_name": "older", "input_type": "vsi",
                "seg_preprocess_mode": "local_bg_subtract"}))
            cfg = load_project_config(str(project))
            self.assertEqual(cfg["slide_signal_type"], "fluorescence")
            self.assertEqual(cfg["seg_raw_mean_max"], 0)
            self.assertEqual(cfg["seg_preprocess_mode"], "local_bg_subtract")

    def test_brightfield_working_gray_and_inversion_leave_color_source_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "stain.tif"
            rgb = np.full((48, 64, 3), 235, dtype=np.uint8)
            rgb[8:24, 10:30] = [45, 30, 135]
            tifffile.imwrite(source, rgb, photometric="rgb")
            before = hashlib.sha256(source.read_bytes()).hexdigest()
            paths = seg.save_raw_split_tiffs(str(source), str(root), "stain",
                                             brightfield=True)
            native = tifffile.imread(paths[0])
            self.assertEqual(native.shape, rgb.shape[:2])
            self.assertLess(float(native[12, 12]), float(native[35, 35]))
            model_input, _ = seg.preprocess_tile_for_sam(
                native, mode="brightfield_invert")
            self.assertGreater(float(model_input[12, 12]),
                               float(model_input[35, 35]))
            shown = _original_color_view(str(source), native.shape)
            np.testing.assert_array_equal(shown[12, 12], rgb[12, 12])
            del shown  # Release the memory map before Windows removes the TIFF.
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), before)

    def test_brightfield_max_filter_keeps_dark_cells(self):
        raw = np.full((24, 24), 230, dtype=np.uint16)
        labels = np.zeros_like(raw, dtype=np.uint32)
        labels[2:9, 2:9] = 1
        raw[2:9, 2:9] = 45
        labels[14:21, 14:21] = 2
        raw[14:21, 14:21] = 190
        with patch.object(seg, "MIN_OBJECT_SIZE", 0), \
             patch.object(seg, "MAX_OBJECT_SIZE", 0), \
             patch.object(seg, "MAX_MAJOR_MINOR_RATIO", 0), \
             patch.object(seg, "RAW_MEAN_MIN", 0), \
             patch.object(seg, "RAW_MEAN_MAX", 150):
            filtered = seg.filter_labeled_tile_by_raw_mean_and_shape(labels, raw)
        self.assertEqual(int(filtered[4, 4]), 1)
        self.assertEqual(int(filtered[16, 16]), 0)
        self.assertGreater(_apply_margin("max_intensity", 100), 100)

    def test_roi_editor_uses_paired_original_color_on_the_mask_grid(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            run = project / "Segmentation"
            sample = run / "stain"
            sample.mkdir(parents=True)
            color = np.arange(25 * 33 * 3, dtype=np.uint8).reshape(25, 33, 3)
            gray = color[..., 1].astype(np.uint16)
            tifffile.imwrite(sample / "stain_split_ch0.tif", gray)
            tifffile.imwrite(sample / "stain_predict_original_ch0_test.tif", np.zeros_like(gray))
            for converter in ("VSI_Converted_TIFF", "VSI_Converted_TIFF_other"):
                export = project / converter / "exports"
                export.mkdir(parents=True)
                pixels = color if converter == "VSI_Converted_TIFF" else color[..., ::-1]
                tifffile.imwrite(export / "stain.tif", pixels, photometric="rgb",
                                 compression="deflate", tile=(16, 16))
            source = project / "VSI_Converted_TIFF" / "exports" / "stain.tif"
            (run / "_run_progress.json").write_text(json.dumps({
                "run_identity": {"slide_signal_type": "brightfield"},
                "input_sources": {"converter_run": "VSI_Converted_TIFF",
                                  "samples": [{"sample_name": "stain", "path": "stain.tif"}],
                                  "files": [{"path": "stain.tif", "size_bytes": source.stat().st_size}]},
            }))

            editor = RoiEditorApp(str(run), 0)
            editor._scale = 4
            displayed, rgb = editor._load_background(editor.samples[0], gray.shape)
            self.assertTrue(rgb)
            np.testing.assert_array_equal(displayed, color[::4, ::4])

            editor._input_sources = {"converter_run": "VSI_Converted_TIFF"}
            displayed, rgb = editor._load_background(editor.samples[0], gray.shape)
            self.assertTrue(rgb)
            np.testing.assert_array_equal(displayed, color[::4, ::4])

            source.unlink()
            displayed, rgb = editor._load_background(editor.samples[0], gray.shape)
            self.assertFalse(rgb)
            np.testing.assert_array_equal(displayed, gray[::4, ::4])

    def test_known_nissl_model_retains_its_training_preprocess(self):
        model_path = "/tmp/example-nissl-model"
        record = {"model_path": model_path, "preprocess": "raw_percentile",
                  "suggested_inference": {"cellprob_threshold": -2.0,
                                          "flow_threshold": 1.0}}
        with patch("cellmatchr.retraining.list_trained_models", return_value=[record]):
            self.assertEqual(_brightfield_preprocess_for_model(
                "cellpose", "cpsam", model_path, "/tmp/example"), "raw_percentile")
            self.assertEqual(_registered_cellpose_inference(
                model_path, "/tmp/example"), record["suggested_inference"])
        self.assertEqual(_brightfield_preprocess_for_model(
            "cellpose", "cpsam", "", ""), "brightfield_invert")
        self.assertEqual(_brightfield_preprocess_for_model(
            "cellpose", "rat_nissl_v2", "", ""), "raw_percentile")

    def test_microsam_recall_setting_is_bound_to_its_registered_model(self):
        with tempfile.TemporaryDirectory() as directory:
            library = Path(directory)
            model_dir = library / "lm_recall"
            model_dir.mkdir()
            weights = model_dir / "model.pth"
            weights.touch()
            record = {"backend": "microsam", "model_path": str(weights),
                      "suggested_inference": {"foreground_threshold": 0.2}}
            (model_dir / "model.json").write_text(json.dumps(record))
            with patch.dict(os.environ, {"CELLMATCHR_MODEL_LIBRARY": directory}):
                self.assertEqual(registered_microsam_foreground_threshold(
                    str(weights)), 0.2)
                self.assertIsNone(registered_microsam_foreground_threshold(
                    str(library / "older_model.pth")))
                record["suggested_inference"]["foreground_threshold"] = 1.5
                (model_dir / "model.json").write_text(json.dumps(record))
                self.assertIsNone(registered_microsam_foreground_threshold(
                    str(weights)))

    def test_brightfield_wizard_writes_visible_global_brightness_filter(self):
        wizard = ParameterWizardApp({"seg_per_channel_filters": "{}"},
                                    {"channels": [{"channel": 0}], "slide_signal_type": "brightfield"})
        wizard.results = {0: {"min_size": 40, "max_size": None,
                              "max_ratio": None, "max_intensity": 100}}
        with patch("cellmatchr.parameter_wizard.save_config"), \
             patch("cellmatchr.parameter_wizard.save_project_config"):
            wizard._finish()
        self.assertFalse(wizard.cfg["seg_per_channel_filters_enabled"])
        self.assertEqual(wizard.cfg["seg_raw_mean_max"], 115)
        self.assertEqual(wizard.cfg["seg_min_object_size"], 34)
        self.assertEqual(wizard.cfg["seg_raw_mean_min"], 0)
        self.assertEqual(wizard.cfg["seg_per_channel_filters"], "{}")

    def test_leeway_admits_borderline_cells_in_the_correct_direction_only(self):
        # A 10 x 11 cell has 110 pixels and an axis ratio of about 1.10.
        labels = np.ones((10, 11), dtype=np.int32)
        fields = {"min_size": "MIN_OBJECT_SIZE", "max_size": "MAX_OBJECT_SIZE",
                  "max_ratio": "MAX_MAJOR_MINOR_RATIO", "min_intensity": "RAW_MEAN_MIN",
                  "max_intensity": "RAW_MEAN_MAX"}
        for key, pick, expected, signal, too_strict in (
            ("min_size", 120, 102, 100, 140),
            ("max_size", 100, 115, 100, 90),
            ("max_ratio", 1, 1.15, 100, 0.9),
            ("min_intensity", 100, 85, 90, 110),
            ("max_intensity", 100, 115, 110, 90),
            ("min_intensity", 0.04, 0.034, 0.036, 0.05),
        ):
            with self.subTest(key=key, pick=pick):
                raw = np.full(labels.shape, signal, dtype=np.float64)
                def kept(limit):
                    settings = dict.fromkeys(fields.values(), 0)
                    settings[fields[key]] = limit
                    with patch.multiple(seg, **settings):
                        return seg.filter_labeled_tile_by_raw_mean_and_shape(labels, raw).any()

                self.assertEqual(_apply_margin(key, pick, enabled=False), pick)
                self.assertFalse(kept(_apply_margin(key, pick, enabled=False)))
                self.assertAlmostEqual(_apply_margin(key, pick), expected)
                self.assertTrue(kept(_apply_margin(key, pick)))
                self.assertFalse(kept(_apply_margin(key, too_strict)))
                for enabled in (False, True):
                    self.assertEqual(_apply_margin(key, 0, enabled=enabled), 0)
                    self.assertTrue(kept(_apply_margin(key, 0, enabled=enabled)))
        self.assertEqual(_apply_margin("min_size", 1), 1)

    def test_strict_and_relaxed_channels_are_saved_independently(self):
        for kind in ("confocal", "vsi"):
            with self.subTest(kind=kind):
                wizard = ParameterWizardApp({"input_type": kind}, {"channels": [{"channel": 1}, {"channel": 3}]})
                picks = {"min_size": 100, "max_size": 0, "max_ratio": 1.23456789, "min_intensity": 100}
                wizard._set_leeway(False)
                wizard._set_leeway(True)
                wizard._set_leeway(False)
                wizard.results = {1: dict(picks), 3: dict(picks)}
                with patch("cellmatchr.parameter_wizard.save_config"), \
                     patch("cellmatchr.parameter_wizard.save_project_config"):
                    wizard._finish()
                saved = json.loads(wizard.cfg["seg_per_channel_filters"])
                self.assertEqual(saved["1"], dict(picks, max_intensity=0))
                self.assertEqual(saved["3"]["min_size"], 85)
                self.assertEqual(saved["3"]["min_intensity"], 85)
                self.assertEqual(saved["3"]["max_size"], 0)
                self.assertAlmostEqual(saved["3"]["max_ratio"], picks["max_ratio"] * 1.15)

    def test_explicit_off_can_save_zero_without_picking_any_cell(self):
        for signal in ("brightfield", "fluorescence"):
            with self.subTest(signal=signal):
                wizard = ParameterWizardApp({"seg_min_object_size": 35, "seg_raw_mean_max": 140},
                                            {"channels": [{"channel": 0}], "slide_signal_type": signal})
                wizard.results = {0: {"min_size": 0}}
                with patch("cellmatchr.parameter_wizard.save_config"), \
                     patch("cellmatchr.parameter_wizard.save_project_config"):
                    wizard._finish()
                if signal == "brightfield":
                    self.assertEqual(wizard.cfg["seg_min_object_size"], 0)
                    self.assertEqual(wizard.cfg["seg_raw_mean_max"], 0)
                else:
                    self.assertEqual(set(json.loads(wizard.cfg["seg_per_channel_filters"])["0"].values()), {0})

    def test_closing_filter_wizard_without_a_pick_preserves_existing_settings(self):
        for brightfield in (False, True):
            with self.subTest(brightfield=brightfield):
                settings = {"seg_min_object_size": 80, "seg_max_ratio": 3.5,
                            "seg_raw_mean_max": 175, "seg_per_channel_filters_enabled": not brightfield,
                            "seg_per_channel_filters": '{"0": {"min_size": 65}}'}
                wizard = ParameterWizardApp(dict(settings), {"channels": [{"channel": 0}],
                                                             "slide_signal_type": "brightfield" if brightfield
                                                             else "fluorescence"})
                wizard._current_picks = {key: None for key in wizard.pick_order}
                with (patch("cellmatchr.parameter_wizard.save_config") as save,
                      patch("cellmatchr.parameter_wizard.save_project_config") as save_project):
                    wizard._on_window_closed()
                self.assertEqual(wizard.cfg, settings)
                save.assert_not_called()
                save_project.assert_not_called()

    def test_wizard_applies_picked_channel_without_clearing_an_empty_channel(self):
        existing = {"1": {"min_size": 35, "max_ratio": 4}, "2": {"min_size": 90}}
        wizard = ParameterWizardApp({"seg_per_channel_filters": json.dumps(existing)},
                                    {"channels": [{"channel": 0}, {"channel": 1}]})
        wizard.results[0] = {"min_size": 60}
        wizard._ch_idx = 1
        wizard._current_picks = {key: None for key in wizard.pick_order}
        with patch("cellmatchr.parameter_wizard.save_config"), \
             patch("cellmatchr.parameter_wizard.save_project_config"):
            wizard._on_window_closed()
        settings = json.loads(wizard.cfg["seg_per_channel_filters"])
        self.assertGreater(settings["0"]["min_size"], 0)
        self.assertEqual(settings["1"], existing["1"])
        self.assertEqual(settings["2"], existing["2"])

    def test_wizard_keeps_local_filters_when_project_save_is_interrupted(self):
        from cellmatchr import config

        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            local_config = Path(directory) / "local" / "config.json"
            existing = {"project_output_folder": str(project),
                        "seg_per_channel_filters": '{"0": {"min_size": 25}}'}
            config.save_project_config(existing)
            wizard = ParameterWizardApp(dict(existing), {"channels": [{"channel": 0}]})
            wizard.results[0] = {"min_size": 100}

            with (patch.object(config, "CONFIG_PATH", str(local_config)),
                  patch("cellmatchr.file_paths.os.replace", side_effect=PermissionError("Share unavailable"))):
                wizard._finish()
                saved = config.load_config()

            self.assertTrue(saved["seg_per_channel_filters_enabled"])
            self.assertEqual(saved["seg_per_channel_filters"], wizard.cfg["seg_per_channel_filters"])
            self.assertEqual(config.load_project_config(str(project))["seg_per_channel_filters"],
                             existing["seg_per_channel_filters"])


class TrainingPresetTests(unittest.TestCase):
    def test_presets_have_real_training_settings_and_short_run(self):
        self.assertEqual(TRAINING_PRESETS["High recall"]["sampling_focus"],
                         "missed_cells")
        self.assertEqual(TRAINING_PRESETS["High precision"]["sampling_focus"],
                         "rejected_cells")
        self.assertLess(TRAINING_PRESETS["Gentle follow-up"]["learning_rate"],
                        TRAINING_PRESETS["Default training"]["learning_rate"])
        for family in ("microsam", "cellpose", "stardist"):
            self.assertLessEqual(training_recipe(family, "Short trial")["epochs"],
                                 training_recipe(family, "Default training")["epochs"])
        for name, focus in (("Recall follow-up", "missed_cells"),
                            ("Precision follow-up", "rejected_cells")):
            self.assertEqual(TRAINING_PRESETS[name]["sampling_focus"], focus)
            self.assertEqual(TRAINING_PRESETS[name]["epochs"],
                             TRAINING_PRESETS["Gentle follow-up"]["epochs"])
            self.assertEqual(TRAINING_PRESETS[name]["learning_rate"],
                             TRAINING_PRESETS["Gentle follow-up"]["learning_rate"])

    def test_focus_identifies_only_tiles_containing_corrections(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw, mask = root / "raw.tif", root / "mask.tif"
            baseline = root / "baseline.tif"
            labels = np.zeros((128, 384), dtype=np.uint32)
            for j in range(3):
                labels[24:56, 128*j+20:128*j+45] = j+1
            labels[72:90, 180:212] = 4
            tifffile.imwrite(raw, (labels * 100).astype(np.uint16))
            tifffile.imwrite(mask, labels)
            labels[88:110, 315:333] = 5
            tifffile.imwrite(baseline, labels)
            item = dict(sample="slide", raw=str(raw), mask=str(mask),
                        accepted_ids=[1, 2, 3], manual_added_ids=[1], rejected_ids=[4],
                        erased_prediction_ids=[5], prediction_baseline=str(baseline))
            for focus, indexes in (("missed_cells", [0]), ("rejected_cells", [1, 2]), ("none", [])):
                with self.subTest(focus=focus):
                    focused = []
                    pairs = _prepare_tiles(item, root, 0, "raw_percentile", (128, 128), (0, 0),
                                           "microsam", focus=focus, focused=focused)
                    self.assertEqual(len(pairs), 3)
                    self.assertEqual(focused, [pairs[i] for i in indexes])
        self.assertEqual(validate_advanced("cellpose", {
            "sampling_focus": "missed_cells"})["sampling_focus"], "missed_cells")
        with self.assertRaisesRegex(ValueError, "Sampling focus"):
            validate_advanced("cellpose", {"sampling_focus": "unsupported"})

    def test_manual_focus_uses_only_current_accepted_additions(self):
        with tempfile.TemporaryDirectory() as directory:
            sample = Path(directory)
            (sample / "_manual_additions_ch0.tsv").write_text(
                "label_id\tsource\n3\tmanual_missed_cell\n4\tmanual_missed_cell\n"
                "3\tmanual_missed_cell\n")
            self.assertEqual(_accepted_manual_additions(sample, 0, {1, 3}), 1)


if __name__ == "__main__":
    unittest.main()
