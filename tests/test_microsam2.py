"""Regression checks for native color input and separate segmentation identities."""

import tempfile
import unittest
import hashlib
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import tifffile

from cellmatchr import segmentation as seg
from cellmatchr import microsam2
from cellmatchr.launcher import CellMatchrLauncher
from cellmatchr.microsam2 import _download_weight_ranges, _install_runtime, _prepare_model_weights


class MicroSam2Tests(unittest.TestCase):
    def test_fresh_runtime_setup_passes_pip_options_with_spaces_in_the_path(self):
        # Exercise the Windows/Linux pinned Torch path and the Apple Silicon path.
        for channel, pip_calls in (("cu128", 4), ("", 1)):
            with self.subTest(channel=channel), tempfile.TemporaryDirectory() as directory:
                runtime = Path(directory) / "Runtime with spaces"
                runtime.mkdir()  # the mocked venv command cannot create it

                def set_progress(python, env):
                    self.assertEqual(python.parent.parent, runtime)
                    env["PIP_PROGRESS_BAR"] = "raw"

                with patch("cellmatchr.microsam2.subprocess.run") as run, patch(
                    "cellmatchr.microsam2._set_installer_pip_progress", side_effect=set_progress,
                ):
                    _install_runtime(runtime, channel)
                self.assertTrue((runtime / ".setup_complete").is_file())
                self.assertTrue((runtime / microsam2._TRAINING_MARKER).is_file())
                self.assertEqual(run.call_args_list[0].args[0][-1], str(runtime))
                self.assertEqual(len(run.call_args_list[1:-1]), pip_calls)
                for requirement in microsam2._TRAINING_REQUIREMENTS:
                    self.assertIn(requirement, run.call_args_list[-2].args[0])
                probe = run.call_args_list[-1].args[0]
                self.assertEqual(probe[1:3], ["-I", "-c"])
                self.assertIn("from micro_sam.v2.training import", probe[3])
                self.assertIn("train_automatic", probe[3])
                for call in run.call_args_list[1:]:
                    self.assertEqual(Path(call.args[0][0]).parent.parent, runtime)
                    self.assertEqual(call.kwargs["env"]["PIP_PROGRESS_BAR"], "raw")
                    self.assertEqual(call.kwargs["env"]["SAM2_BUILD_CUDA"], "0")
                    self.assertEqual(call.kwargs["env"]["PIP_REQUIRE_VIRTUALENV"], "1")

    @staticmethod
    def _legacy_runtime(root):
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        runtime = Path(root) / f"runtime-{microsam2.VERSION}-py{version}-cpu"
        python = microsam2._runtime_python(runtime)
        python.parent.mkdir(parents=True)
        python.touch()
        (runtime / ".setup_complete").touch()
        return runtime

    def test_legacy_runtime_checks_training_once_without_reinstalling(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(microsam2.subprocess, "run") as run:
            runtime = self._legacy_runtime(temp)
            _install_runtime(runtime, "cpu")
            _install_runtime(runtime, "cpu")
            run.assert_called_once()
            self.assertIn(microsam2._TRAINING_CHECK, run.call_args.args[0])
            self.assertTrue((runtime / microsam2._TRAINING_MARKER).is_file())

    def test_failed_legacy_training_check_repairs_only_isolated_dependencies_and_rechecks(self):
        error = subprocess.CalledProcessError(1, ["probe"])
        for repaired in (True, False):
            with self.subTest(repaired=repaired), tempfile.TemporaryDirectory() as temp, \
                    patch.dict(os.environ, {"PIP_TARGET": "external"}), \
                    patch.object(microsam2.subprocess, "run", side_effect=[
                        error, None, None if repaired else error,
                    ]) as run:
                runtime = self._legacy_runtime(temp)
                if repaired:
                    _install_runtime(runtime, "cpu")
                else:
                    with self.assertRaises(subprocess.CalledProcessError):
                        _install_runtime(runtime, "cpu")
                self.assertTrue((runtime / ".setup_complete").is_file())
                self.assertEqual((runtime / microsam2._TRAINING_MARKER).is_file(), repaired)
                self.assertEqual(run.call_count, 3)
                check, install, recheck = run.call_args_list
                self.assertEqual(check.args, recheck.args)
                self.assertEqual(install.args[0][:5], [
                    str(microsam2._runtime_python(runtime)), "-I", "-m", "pip", "install"])
                self.assertNotIn("PIP_TARGET", install.kwargs["env"])

    def test_training_only_uses_isolated_worker_and_legacy_inference_needs_no_upgrade(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(os.environ, {"CELLMATCHR_MICROSAM2_HOME": temp, "PYTHONPATH": "external"}), \
                patch.object(microsam2, "_torch_channel", return_value="cpu"), \
                patch.object(microsam2.subprocess, "run") as run:
            runtime = self._legacy_runtime(temp)
            microsam2._worker_command("hvit_b_cells", "cpu")
            run.assert_not_called()
            microsam2._worker_command("hvit_b_cells", "cpu", download_only=True)
            self.assertIn("--install", run.call_args.args[0])
            run.reset_mock()
            command, env = microsam2.training_command("cpu")
            self.assertIn("--install", run.call_args.args[0])
            self.assertEqual(command[:2], [str(microsam2._runtime_python(runtime)), "-I"])
            self.assertEqual(Path(command[2]).name, "microsam2_training.py")
            self.assertEqual(Path(env["CELLMATCHR_MICROSAM2_RUNTIME"]), runtime)
            self.assertEqual(Path(env["MICROSAM_CACHEDIR"]) / "models", microsam2.model_cache_dir())
            self.assertNotIn("PYTHONPATH", env)
            self.assertNotIn("micro_sam.v2.training", sys.modules)

    def test_custom_checkpoint_loads_only_through_bundled_loader(self):
        with tempfile.TemporaryDirectory() as temp:
            weights = Path(temp) / "Trained model.pt"
            with self.assertRaises(FileNotFoundError):
                microsam2.MicroSam2(weights, "cpu")
            weights.touch()
            with self.assertRaises(ValueError):
                microsam2._worker_command(weights, "cpu", download_only=True)
            with self.assertRaises(ValueError):
                microsam2.MicroSam2(weights.with_suffix(".json"), "cpu")
            model = microsam2.MicroSam2(weights, "cpu")
            loader = Mock(return_value=("predictor", "segmenter"))
            with patch("runpy.run_path", return_value={"load_trained_segmenter": loader}) as run, \
                    patch.object(microsam2, "_prepare_model_weights") as fetch:
                self.assertEqual(microsam2._load_segmenter(model.model, model.device), loader.return_value)
                loader.assert_called_once_with(str(weights), "cpu")
                self.assertEqual(Path(run.call_args.args[0]),
                                 Path(microsam2.__file__).resolve().with_name("microsam2_training.py"))
                loader.side_effect = ValueError("missing decoder")
                with self.assertRaisesRegex(ValueError, "missing decoder"):
                    microsam2._load_segmenter(model.model, model.device)
                fetch.assert_not_called()

    def test_cached_encoder_is_reused_and_only_missing_decoder_is_fetched(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            names = ("hvit_b_cells", "hvit_b_cells_decoder")
            (folder / names[0]).write_bytes(b"known encoder")
            registry = SimpleNamespace(abspath=folder, fetch=Mock(), registry={
                names[0]: hashlib.sha256(b"known encoder").hexdigest(),
                names[1]: hashlib.sha256(b"known decoder").hexdigest(),
            })
            util = SimpleNamespace(models=lambda: registry)
            with patch.dict(sys.modules, {"micro_sam.v2": SimpleNamespace(util=util)}):
                _prepare_model_weights(names[0])
                self.assertEqual(registry.fetch.call_args.args, (names[1],))
                registry.fetch.reset_mock()
                (folder / names[1]).write_bytes(b"known decoder")
                _prepare_model_weights(names[0])
            registry.fetch.assert_not_called()

    def test_slow_download_switches_connections_without_redownloading_bytes(self):
        from io import BytesIO

        size = 32_000_000
        payload = b"ABCD1234" * (size // 8)

        class Response:
            status_code = 206

            def __init__(self, range_header):
                first, last = map(int, range_header.removeprefix("bytes=").split("-"))
                self.headers = {"Content-Range": f"bytes {first}-{last}/{size}"}
                self.body = BytesIO(payload[first:last + 1])

            def __enter__(self):
                return self

            def __exit__(self, *_):
                self.body.close()

            def iter_content(self, chunk_size):
                return iter(lambda: self.body.read(chunk_size), b"")

        for slow in (False, True):
            with self.subTest(slow=slow), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "download"
                elapsed = 7 if slow else 0
                clock = iter([0, elapsed])
                with patch("time.monotonic", side_effect=lambda: next(clock, elapsed)), patch(
                    "requests.get", side_effect=lambda _url, *, headers, **_kw: Response(headers["Range"]),
                ) as get:
                    self.assertTrue(_download_weight_ranges(
                        "https://owncloud.gwdg.de/checkpoint", destination, "decoder (file 2 of 2)"))
                requests = [call.kwargs["headers"]["Range"] for call in get.call_args_list]
                self.assertEqual(requests[:2], ["bytes=0-0", f"bytes=0-{size - 1}"])
                self.assertEqual(len(requests), 6 if slow else 2)
                if slow:
                    remaining_ranges = sorted(
                        tuple(map(int, bounds.removeprefix("bytes=").split("-"))) for bounds in requests[2:]
                    )
                    start = 256 * 1024
                    for first, last in remaining_ranges:
                        self.assertEqual(first, start)
                        start = last + 1
                    self.assertEqual(start, size)
                self.assertEqual(destination.read_bytes(), payload)

    def test_converter_tiff_feeds_native_rgb_to_model_and_gray_to_filters(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "nissl.tif"
            rgb = np.full((32, 48, 3), (220, 230, 240), dtype=np.uint8)
            rgb[5:12, 5:12] = (12, 20, 65)
            tifffile.imwrite(source, np.moveaxis(rgb, -1, 0), imagej=True,
                             photometric="minisblack", metadata={"axes": "CYX"})
            paths, native = seg.prepare_prediction_channels(
                str(source), directory, "nissl", lif_scene=None, brightfield=True, use_microsam2=True)
            gray = tifffile.imread(paths[0])
            self.assertEqual(list(paths), [0])
            self.assertEqual(gray.shape, rgb.shape[:2])
            self.assertGreater(gray[19, 19], gray[7, 7])

            proposals = np.zeros(gray.shape, dtype=np.uint32)
            proposals[5:12, 5:12] = 1
            proposals[17:24, 17:24] = 2
            model = Mock()
            model.predict.return_value = proposals
            with patch.multiple(seg, SLIDE_SIGNAL_TYPE="brightfield", MIN_OBJECT_SIZE=0,
                                MAX_OBJECT_SIZE=0, MAX_MAJOR_MINOR_RATIO=0,
                                RAW_MEAN_MIN=0, RAW_MEAN_MAX=150):
                labels = seg.segment_by_tiling(
                    None, None, gray, (64, 64), (0, 0), 2,
                    microsam2_model=model, native_brightfield=native)
            np.testing.assert_array_equal(model.predict.call_args.args[0], rgb)
            self.assertGreater(labels[7, 7], 0)
            self.assertEqual(labels[19, 19], 0)

    def test_resume_distinguishes_microsam2_from_microsam(self):
        launcher = object.__new__(CellMatchrLauncher)
        launcher.config = {
            "input_type": "vsi", "slide_signal_type": "brightfield",
            "seg_backend": "microsam2", "seg_channels": "0",
            "seg_microsam2_model": "hvit_t_cells", "seg_model_type": "vit_b_lm",
            "seg_preprocess_mode": "brightfield_invert",
        }
        with patch.multiple(seg, SEG_BACKEND="microsam2", MICROSAM2_MODEL="hvit_t_cells",
                            CHANNELS_TO_PREDICT=[0], SLIDE_SIGNAL_TYPE="brightfield"):
            identity = seg._run_identity()
        self.assertEqual(identity, launcher._segmentation_identity_from_config())
        self.assertEqual(identity["preprocess"], "native_rgb")
        launcher.config["seg_backend"] = "microsam"
        original = launcher._segmentation_identity_from_config()
        self.assertEqual(original["model"], "vit_b_lm")
        self.assertEqual(original["preprocess"], "brightfield_invert")
        self.assertNotEqual(identity, original)
