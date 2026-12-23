"""Check the pixels delivered to training and both validation runs."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from cellmatchr import retraining as rt
from cellmatchr import segmentation as seg
from cellmatchr.training_report import _predict_mask


class NativeTrainingTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name)
        self.run = self.project / "Segmentation"
        self.exports = self.project / "VSI_Converted_TIFF" / "exports"
        self.exports.mkdir(parents=True)
        self.plane = np.arange(32 * 64, dtype=np.uint16).reshape(32, 64) * 12
        self.rgb = np.stack((self.plane, self.plane // 3, self.plane // 5), -1)
        self.mask = np.zeros(self.plane.shape, np.uint32)
        self.mask[6:13, 5:13] = 1

    def sample(self, name, pixels, brightfield):
        folder = self.run / name
        folder.mkdir(parents=True)
        source = self.exports / f"{name}.tif"
        tifffile.imwrite(source, pixels, photometric="rgb" if pixels.ndim == 3 else "minisblack")
        seg.prepare_prediction_channels(str(source), str(folder), name, None, brightfield,
                                        native_color=brightfield)
        tifffile.imwrite(folder / f"{name}_predict_original_ch0_native.tif", self.mask)
        review = folder / "ROI Validation Results"
        review.mkdir()
        (review / "roi_verification_results_ch0.tsv").write_text("ROI_ID\tDecision\n1\tYES\n")
        (review / "_validation_complete_ch0").touch()
        return source

    def record(self, brightfield):
        progress = {
            "run_identity": {"slide_signal_type": "brightfield" if brightfield else "fluorescence"},
            "input_sources": {
                "converter_run": "VSI_Converted_TIFF",
                "samples": [{"sample_name": p.stem, "path": p.name} for p in self.exports.glob("*.tif")],
            },
        }
        (self.run / "_run_progress.json").write_text(json.dumps(progress))

    def example(self):
        items, skipped = rt.collect_source_examples([
            {"project": str(self.project), "seg_run": self.run.name, "channel": 0}])
        self.assertEqual(skipped, [])
        rt._record_native_sources(items)
        return items[0]

    def staged(self, item):
        pairs = rt._prepare_tiles(item, self.project, 0, "native", (32, 64), (0, 0), "cellpose")
        return tuple(tifffile.imread(path) for path in pairs[0])

    def check_pipeline(self, pixels, brightfield):
        self.sample("first", pixels, brightfield)
        self.sample("second", pixels + 16, brightfield)
        self.record(brightfield)
        predicted = []

        def train(train_pairs, val_pairs, output, *args):
            for pairs, expected in ((train_pairs, pixels), (val_pairs, pixels + 16)):
                image = tifffile.imread(pairs[0][0])
                self.assertEqual(image.dtype, expected.dtype)
                np.testing.assert_array_equal(image, expected)
            path = output / "model"
            path.write_bytes(b"test")
            return str(path)

        def predict(image, **kwargs):
            predicted.append(np.array(image, copy=True))
            return (self.mask.copy(),)

        with patch.dict(rt.TRAINERS, {"cellpose": train}), \
             patch("cellpose.models.CellposeModel") as model, \
             patch.object(seg, "preprocess_tile_for_sam", side_effect=AssertionError("converted input")):
            # A mock's call history would hold the mapped TIFF open on Windows.
            model.return_value.eval = predict
            result = rt.train_model(str(self.project), self.run.name, 0, "cellpose", 11,
                                    preprocess_mode="native", output_root=self.project / "models",
                                    generate_report=True)
        self.assertNotIn("report_error", result)
        self.assertEqual(len(predicted), 2)
        for image in predicted:
            self.assertEqual(image.dtype, pixels.dtype)
            np.testing.assert_array_equal(image, pixels + 16)
        report = json.loads(Path(result["report_path"]).read_text(encoding="utf-8"))
        self.assertEqual(report["comparison"]["after"]["f1"], 1)

    def test_native_fluorescence_preserves_16_bit_split(self):
        self.check_pipeline(self.plane, False)

    def test_brightfield_original_rgb_before_and_after(self):
        self.check_pipeline(self.rgb, True)

    def test_microsam2_validation_uses_staged_input_and_restores_settings(self):
        self.sample("first", self.rgb, True)
        self.record(True)
        item = self.example()
        raw = tifffile.imread(item["raw"])
        geometry = dict(tile_shape=raw.shape, halo=(0, 0))
        for mode in ("native", "brightfield_invert", "tile_clahe_mild"):
            staged, = rt._prepare_tiles(item, self.project, 0, mode, backend="microsam2", **geometry)
            expected = tifffile.imread(staged[0])
            native = self.rgb if mode == "native" else None
            with self.subTest(mode=mode), patch.object(seg, "MICROSAM2_PREPROCESS_MODE", "tile_clahe"), \
                 patch("cellmatchr.training_report.MicroSam2") as worker:
                model = worker.return_value.__enter__.return_value
                model.predict.return_value = self.mask
                for name in ("", "trained_model.pt"):
                    result = _predict_mask(raw, "microsam2", name, mode, native_brightfield=native, **geometry)
                    self.assertEqual(worker.call_args.args[0], name or "hvit_b_cells")
                    given, = model.predict.call_args.args
                    self.assertEqual(given.dtype, expected.dtype)
                    np.testing.assert_array_equal(given, expected)
                    np.testing.assert_array_equal(result, self.mask)
                    self.assertEqual(seg.MICROSAM2_PREPROCESS_MODE, "tile_clahe")
                self.assertEqual(worker.return_value.__exit__.call_count, 2)

    def test_microsam2_prediction_error_restores_input_and_exits_worker(self):
        with patch.object(seg, "MICROSAM2_PREPROCESS_MODE", "native"), \
             patch("cellmatchr.training_report.MicroSam2") as worker:
            model = worker.return_value.__enter__.return_value
            model.predict.side_effect = RuntimeError("bad weights")
            with self.assertRaisesRegex(RuntimeError, "bad weights"):
                _predict_mask(self.plane, "microsam2", "skip.pt", "raw_percentile",
                              tile_shape=self.plane.shape, halo=(0, 0))
            self.assertEqual(seg.MICROSAM2_PREPROCESS_MODE, "native")
            worker.return_value.__exit__.assert_called_once()

    def test_native_brightfield_gray_is_supported(self):
        self.sample("sample", self.plane, True)
        self.record(True)
        image, _ = self.staged(self.example())
        np.testing.assert_array_equal(image, self.plane)

    def test_project_fallback_rgb_crop_and_roi(self):
        self.sample("sample", self.rgb, True)
        (self.project / "cellmatchr_project.json").write_text(json.dumps(
            {"input_type": "vsi", "slide_signal_type": "brightfield"}))
        item = self.example()
        item["crop"] = (2, 22, 3, 35)
        roi = np.zeros_like(self.mask, dtype=np.uint8)
        roi[:, :9] = 1
        item["training_roi_path"] = str(self.project / rt.DRAWN_MASK_NAME)
        tifffile.imwrite(item["training_roi_path"], roi)
        image, labels = self.staged(item)
        expected = self.rgb.copy()
        expected[:, 9:] = 0
        np.testing.assert_array_equal(image, expected[2:22, 3:35])
        np.testing.assert_array_equal(labels, (self.mask * roi)[2:22, 3:35])

    def test_missing_or_mismatched_rgb_cannot_be_substituted(self):
        path = self.sample("sample", self.rgb, True)
        self.record(True)
        tifffile.imwrite(path, self.rgb + 1, photometric="rgb")
        with self.assertRaisesRegex(ValueError, "does not match"):
            self.staged(self.example())
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Restore the converter export"):
            self.staged(self.example())

    def test_reject_native_for_unsupported_models_before_training(self):
        for backend, model in (("microsam", ""), ("stardist", ""), ("cellpose", "cyto2")):
            with self.subTest(backend=backend), self.assertRaisesRegex(ValueError, "Cellpose-SAM"):
                rt.train_model(str(self.project), self.run.name, 0, backend, 11,
                               base_model=model, preprocess_mode="native")
