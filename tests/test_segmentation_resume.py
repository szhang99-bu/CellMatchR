import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tifffile

from cellmatchr import segmentation
from cellmatchr.segmentation_checkpoints import prediction_mask_path


class SegmentationResumeTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.inputs = root / "image inputs"
        self.inputs.mkdir()
        self.run = root / "segmentation run"
        self.sample = self.run / "field"
        self.preprocess = "raw_percentile"
        self.settings = {
            "ROOT_INPUT_FOLDER": str(self.inputs), "MAIN_OUTPUT_FOLDER": str(self.run),
            "CHANNELS_TO_PREDICT": [0, 1], "PROJECT_CHANNEL_NAMES": (),
            "SEG_BACKEND": "microsam", "CUSTOM_MODEL_PATH": "", "INPUT_TYPE": "czi",
            "PREPROCESS_MODE": self.preprocess, "CHANNEL_MODEL_GROUP": None,
            "CHANNEL_MODEL_PROFILES": {}, "DRY_RUN": False, "TEST_RUN": False,
            "RESUME": False, "SAVE_FINAL_QC_OVERLAY": True,
        }
        pixels = np.stack([np.full((8, 9), i + 1, np.uint16) for i in range(2)])
        tifffile.imwrite(self.inputs / "field.tif", pixels, photometric="minisblack",
                         metadata={"axes": "CYX"})
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.load_model = self.enterContext(
            patch.object(segmentation, "load_microsam_model", return_value=(None, None)))
        self.overlay = self.enterContext(patch.object(segmentation, "make_final_qc_overlay"))
        self.enterContext(patch.object(segmentation, "make_final_qc_mask_png"))
        self.predicted = []

        def predict(_predictor, _segmenter, image, *_args, **_kwargs):
            self.predicted.append(int(image[0, 0]) - 1)
            return image

        self.run_tiles = segmentation.segment_by_tiling
        self.predict_tiles = self.enterContext(
            patch.object(segmentation, "segment_by_tiling", side_effect=predict))

    def segment(self, **settings):
        with patch.multiple(segmentation, **{**self.settings, **settings}):
            return segmentation.main()

    def mask(self, channel):
        return Path(prediction_mask_path(self.run, "field", channel, self.preprocess))

    def progress(self):
        return json.loads((self.run / "_run_progress.json").read_text())

    def legacy_split_files(self):
        self.sample.mkdir(parents=True, exist_ok=True)
        for channel in (0, 1):
            tifffile.imwrite(self.sample / f"field_split_ch{channel}.tif",
                             np.full((8, 9), channel + 1, np.uint16))

    def review_tsv(self, channel):
        folder = self.sample / "ROI Validation Results"
        folder.mkdir(exist_ok=True)
        path = folder / f"roi_verification_results_ch{channel}.tsv"
        path.write_text("ROI_ID\tDecision\tNote\n27\tyes\tReviewed\n")
        return path

    def test_resume_reruns_only_unmarked_channel_after_qc_fails(self):
        self.overlay.side_effect = [None, OSError("QC write interrupted")]
        self.assertEqual(self.segment(), 1)
        self.assertTrue(self.mask(1).is_file())
        self.assertEqual(self.progress()["completed"], [])
        self.assertEqual(set(self.progress()["completed_channels"]["field"]), {"0"})

        self.predicted.clear()
        self.overlay.side_effect = None
        self.assertEqual(self.segment(RESUME=True), 0)
        self.assertEqual(self.predicted, [1])
        self.assertEqual(self.progress()["completed"], ["field"])
        self.assertEqual(set(self.progress()["completed_channels"]["field"]), {"0", "1"})

    def test_metadata_files_are_ignored_and_real_tiff_errors_are_reported(self):
        nested = self.inputs / "nested"
        nested.mkdir()
        (self.inputs / "._field.tif").write_bytes(b"\x00\x05\x16\x07")
        (nested / "._copied.TIFF").write_bytes(b"\x00\x05\x16\x07")
        (nested / "damaged.tif").write_bytes(b"damaged image")

        self.assertEqual(self.segment(SKIP_SUBDIRS=False), 1)
        progress = self.progress()
        self.assertEqual(progress["total"], 2)
        self.assertEqual(progress["completed"], ["field"])
        self.assertEqual(progress["skipped"], ["damaged"])

    def test_resume_reuses_predictions_from_a_run_that_counted_metadata(self):
        sidecar = self.inputs / "._field.tif"
        sidecar.write_bytes(b"\x00\x05\x16\x07")
        old_input_list = [str(sidecar), str(self.inputs / "field.tif")]
        with patch.object(segmentation, "find_input_files", return_value=old_input_list):
            self.assertEqual(self.segment(), 1)
        previous = self.progress()
        self.assertEqual(previous["skipped"], ["._field"])
        saved = {ch: self.mask(ch).read_bytes() for ch in (0, 1)}
        self.load_model.reset_mock()

        self.assertEqual(self.segment(RESUME=True), 0)
        self.load_model.assert_not_called()
        self.assertEqual(self.progress()["total"], 1)
        self.assertEqual(self.progress()["completed"], ["field"])
        self.assertTrue(self.progress()["finished"])
        self.assertEqual({ch: self.mask(ch).read_bytes() for ch in (0, 1)}, saved)

    def test_legacy_resume_adopts_readable_reviewed_mask_and_repairs_empty_tiff(self):
        self.legacy_split_files()
        tifffile.imwrite(self.mask(0), np.full((8, 9), 27, np.uint32))
        self.mask(1).touch()
        review = self.review_tsv(0)
        original_mask, original_review = self.mask(0).read_bytes(), review.read_bytes()

        with self.assertRaisesRegex(ValueError, "no complete settings record"):
            self.segment(RESUME=True)
        self.load_model.assert_not_called()
        self.assertEqual(self.segment(RESUME=True, CONFIRM_LEGACY_SETTINGS=True), 0)
        self.assertEqual(self.predicted, [1])
        self.assertEqual(self.mask(0).read_bytes(), original_mask)
        self.assertEqual(review.read_bytes(), original_review)
        self.assertEqual(self.progress()["completed"], ["field"])
        self.assertTrue(segmentation.saved_run_settings(self.run)["legacy_confirmed"])
        self.assertEqual(self.segment(RESUME=True), 0)

    def test_resume_rejects_new_filters_or_geometry_before_reading_images(self):
        self.overlay.side_effect = [None, OSError("QC write interrupted")]
        self.assertEqual(self.segment(), 1)
        saved_mask = self.mask(0).read_bytes()
        saved_progress = self.progress()
        self.load_model.reset_mock()
        with self.assertRaisesRegex(ValueError, "min object size"):
            self.segment(RESUME=True, MIN_OBJECT_SIZE=123)
        with self.assertRaisesRegex(ValueError, "halo w"):
            self.segment(RESUME=True, HALO_2D=(segmentation.HALO_2D[0], 13))
        with self.assertRaisesRegex(ValueError, "per channel filters"):
            self.segment(RESUME=True, PER_CHANNEL_FILTERS_ENABLED=True,
                         PER_CHANNEL_FILTERS={1: {"min_size": 100}})
        self.load_model.assert_not_called()
        self.assertEqual(self.progress(), saved_progress)
        self.assertEqual(self.mask(0).read_bytes(), saved_mask)

    def test_resume_rejects_model_checkpoint_or_preprocessing_changes(self):
        self.assertEqual(self.segment(), 0)
        saved_progress = self.progress()
        self.load_model.reset_mock()
        for change, expected in (
            ({"MODEL_TYPE": "vit_l_lm"}, "model type"),
            ({"CUSTOM_MODEL_PATH": str(self.run / "other.pt")}, "custom model path"),
            ({"PREPROCESS_MODE": "local_bg_subtract"}, "preprocess mode"),
            ({"SEG_BACKEND": "microsam2"}, "backend"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, expected):
                self.segment(RESUME=True, **change)
        self.load_model.assert_not_called()
        self.assertEqual(self.progress(), saved_progress)

    def test_microsam_uses_each_channel_minimum_for_generation_and_filtering(self):
        from micro_sam.instance_segmentation import AutomaticMaskGenerator

        cell = np.zeros((8, 9), dtype=np.uint32)
        cell[1:7, 1:9] = 1  # 48 pixels, between the channel and shared minima.
        self.predict_tiles.side_effect = self.run_tiles
        for automatic_masks, min_key in ((False, "min_size"), (True, "min_mask_region_area")):
            with self.subTest(automatic_masks=automatic_masks):
                generator = Mock(spec=AutomaticMaskGenerator) if automatic_masks else Mock()

                def generate(**options):
                    if automatic_masks:
                        return [{"segmentation": cell > 0}] if options[min_key] <= 48 else []
                    return cell if options[min_key] <= 48 else np.zeros_like(cell)

                generator.generate.side_effect = generate
                self.load_model.return_value = (Mock(), generator)
                self.run = self.inputs.parent / f"minimum-{min_key}"
                self.assertEqual(self.segment(
                    MAIN_OUTPUT_FOLDER=str(self.run), MIN_OBJECT_SIZE=100, RAW_MEAN_MIN=0,
                    PER_CHANNEL_FILTERS_ENABLED=True, PER_CHANNEL_FILTERS={0: {"min_size": 40}},
                ), 0)
                self.assertEqual([call.kwargs[min_key] for call in generator.generate.call_args_list],
                                 [40, 100])
                self.assertEqual(np.count_nonzero(tifffile.imread(self.mask(0))), 48)
                self.assertEqual(np.count_nonzero(tifffile.imread(self.mask(1))), 0)

    def test_resume_preserves_older_generation_minimum(self):
        self.legacy_split_files()
        tifffile.imwrite(self.mask(0), np.ones((8, 9), np.uint32))
        self.assertEqual(self.segment(
            RESUME=True, CONFIRM_LEGACY_SETTINGS=True, MIN_OBJECT_SIZE=100,
            PER_CHANNEL_FILTERS_ENABLED=True, PER_CHANNEL_FILTERS={1: {"min_size": 40}},
        ), 0)
        self.assertEqual(self.predicted, [1])
        self.assertEqual(self.predict_tiles.call_args.kwargs["min_size"], 100)
        self.assertFalse(segmentation.saved_run_settings(self.run)["microsam_per_channel_min_size"])

    def test_normalized_floating_tiff_reaches_model_and_preserves_split(self):
        pixels = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
        tifffile.imwrite(self.inputs / "field.tif", pixels, photometric="minisblack")
        predictor = Mock()
        generator = Mock()
        generator.generate.return_value = np.ones((4, 4), dtype=np.uint32)
        self.load_model.return_value = (predictor, generator)
        self.predict_tiles.side_effect = self.run_tiles
        self.assertEqual(self.segment(CHANNELS_TO_PREDICT=[0], MIN_OBJECT_SIZE=0, RAW_MEAN_MIN=0,
                                      TILE_SHAPE_2D=(4, 4), HALO_2D=(0, 0)), 0)
        np.testing.assert_array_equal(self.predict_tiles.call_args.args[2], pixels)
        np.testing.assert_array_equal(tifffile.imread(self.sample / "field_split_ch0.tif"), pixels)
        self.assertEqual(generator.generate.call_count, 4)
        self.assertGreater(np.ptp(predictor.set_image.call_args.args[0]), 0)

    def test_resume_rechecks_damaged_completed_tiff(self):
        self.assertEqual(self.segment(), 0)
        with self.mask(1).open("r+b") as stream:
            stream.truncate(self.mask(1).stat().st_size - 8)
        self.predicted.clear()

        self.assertEqual(self.segment(RESUME=True), 0)
        self.assertEqual(self.predicted, [1])
        self.assertTrue(self.progress()["finished"])

    def test_edited_mask_stays_valid_and_resume_does_not_load_model(self):
        self.assertEqual(self.segment(), 0)
        tifffile.imwrite(self.mask(0), np.full((8, 9), 27, np.uint32))
        saved = self.mask(0).read_bytes()
        self.review_tsv(0)
        self.load_model.reset_mock()

        self.assertEqual(self.segment(RESUME=True), 0)
        self.load_model.assert_not_called()
        self.assertEqual(self.mask(0).read_bytes(), saved)
        self.assertEqual(self.progress()["completed"], ["field"])

    def test_damaged_reviewed_mask_is_preserved_for_manual_recovery(self):
        self.legacy_split_files()
        self.mask(0).write_bytes(b"interrupted")
        review = self.review_tsv(0)
        saved = review.read_bytes()

        self.assertEqual(self.segment(RESUME=True, CONFIRM_LEGACY_SETTINGS=True), 1)
        self.load_model.assert_not_called()
        self.assertEqual(self.mask(0).read_bytes(), b"interrupted")
        self.assertEqual(review.read_bytes(), saved)
        self.assertFalse(self.progress()["finished"])

    def test_failed_tiff_write_leaves_previous_mask_in_place(self):
        self.sample.mkdir(parents=True)
        self.mask(0).write_bytes(b"previous mask")

        def interrupt(path, *_args, **_kwargs):
            Path(path).write_bytes(b"partial TIFF")
            raise OSError("Connection lost")

        with patch.object(segmentation, "imwrite", side_effect=interrupt):
            with self.assertRaisesRegex(OSError, "Connection lost"):
                segmentation.save_segmentation_tiff(self.mask(0), np.ones((8, 9), np.uint16))
        self.assertEqual(self.mask(0).read_bytes(), b"previous mask")
        self.assertEqual(list(self.sample.iterdir()), [self.mask(0)])

    def test_wrong_shaped_staged_tiff_cannot_replace_a_mask(self):
        self.sample.mkdir(parents=True)
        self.mask(0).write_bytes(b"previous mask")

        def wrong_shape(path, *_args, **_kwargs):
            tifffile.imwrite(path, np.ones((7, 9), np.uint16))

        with patch.object(segmentation, "imwrite", side_effect=wrong_shape):
            with self.assertRaisesRegex(ValueError, "wrong dimensions"):
                segmentation.save_segmentation_tiff(self.mask(0), np.ones((8, 9), np.uint16))
        self.assertEqual(self.mask(0).read_bytes(), b"previous mask")
        self.assertEqual(list(self.sample.iterdir()), [self.mask(0)])
