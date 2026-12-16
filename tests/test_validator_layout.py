"""Regression checks for the one-channel object-review layout."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from matplotlib.figure import Figure
from matplotlib.path import Path as PlotPath
import numpy as np
import tifffile

from cellmatchr.cell_mask_editor import merge_cell_crop
from cellmatchr.roi_editor import _prediction_baseline_path
from cellmatchr.validation_state import get_change_state, get_review_decision, save_review_decision
from cellmatchr import validator
from cellmatchr.validator import RoiVerifierApp, _build_review_axes, _roi_contour_xy


class ValidatorLayoutTests(unittest.TestCase):
    def test_review_default_survives_renaming_and_rebinding_maybe(self):
        with TemporaryDirectory() as folder, patch.object(
            validator, "VAL_BUTTONS_FILE", str(Path(folder) / "buttons.json"),
        ):
            decisions = validator.load_decisions()
            default, = (item for item in decisions if item.get("review_default"))
            self.assertEqual(default["word"], "MAYBE")
            default.update(word="Dim cell", key="d")
            validator.save_decisions(decisions)
            saved_default, = (item for item in validator.load_decisions() if item.get("review_default"))
            self.assertEqual((saved_default["word"], saved_default["key"]), ("Dim cell", "d"))

    def test_legacy_marker_cannot_complete_an_ambiguous_channel(self):
        with TemporaryDirectory() as folder:
            sample = Path(folder)
            review = sample / "ROI Validation Results"
            review.mkdir()
            (review / "roi_verification_results_ch0.tsv").write_text("ROI_ID\tDecision\tNote\n1\tMAYBE\t\n")
            (sample / "sample_predict_original_ch0.tif").touch()
            self.assertEqual(validator.get_channel_validation_status(folder, 0), "partial")

            (review / "_validation_complete").touch()
            self.assertEqual(validator.get_channel_validation_status(folder, 0), "complete")
            (sample / "sample_predict_original_ch1.tif").touch()
            self.assertEqual(validator.get_channel_validation_status(folder, 0), "partial")
            (review / "_validation_complete_ch0").touch()
            self.assertEqual(validator.get_channel_validation_status(folder, 0), "complete")

    def test_image_and_context_axes_exist_with_one_or_many_channels(self):
        for count in (1, 2, 4):
            with self.subTest(channels=count):
                figure = Figure()
                color, gray, nearby, merge, context = _build_review_axes(figure, count)
                self.assertEqual([len(color), len(gray), len(nearby)], [count] * 3)
                self.assertIsNot(merge, context)
                self.assertGreater(context.get_position().height, 0)
                self.assertEqual(len(figure.axes), count * 3 + 2)

    def test_editing_one_label_preserves_neighbors_and_saved_decisions(self):
        with TemporaryDirectory() as folder:
            sample = Path(folder)
            mask_path = sample / "sample_predict_original_ch0.tif"
            original = np.zeros((10, 12), dtype=np.uint16)
            original[1:3, 1:3] = 11
            original[5:7, 6:8] = 900
            original[5:7, 8:10] = 901
            tifffile.imwrite(mask_path, original)
            val_dir = sample / "ROI Validation Results"
            val_dir.mkdir()
            decisions = val_dir / "roi_verification_results_ch0.tsv"
            decisions.write_text("ROI_ID\tDecision\tNote\n11\tYES\tprior decision\n")

            reviewer = RoiVerifierApp.__new__(RoiVerifierApp)
            reviewer.review_label = None
            reviewer.filtered_mask_path = str(mask_path)
            reviewer.filtered_mask = reviewer._read_prediction()
            reviewer.props = [{"label": 900}]
            reviewer.val_channel = 0
            reviewer.update_roi_display = Mock()
            region = np.s_[4:9, 5:11]
            edited = original[region] == 900
            edited[1, 1] = False  # erase one pixel of the target
            edited[3, 1] = True   # add one pixel of background
            edited[1, 3] = True   # brush crossed a neighboring prediction

            self.assertTrue(reviewer._apply_mask_edit(0, region, edited))
            expected = original.copy()
            expected[5, 6] = 0
            expected[7, 6] = 900
            np.testing.assert_array_equal(tifffile.imread(mask_path), expected)
            np.testing.assert_array_equal(tifffile.imread(_prediction_baseline_path(str(mask_path), 0)), original)
            self.assertEqual(reviewer.props[0], {"label": 900, "bbox-0": 5, "bbox-1": 6,
                                                "bbox-2": 8, "bbox-3": 8})
            reviewer.update_roi_display.assert_called_once_with(recalc_roi=False)
            self.assertTrue(reviewer.focused_review)
            self.assertEqual(get_change_state(folder, 0, str(mask_path))["pending_ids"], [900, 901])
            self.assertEqual(get_review_decision(folder, 0, 11)["Note"], "prior decision")
            self.assertFalse(reviewer._apply_mask_edit(0, region, edited))

            save_review_decision(folder, 0, str(mask_path), 900, "YES", "reshaped")
            save_review_decision(folder, 0, str(mask_path), 901, "NO", "neighbor")
            self.assertEqual(get_change_state(folder, 0, str(mask_path))["status"], "current")
            self.assertIn("900\tYES\treshaped", decisions.read_text())

            # An edit opened before the TIFF changed must not overwrite the other writer's mask.
            tifffile.imwrite(mask_path, original.astype(np.uint32), description="Another edit")
            with self.assertRaisesRegex(RuntimeError, "mask changed"):
                reviewer._apply_mask_edit(0, region, edited)
            np.testing.assert_array_equal(tifffile.imread(mask_path), original)

    def test_erasing_entire_cell_requires_a_review_decision_instead(self):
        crop = np.array([[7, 8], [0, 0]], dtype=np.uint16)
        with self.assertRaisesRegex(ValueError, "Artifact"):
            merge_cell_crop(crop, 7, crop == 8)

    def test_outline_encloses_exactly_the_label_pixels(self):
        mask = np.zeros((19, 22), dtype=bool)
        np.fill_diagonal(mask[:9, :9], True)  # A thin stroke touching the crop edge.
        mask[4:12, 12:18] = True
        mask[6:10, 14:16] = False  # A hole in a second component of the same label.
        mask[-1, -1] = True
        top, left = 4513, 4207
        xy = _roi_contour_xy(mask, top, left)
        y, x = np.indices(mask.shape)
        centers = np.column_stack((x.ravel()+left+0.5, y.ravel()+top+0.5))
        inside = np.zeros(mask.size, dtype=bool)
        breaks = np.flatnonzero(np.isnan(xy[:, 0]))
        for vertices in np.split(xy, breaks):
            loop = vertices[np.isfinite(vertices).all(axis=1)]
            np.testing.assert_array_equal(loop[0], loop[-1])
            inside ^= PlotPath(loop).contains_points(centers)
        np.testing.assert_array_equal(inside.reshape(mask.shape), mask)

    def test_individual_edit_saves_one_source_pixel_in_large_field(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scanner_predict_original_ch0.tif"
            source = np.zeros((153, 8201), dtype=np.uint16)
            source[71:77, 6998:7004] = 31
            source[71:77, 7005] = 82
            tifffile.imwrite(path, source)
            app = RoiVerifierApp.__new__(RoiVerifierApp)
            app.review_label = None
            app.filtered_mask_path = str(path)
            app.filtered_mask = app._read_prediction()
            app.props = [{"label": 31}]
            app.val_channel = 0
            app.update_roi_display = Mock()
            region = np.s_[50:96, 6970:7040]
            edited = source[region] == 31
            edited[27, 33] = True
            self.assertTrue(app._apply_mask_edit(0, region, edited))
            expected = source.copy()
            expected[77, 7003] = 31
            np.testing.assert_array_equal(tifffile.imread(path), expected)
