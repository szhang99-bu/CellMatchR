"""Repair older manual additions without changing neighboring labels or deletions."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import tifffile
from cellmatchr.manual_roi_review import AddedROIReview, _neighbor_overlay, _review_region
from cellmatchr.roi_editor import _prediction_baseline_path
from cellmatchr.validation_state import get_change_state


class ManualRedrawTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name) / "Segmentation"
        self.field = self.run / "sample"
        self.field.mkdir(parents=True)
        self.path = self.field / "a_predict_original_ch0.tif"
        self.mask = np.zeros((211, 301), np.uint32)
        self.mask[90:106, 100:124] = 7
        self.mask[91:99, 124:128] = 19
        self.mask[1:3, 299:] = 4_000_000_000
        tifffile.imwrite(self.path, self.mask)
        tifffile.imwrite(self.field / "a_split_ch0.tif", np.arange(self.mask.size, dtype=np.uint16).reshape(self.mask.shape))
        self.additions = self.field / "_manual_additions_ch0.tsv"
        self.additions.write_text("label_id\n7\n7\n8\n")
        self.deletions = self.field / "_manual_deletions_ch0.tsv"
        self.deletions.write_text("label_id\treason\n8\tARTIFACT\n")
        self.baseline = Path(_prediction_baseline_path(str(self.path), 0))
        base = self.mask.copy()
        base[(base == 7) | (base == 4_000_000_000)] = 0
        base[1, 1] = 8
        tifffile.imwrite(self.baseline, base)
        self.review = AddedROIReview(str(self.run), 0)
        self.addCleanup(self.review._close_slide)

    def test_native_region_centers_shifts_at_edges_and_contains_large_rois(self):
        shape = (8988, 8356)
        self.assertEqual(_review_region(4368, 1832, 4391, 1871, shape),
                         (slice(4124, 4636), slice(1596, 2108)))
        self.assertEqual(_review_region(0, 8350, 2, 8355, shape),
                         (slice(0, 512), slice(7844, 8356)))
        self.assertEqual(_review_region(1000, 905, 1399, 1099, shape),
                         (slice(600, 1800), slice(505, 1500)))
        self.assertEqual(_review_region(0, 4, 0, 4, (1, 11)),
                         (slice(0, 1), slice(0, 11)))

    def test_all_protected_pixels_visible_including_adjacent_manual_addition(self):
        crop = np.zeros((32, 48), np.uint32)
        crop[5:25, 6:32] = 457
        crop[3:30, 16:23] = 695  # splits the target into two pieces
        crop[7:22, 32:37] = 8
        crop[0:3, 43:45] = 4_000_000_000
        target = crop == 457
        overlay, touching = _neighbor_overlay(crop, target)
        np.testing.assert_array_equal(overlay != 0, (crop != 0) & ~target)
        np.testing.assert_array_equal(touching, [8, 695])
        self.assertEqual(overlay[10, 19], 1)  # interior
        self.assertEqual(overlay[10, 16], 2)  # shared edge
        self.assertEqual(overlay[10, 15], 0)  # target side
        self.assertGreater(overlay[1, 44], 0)  # separate saved ROI

    def test_queue_native_crop_and_replacement(self):
        self.assertTrue(self.review._next_field())
        self.assertEqual([key for key, _ in self.review.entries], [7, 4_000_000_000])
        roi, region = self.review.entries[0]
        local = self.mask[region]
        edited = np.zeros_like(local, dtype=bool)
        y,x = (s.start for s in region)
        edited[92-y, 120-x:127-x] = True
        original_baseline = self.baseline.read_bytes()
        log = self.deletions.read_bytes()
        review_dir = self.field / "ROI Validation Results"
        review_dir.mkdir()
        (review_dir/"roi_verification_results_ch0.tsv").write_text(
            "ROI_ID\tDecision\tNote\n7\tYES\told\n19\tYES\tneighbor\n4000000000\tYES\tother\n")
        (review_dir/"_validation_complete_ch0").touch()
        self.review._save(edited)
        expected = self.mask.copy()
        expected[expected == 7] = 0
        expected[92, 120:124] = 7
        np.testing.assert_array_equal(tifffile.imread(self.path), expected)
        self.assertEqual(self.deletions.read_bytes(), log)
        self.assertEqual(self.baseline.read_bytes(), original_baseline)
        self.assertEqual(get_change_state(str(self.field),0,str(self.path))["pending_ids"],[7])

    def test_save_and_next_keeps_empty_and_confirms_separate_native_pieces(self):
        review = self.review
        review._next_field()
        roi_id, region = review.entries[0]
        native = np.zeros(self.mask[region].shape, dtype=np.uint8)
        review.brush = Mock(native=native)
        review.brush.separate_filled_objects.return_value = 0
        review.piece_warning = Mock()
        review._display_next = Mock()
        review._confirm_pieces = Mock(return_value=False)

        initial = self.path.read_bytes()
        review._save_and_next()
        self.assertEqual(review.index, 1)
        self.assertEqual(self.path.read_bytes(), initial)
        review.index = 0
        native[51, 51] = native[52, 52] = 1
        self.assertEqual(review._update_piece_warning(), 0)  # unfinished strokes
        review.piece_warning.setVisible.assert_called_with(False)
        native[70, 61] = 1
        review.brush.separate_filled_objects.return_value = 2
        review._save_and_next()
        review.piece_warning.setVisible.assert_called_with(True)
        review._confirm_pieces.assert_called_once_with(2)
        self.assertEqual(review.index, 0)
        self.assertEqual(self.path.read_bytes(), initial)

        review._confirm_pieces.return_value = True
        review._save_and_next()
        self.assertEqual(review.index, 1)
        expected = self.mask.copy()
        expected[expected == roi_id] = 0
        expected[region][native != 0] = roi_id
        np.testing.assert_array_equal(tifffile.imread(self.path), expected)

    def test_skip_empty_drawing_and_external_change(self):
        self.assertTrue(self.review._next_field())
        old = self.path.read_bytes()
        _, region = self.review.entries[0]
        with self.assertRaisesRegex(ValueError, "Draw a replacement"):
            self.review._save(np.zeros(self.mask[region].shape, dtype=bool))
        self.assertEqual(self.path.read_bytes(), old)
        tifffile.imwrite(self.path, self.mask, description="Changed elsewhere")
        with self.assertRaisesRegex(RuntimeError, "another window"):
            self.review._save(self.mask[region] == 7)

    def test_without_provenance_never_selects_an_object_by_shape(self):
        self.baseline.unlink()
        self.additions.unlink()
        self.assertFalse(self.review._next_field())
