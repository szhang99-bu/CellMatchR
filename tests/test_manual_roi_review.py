"""Whole-field repair, offline archives and scoped individual review."""
from pathlib import Path
import io
import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import numpy as np
import tifffile
from cellmatchr.manual_roi_review import (AddedROIReview, _guide_outline, _overlay_preview,
                                         _saved_objects, original_additions)
from cellmatchr.roi_editor import _find_mask, _previous_editor_ids, _prediction_baseline_path
from cellmatchr.validation_state import get_change_state, save_review_decision, sidecar_path


class WholeImageRepairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name)/"Segmentation"
        self.field = self.run/"one"
        self.field.mkdir(parents=True)
        self.path = self.field/"one_predict_original_ch0.tif"
        self.mask = np.zeros((130, 150), np.uint16)
        self.mask[30:48, 40:57] = 7
        self.mask[70:88, 90:100] = 8
        self.mask[50:54, 60:65] = 1  # untouched model prediction
        tifffile.imwrite(self.path, self.mask)
        tifffile.imwrite(self.field/"one_split_ch0.tif", self.mask)
        (self.field/"_manual_additions_ch0.tsv").write_text("label_id\n7\n8\n")
        (self.field/"_manual_deletions_ch0.tsv").write_text("label_id\treason\n9\tARTIFACT\n")
        self.app = AddedROIReview(str(self.run), 0)
        self.app._active_mask = self.mask.copy()
        self.app._guide_ids = original_additions(self.app.samples[0], 0, self.mask)
        self.app._loaded_mask_stamp = self.app._mask_stamp(self.path)
        self.drawing = np.zeros_like(self.mask)
        self.app._add_lyr = Mock(native=self.drawing)

    def test_legend_identifies_only_surviving_predictions(self):
        sample = self.app.samples[0]
        unknown = _saved_objects(sample, 0, self.mask)
        self.assertIsNone(unknown.predictions)
        self.assertEqual(unknown.other, {1})
        baseline = self.mask.copy()
        baseline[baseline == 8] = 0
        baseline[1, 1] = 9  # deleted prediction; absent in active mask
        tifffile.imwrite(_prediction_baseline_path(str(self.path), 0), baseline)
        with patch("cellmatchr.manual_roi_review.repair_id_history", return_value=({8}, set())):
            groups = _saved_objects(sample, 0, self.mask)
        self.assertEqual(groups.guides, {7})  # an explicit manual record wins
        self.assertEqual(groups.predictions, {1})
        self.assertEqual(groups.repairs, {8})
        self.assertFalse(groups.other)

    def test_guides_have_clear_interiors_and_keep_shared_and_subpixel_edges(self):
        mask = np.zeros((17, 23), np.uint32)
        mask[:10, :10] = 7
        mask[:10, 10:20] = 8
        mask[13, 21] = 7   # single native pixel on an unsampled row and column
        mask[16, 22] = 2   # odd-sized image, protected object at the far edge
        guide = np.isin(mask, [7, 8])
        edge = _guide_outline(mask, guide)
        self.assertFalse(edge[2:8, 2:8].any())
        self.assertTrue(edge[0, :20].all())
        self.assertTrue(edge[:10, 9:11].all())
        self.assertTrue(edge[13, 21])
        self.assertFalse(edge[16, 22])
        preview = _overlay_preview(edge, 2)
        self.assertFalse(preview[2, 2])
        self.assertTrue(preview[6, 10])
        self.assertEqual(preview.shape, (9, 12))
        classes = np.array([[1, 0, 0], [2, 3, 0], [0, 0, 3]], np.uint8)
        np.testing.assert_array_equal(_overlay_preview(classes, 2), [[3, 0], [0, 3]])

    def test_archive_creates_fresh_ids_and_review_only_new(self):
        self.drawing[32:37,42:49] = 1
        self.drawing[34:37,49:52] = 2  # touching but a different labelled cell
        self.drawing[72:79,92:98] = 1
        ids, archive = self.app._save_batch(True)
        self.assertEqual(ids, {10, 11, 12})
        with ZipFile(archive) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(z.read("manual-additions-before-repair.tsv"), b"label_id\n7\n8\n")
            np.testing.assert_array_equal(tifffile.imread(io.BytesIO(z.read("mask-before-repair.tif"))), self.mask)
            self.assertEqual(json.loads(z.read("original-ids.json"))["archived_roi_ids"], [7,8])
        self.assertEqual(Path(_find_mask(str(self.field), 0)), self.path)
        baseline = tifffile.imread(_prediction_baseline_path(str(self.path), 0))
        np.testing.assert_array_equal(baseline, np.where(self.mask==1, self.mask, 0))
        log = (self.field/"_manual_additions_ch0.tsv").read_text().splitlines()[1:]
        self.assertEqual({int(row.split("\t")[0]) for row in log}, ids)
        active = tifffile.imread(self.path)
        self.assertEqual(set(np.unique(active)), {0,1,*ids})
        np.testing.assert_array_equal(active==1, self.mask==1)
        np.testing.assert_array_equal(np.isin(active,list(ids)), self.drawing!=0)
        self.assertEqual(original_additions(self.app.samples[0],0,active),set())
        self.assertEqual(_previous_editor_ids(str(self.field),0), {7,8,9,*ids})
        state = get_change_state(str(self.field),0,str(self.path))
        self.assertEqual(set(state["repair_review_ids"]), ids)
        self.assertEqual(set(state["pending_ids"]), {1,*ids})
        for key in ids:
            state = save_review_decision(str(self.field),0,str(self.path),key,"YES","")
        self.assertEqual(state["pending_ids"], [1])
        self.assertFalse(set(state["repair_review_ids"]) & set(state["pending_ids"]))
        self.assertFalse((self.field/"ROI Validation Results/_validation_complete_ch0").exists())

    def test_keep_and_overlap_and_stale_save(self):
        self.drawing[30:35,40:46] = 1
        with self.assertRaisesRegex(ValueError,"overlap"):
            self.app._save_batch(False)
        np.testing.assert_array_equal(tifffile.imread(self.path),self.mask)
        self.drawing.fill(0)
        self.drawing[3:8, 8:11] = 1
        ids, archive = self.app._save_batch(False)
        self.assertIsNone(archive)
        self.assertTrue(np.all(tifffile.imread(self.path)[self.mask!=0]==self.mask[self.mask!=0]))
        self.assertEqual(ids, {10})
        self.assertFalse((self.field/".roi_repair_archive").exists())
        tifffile.imwrite(self.path,self.mask,description="externally replaced")
        with self.assertRaisesRegex(RuntimeError,"changed"):
            self.app._save_batch(True)

    def test_second_batch_resumes_unreviewed_new_cells_only(self):
        self.drawing[2:5,2:6] = 1
        self.drawing[12:14,3:5] = 1
        ids, _ = self.app._save_batch(False)
        self.assertEqual(ids, {10,11})
        save_review_decision(str(self.field),0,str(self.path),10,"YES","first batch")
        self.drawing.fill(0)
        self.drawing[77:82,92:98] = 1
        next_ids, _ = self.app._save_batch(True)
        self.assertEqual(next_ids, {12})
        state = get_change_state(str(self.field),0,str(self.path))
        self.assertEqual(state["repair_review_ids"], [11,12])
        self.assertEqual(state["pending_ids"], [1,11,12])

    def test_archive_only_never_marks_unseen_predictions_as_reviewed(self):
        ids, archive = self.app._save_batch(True)
        self.assertFalse(ids)
        self.assertTrue(archive.is_file())
        state = get_change_state(str(self.field),0,str(self.path))
        self.assertEqual(state["repair_review_ids"], [])
        self.assertEqual(state["pending_ids"], [1])

    def test_mask_write_failure_rolls_back_active_log_and_queue(self):
        self.drawing[30:35,40:46] = 1
        log = self.field/"_manual_additions_ch0.tsv"
        prior = log.read_bytes()
        replace = os.replace
        def fail_mask(src, dest):
            if Path(src).name.startswith(".edited_mask_") and Path(dest)==self.path:
                raise OSError("simulated TIFF write failure")
            return replace(src, dest)
        with patch("cellmatchr.validation_state.os.replace", side_effect=fail_mask):
            with self.assertRaisesRegex(OSError, "simulated"):
                self.app._save_batch(True)
        self.assertEqual(log.read_bytes(), prior)
        np.testing.assert_array_equal(tifffile.imread(self.path), self.mask)
        self.assertTrue(self.drawing.any())
        self.assertFalse(Path(sidecar_path(str(self.field),0)).exists())

    def test_failed_archive_preserves_live_work(self):
        self.drawing[32:37,42:49] = 1
        with patch("cellmatchr.manual_roi_review.archive_originals",side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError,"disk full"):
                self.app._save_batch(True)
        np.testing.assert_array_equal(tifffile.imread(self.path),self.mask)
        self.assertTrue(self.drawing.any())
        self.assertFalse(Path(sidecar_path(str(self.field),0)).exists())
