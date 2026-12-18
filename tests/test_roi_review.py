"""Individual Review must keep whole labels and scope completion to the drawn ROI."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import tifffile

from cellmatchr import analysis, validator
from cellmatchr.analysis_inputs import fully_reviewed, image_review_scope, import_project_run
from cellmatchr.retraining import collect_examples
from cellmatchr.roi_review import cached_roi_ids, roi_review_complete
from cellmatchr.slide_roi_preview import MASK_FOLDER, slide_crop_mask, slide_review_ids
from cellmatchr.training_gallery import scan_library
from cellmatchr.validation_state import (get_change_state, prediction_baseline_path,
                                        saved_review_rows, save_edited_mask)


class SlideReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / "Segmentation"
        self.sample = self.run / "Brain_slice01_roi01_FULLRES_cortex"
        self.validation = self.sample / "ROI Validation Results"
        self.validation.mkdir(parents=True)
        self.tsv = self.validation / validator.get_output_filename(0)
        self.prediction = self.sample / "Brain_predict_original_ch0.tif"
        self.labels = np.zeros((20, 24), np.uint16)
        self.labels[0:4, 0:4] = 1     # Fully outside, low ID.
        self.labels[6:8, 7:9] = 7     # Fully inside.
        self.labels[7:9, 18:23] = 12  # Entirely outside.
        self.labels[10:13, 1:7] = 25  # Centroid outside, overlap.
        self.labels[13:15, 14:19] = 40  # Exactly one boundary pixel.
        self.labels[14, 14] = 0
        tifffile.imwrite(self.prediction, self.labels)
        tifffile.imwrite(self.sample / "Brain_split_ch0.tif", self.labels * 20)
        self.region = np.zeros_like(self.labels, dtype=np.uint8)
        self.region[4:16, 5:15] = 255
        self.folder = self.root / "VSI_Converted_TIFF" / MASK_FOLDER
        self.folder.mkdir(parents=True)
        self.path = self.folder / "Brain_slice01_roi01_cortex_mask_fullres.tif"
        tifffile.imwrite(self.path, self.region)
        dialogs = patch.object(validator, "messagebox")
        self.dialogs = dialogs.start()
        self.addCleanup(dialogs.stop)

    def open(self, *, inside=True, review_label=None):
        app = validator.RoiVerifierApp.__new__(validator.RoiVerifierApp)
        app.project_path, app.val_channel = str(self.sample), 0
        app.filtered_mask_path, app.output_file_path = str(self.prediction), str(self.tsv)
        app.slide_review, app.review_inside_roi = True, inside
        app.focused_review = app.repair_review = False
        app._inside_ids, app._outside_ids = None, set()
        app._edited_label_ids = set()
        app.review_label = review_label
        app.on_repair_finished = app._mask_editor = None
        app.on_label_review_finished = Mock() if review_label else None
        app.current_roi_index = 0
        app.channel_config, app.slider_widgets = [], []
        app.on_close_callback = Mock()
        app.root, app.notes_text, app.decision_var = Mock(), Mock(), Mock()
        app.notes_text.get.return_value = "test"
        app.decision_var.get.return_value = "YES"
        app.update_roi_display = Mock()
        app.load_data()
        return app

    def test_toggle_between_partial_reviews_and_finish(self):
        app = self.open()
        self.assertEqual([r["label"] for r in app.props], [7, 25, 40])
        self.assertEqual(app.props[1]["bbox-1"], 1)  # The entire cell remains visible.
        app.save_and_next()
        self.assertFalse(roi_review_complete(self.sample, 0))
        self.assertIsNone(image_review_scope(self.sample, [0]))
        app = self.open(inside=False)
        self.assertEqual([r["label"] for r in app.props], [1, 12, 25, 40])
        app.save_and_next()
        app = self.open()
        self.assertEqual([r["label"] for r in app.props], [25, 40])
        app.save_and_next()
        app.save_and_next()
        app.finish_session()
        self.assertTrue(roi_review_complete(self.sample, 0))
        self.assertEqual(image_review_scope(self.sample, [0]), "roi")
        self.assertFalse(fully_reviewed(self.sample, [0]))
        self.assertTrue(fully_reviewed(self.sample, [0], within_roi=True))
        self.assertFalse(fully_reviewed(self.sample, [0, 1], within_roi=True))
        self.assertTrue(analysis.is_validation_complete(str(self.sample), 0, within_roi=True))
        self.assertFalse(analysis.is_validation_complete(str(self.sample), 0))
        self.assertEqual([r["label"] for r in self.open(review_label="YES").props], [7, 25, 40])
        self.assertEqual(self.open().total_rois, 0)
        self.assertFalse((self.validation / validator.get_completion_marker(0)).exists())
        app = self.open(inside=False)
        self.assertEqual([r["label"] for r in app.props], [12])
        app.save_and_next()
        app.finish_session()
        self.assertTrue(fully_reviewed(self.sample, [0]))
        self.assertEqual(image_review_scope(self.sample, [0]), "whole")
        self.assertEqual(set(saved_review_rows(self.sample, 0)), {1, 7, 12, 25, 40})
        self.assertEqual(len(self.tsv.read_text().splitlines()), 6)
        self.assertEqual(self.open(inside=False, review_label="YES").total_rois, 5)
        self.dialogs.showerror.assert_not_called()

    def test_edited_cells_outside_stay_pending_and_training_uses_only_roi(self):
        self.tsv.write_text("ROI_ID\tDecision\tNote\n7\tYES\tkeep\n")
        edited = self.labels.copy()
        edited[10, 5] = 0
        tifffile.imwrite(prediction_baseline_path(self.prediction, 0), self.labels)
        save_edited_mask(str(self.prediction), 0, self.labels, edited)
        app = self.open()
        self.assertEqual([r["label"] for r in app.props], [25, 40])
        app.save_and_next()
        app.save_and_next()
        app.finish_session()
        self.assertEqual(get_change_state(self.sample, 0)["pending_ids"], [1, 12])
        self.assertTrue(roi_review_complete(self.sample, 0))
        examples, _ = collect_examples(str(self.run), 0)
        self.assertEqual(examples[0]["label_ids"], {"YES": [7, 25, 40]})
        self.assertFalse(collect_examples(str(self.run), 0, limit_training_to_roi=False)[0])
        sources = [{"project": str(self.root), "seg_run": self.run.name, "channel": 0}]
        ready, unavailable, _, _ = scan_library(sources, True)
        self.assertTrue(ready[0]["verified"] and ready[0]["roi_only"])
        self.assertFalse(unavailable)
        ready, unavailable, _, pending = scan_library(sources, False)
        self.assertFalse(ready)
        self.assertTrue(unavailable[0]["roi_only"])
        self.assertFalse(unavailable[0]["verified"])
        self.assertIn("whole-image review", pending[0])
        self.assertEqual([r["label"] for r in self.open(inside=False).props], [1, 12])
        self.dialogs.showerror.assert_not_called()
        self.dialogs.showwarning.assert_not_called()

    def test_import_and_changed_region(self):
        app = self.open()
        for _ in app.props:
            app.save_and_next()
        app.finish_session()
        project = self.root / "other"
        record = import_project_run(project, self.run, "Cortex")
        copied = project / "Analysis_Inputs" / record["folder"] / "Segmentation" / self.sample.name
        self.assertTrue(fully_reviewed(copied, [0], within_roi=True))
        self.assertFalse(fully_reviewed(copied, [0]))
        tifffile.imwrite(self.path, np.ones_like(self.region), description="new drawing")
        self.assertIsNone(cached_roi_ids(self.sample, 0))
        self.assertFalse(roi_review_complete(self.sample, 0))
        self.assertEqual([r["label"] for r in self.open().props], [1, 12])
        self.dialogs.showerror.assert_not_called()

    def test_missing_empty_and_mismatched_regions_never_fall_back_to_all(self):
        self.path.unlink()
        self.open()
        for mask in (np.zeros_like(self.region), np.ones((8, 8), np.uint8)):
            tifffile.imwrite(self.path, mask)
            self.open()
        self.assertEqual(self.dialogs.showerror.call_count, 3)
        self.assertFalse(self.tsv.exists())
        self.assertEqual(self.open(inside=False).total_rois, 5)
        self.assertFalse(fully_reviewed(self.sample, [0]))

    def test_no_overlap_is_not_a_whole_image_completion(self):
        self.region[:] = 0
        self.region[19, 23] = 1
        tifffile.imwrite(self.path, self.region)
        self.assertEqual(self.open().total_rois, 0)
        self.assertIn("No cells", self.dialogs.showinfo.call_args.args[1])
        self.assertFalse(fully_reviewed(self.sample, [0]))
        self.assertEqual(self.open(inside=False).total_rois, 5)

    def test_native_strips_and_padded_tiles_keep_every_touching_id_once(self):
        for options in ({"rowsperstrip": 2}, {"tile": (16, 16)}):
            with self.subTest(options=options):
                tifffile.imwrite(self.path, self.region, compression="deflate", **options)
                self.assertEqual(slide_review_ids(self.labels, self.path), {7, 25, 40})

    def test_legacy_polygon_includes_exact_edge_but_not_empty_bounding_box(self):
        path = self.path.with_name("Brain_slice01_roi01_cortex_mask_overview.tif")
        tifffile.imwrite(path, self.region)
        vector = self.folder / "Brain_slice01_roi01_cortex_overview.geojson"
        vector.write_text(json.dumps({"features": [{
            "properties": {"vsi_base": "Brain", "slice_one_indexed": 1},
            "geometry": {"coordinates": [[[0, 0], [19, 0], [0, 19], [0, 0]]]},
        }]}))
        meta = self.folder.parent / "intermediate_files" / "Brain_slice01_overview_meta.json"
        meta.parent.mkdir()
        meta.write_text(json.dumps({"scale_overview_per_full": 1, "overview_size_wh": [20, 20],
                                    "full_size_wh": [20, 20]}))
        labels = np.zeros((20, 20), np.uint16)
        labels[9, 10:17] = 3
        labels[19, 2:20] = labels[2:20, 19] = 6
        labels[0, 0] = 7
        expected, method = slide_crop_mask(path, labels.shape)
        self.assertEqual(method, "saved polygon")
        self.assertEqual(slide_review_ids(labels, path), {3, 7})
        self.assertEqual(slide_review_ids(labels, path), set(np.unique(labels[expected])) - {0})
