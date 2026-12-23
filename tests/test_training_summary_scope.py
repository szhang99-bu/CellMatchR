"""The HTML report identifies the primary score and only shows supported comparisons."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from cellmatchr.training_report import _select_scores, object_scores
from cellmatchr.training_summary import write_summary


class TrainingSummaryScopeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        truth = np.array([[1, 0, 2]])
        detected = object_scores(truth, truth)
        missed = object_scores(np.zeros_like(truth), truth)
        self.roi = dict(before=missed, after=detected)
        self.whole = dict(before=detected, after=missed)

    def render(self, entries, repeated=0, warnings=None):
        report = dict(model="Run", backend="cellpose", validation_plan={"mode": "automatic"},
                      validation=entries, advanced={"sampling_focus": "missed_cells"},
                      repeated_training_tiles=repeated, training_tiling={"training_tiles": 130},
                      **_select_scores(self.folder, entries, warnings or []))
        return write_summary(self.folder, report).read_text(encoding="utf-8")

    def test_roi_primary_retains_whole_scores_without_calling_patch_an_image(self):
        page = self.render([dict(sample="One", roi_scores=self.roi, whole_scores=self.whole,
                                 crop=[1, 20, 1, 10])], repeated=129)
        self.assertIn("Inside drawn ROIs", page)
        self.assertIn("Whole validation fields including pixels outside the ROI · F1 100.00% → 0.00%", page)
        self.assertIn("Whole patch including pixels outside the ROI", page)
        self.assertNotIn("Whole image including pixels outside the ROI", page)
        self.assertIn("129 of 130", page)
        self.assertIn("second copy", page)

    def test_missing_boundary_keeps_roi_results_separate_and_escapes_warning(self):
        page = self.render([dict(sample="One", roi_scores=self.roi, whole_scores=self.whole),
                            dict(sample="Two", whole_scores=self.whole)], warnings=["Missing <ROI> & image"])
        self.assertIn("Missing &lt;ROI&gt; &amp; image", page)
        self.assertIn("Whole validation fields", page)
        self.assertIn("Only some validation fields", page)
        self.assertIn("Inside the drawn ROI · F1 0.00% → 100.00%", page)
        self.assertNotIn("Whole validation fields including pixels", page)
        self.assertIn("did not change the relative weight", page)

    def test_mixed_fields_do_not_imply_a_whole_image_score(self):
        page = self.render([dict(sample="One", roi_scores=self.roi),
                            dict(sample="Two", whole_scores=self.whole)])
        self.assertIn("Mixed scoring regions", page)
        self.assertIn("combined score includes both scopes", page)
        self.assertNotIn("including pixels outside the ROI", page)
