"""The offline report must retain the scope and uncertainty of the saved scores."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from cellmatchr.training_report import object_scores
from cellmatchr.training_summary import write_summary


class TrainingSummaryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        truth = np.array([[1, 0, 2, 0]])
        self.entry = {
            "sample": 'Left & <right>', "channel": 0, "review_level": "mask_correction",
            "roi_applied": True, "role": "Settings selection",
            "before": object_scores(np.zeros_like(truth), truth),
            "after": object_scores(np.array([[1, 0, 2, 3]]), truth),
            "validated_cell_count": 0, "artifact_count": 1,
            "manual_additions": {"reference_count": 2, "before": 0, "after": 2},
        }
        self.report = {
            "model": "Test <script> & 'x'", "backend": "microsam", "starting_model": "vit_b_lm",
            "validation_plan": {"mode": "whole_image"}, "validation": [self.entry],
            "training_tiling": {"tile_shape": [2048, 2048], "halo": [256, 256]},
            "training_sources": [{"project": "/tmp/a & b", "seg_run": "S", "channel": 0}],
            "training_images": [{"sample": "image_3", "original_proposals": 3,
                                 "manually_added_ids": [4], "incorrect_predictions": 1}],
            "preprocess": "brightfield_invert", "advanced": {"freeze_encoder": True},
        }

    def render(self):
        path = write_summary(self.folder, self.report)
        self.assertEqual(path, self.folder / "report.html")
        return path.read_text(encoding="utf-8")

    def test_escapes_text_and_preserves_review_scope(self):
        self.report.update(notes=["<img>"], skipped=["x<y"], training_roi_warnings=["A > B"])
        page = self.render()
        for message in ("Left &amp; &lt;right&gt;", "&lt;script&gt;", "&lt;img&gt;", "x&lt;y", "A &gt; B",
                        "Inverted brightfield", "2048 × 2048", "0.00% → 80.00%", "+80.00 pp",
                        "Settings selection", "0 validated cells", "manually added reference cells",
                        "bulk corrections", "without the Step 3 object filters", "same subject"):
            self.assertIn(message, page)
        self.assertNotIn("<script", page)
        self.assertNotIn("learning_curve.png", page)
        self.assertIn("<td>—</td>", page)  # Undefined precision before training.

    def test_relative_assets_sparse_steps_and_explicit_evaluation(self):
        files = ("learning_curve.png", "loss_components.png", "image_1_reviewed.png",
                 "image_1_before.png", "image_1_after.png")
        for name in files:
            (self.folder / name).touch()
        self.entry["whole"] = {"before": self.entry["before"], "after": self.entry["after"]}
        self.report.update(evaluation_settings={"Min area": "400 px"},
                           history={"validation/instance_loss": [.9, .3, None],
                                    "_steps": {"validation/instance_loss": [12, 23, 35]},
                                    "_unit": "step", "_notes": ["Skipped <1>"]})
        page = self.render()
        for name in files:
            self.assertIn(f'src="{name}"', page)
        self.assertIn("Whole image including pixels outside the ROI", page)
        self.assertIn("400 px", page)
        self.assertNotIn("without the Step 3 object filters", page)
        self.assertIn("Last step", page)
        self.assertIn("<td>23</td>", page)
        self.assertNotIn("<td>35</td>", page)
        self.assertIn("Skipped &lt;1&gt;", page)
        self.assertNotIn(str(self.folder), page)

    def test_old_reports_do_not_infer_completion_from_requests_or_validation_logs(self):
        self.report.update(epochs=20, recorded_epochs=35,
                           history={"val_loss": [.4, .3, .2], "_steps": {"val_loss": [1, 6, 11]}})
        page = self.render()
        self.assertIn("Epochs requested</dt><dd>20</dd>", page)
        self.assertIn("Epochs completed</dt><dd>—</dd>", page)
        self.assertIn("Selected epoch</dt><dd>—</dd>", page)
        self.assertNotIn("trainer completed", page)

    def test_overlapping_fields_and_export_errors(self):
        self.report.update(history_error="Missing & incomplete", curve_error="Plot unavailable",
                           csv_error="Permission denied", history={"_notes": ["Empty history"]})
        for mode, message in (("patch", "targets previous errors"),
                              ("training_image", "trained on this image")):
            with self.subTest(mode=mode):
                self.report["validation_plan"]["mode"] = mode
                page = self.render()
                for text in (message, "Missing &amp; incomplete", "Plot unavailable",
                             "Permission denied", "Empty history", "F1 score"):
                    self.assertIn(text, page)

    def test_empty_validation_has_no_improvement_claim(self):
        self.report["validation"] = []
        self.assertIn("No validation images were scored", self.render())
        empty = np.zeros((1, 2))
        self.report["validation"] = [dict(self.entry, before=object_scores(empty, empty),
                                          after=object_scores(empty, empty))]
        page = self.render()
        self.assertIn("No reference cells", page)
        self.assertIn("— → —", page)
