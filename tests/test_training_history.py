"""Regression tests for the loss data and plots exported with a model."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from cellmatchr.training_history import series_labels
from cellmatchr.training_report import learning_curve, read_history, save_history


class TrainingHistoryTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.folder = Path(work.name)
        self.curve = self.folder / "learning_curve.png"
        self.components = self.folder / "loss_components.png"
        self.path = self.folder / "learning_history.json"

    def rows(self):
        with self.curve.with_name("learning_history.csv").open(encoding="utf-8-sig") as stream:
            return list(csv.DictReader(stream))

    def test_cellpose_omits_placeholders_but_keeps_measured_zeros(self):
        val = [0.] * 21
        val[0], val[5], val[20] = 2.0, 1.0, .5
        raw = {"train_loss": [1.] * 21, "val_loss": val}
        # Previously stored files do not have coordinate metadata.
        self.path.write_text(json.dumps(raw))
        old = read_history(self.folder, "cellpose")
        save_history(self.folder, raw, backend="cellpose")
        history = read_history(self.folder, "cellpose")
        self.assertEqual(old, history)
        self.assertEqual([step for step, v in zip(history["_steps"]["val_loss"],
                                                  history["val_loss"]) if v is not None],
                         [1, 6, 11, 21])
        self.assertEqual(history["val_loss"][10], 0.)
        self.assertEqual(history["_unit"], "epoch")
        learning_curve(history, self.curve)
        self.assertFalse(self.components.exists())
        rows = self.rows()
        self.assertEqual(rows[1]["val_loss"], "")
        self.assertEqual(rows[10]["val_loss"], "0.0")

    def test_stardist_components_and_nonfinite_gaps(self):
        save_history(self.folder, {"loss": [1., float("nan"), .5],
                                   "val_loss": [1., 0., float("inf")],
                                   "prob_loss": [.7, .8, .3], "dist_loss": [.3, .2, .2]})
        history = read_history(self.folder, "stardist")
        self.assertNotIn("NaN", self.path.read_text())
        self.assertEqual(history["val_loss"], [1., 0., None])
        self.assertTrue(history["_notes"])
        learning_curve(history, self.curve)
        self.assertTrue(self.components.exists())
        self.assertEqual(self.rows()[1]["loss"], "")

    def test_microsam_epoch_boundary_shares_tag_and_step_with_next_batch(self):
        try:
            from tensorboard.compat.proto.event_pb2 import Event
            from tensorboard.compat.proto.summary_pb2 import Summary
            from tensorboard.summary.writer.event_file_writer import EventFileWriter
        except ImportError:
            self.skipTest("Micro-SAM logging requires TensorBoard")
        writer = EventFileWriter(str(self.folder / "logs" / "model"))
        try:
            for step, tag, value in [
                (0, "train/loss", .2), (0, "train/instance_loss", 2),
                (12, "validation/loss", .3), (12, "validation/model_iou", .9),
                (12, "train/instance_loss", 1.8), (12, "validation/metric", .6),
                (12, "train/loss", .4), (12, "train/instance_loss", 1.2),
                (24, "validation/loss", .2), (24, "validation/instance_loss", .8)
            ]:
                scalar = Summary.Value(tag=tag, simple_value=value)
                writer.add_event(Event(step=step, summary=Summary(value=[scalar])))
        finally:
            writer.close()
        history = read_history(self.folder, "microsam")
        self.assertEqual(history["_steps"]["train/instance_loss"], [0, 12])
        self.assertEqual(history["_steps"]["validation/instance_loss"], [12, 24])
        self.assertAlmostEqual(history["train/instance_loss"][1], 1.2, places=5)
        self.assertAlmostEqual(history["validation/instance_loss"][0], 1.8, places=5)
        self.assertEqual(history["_unit"], "step")
        self.assertTrue(history["_notes"])
        labels = series_labels(history)
        self.assertEqual(next(iter(labels)), "train/instance_loss")
        self.assertIn("Interactive", labels["train/loss"])
        self.assertIn("Automatic", labels["validation/instance_loss"])
        learning_curve(history, self.curve)
        self.assertTrue(self.components.exists())
        rows = self.rows()
        self.assertEqual([row["Step"] for row in rows], ["0", "12", "24"])
        self.assertEqual(rows[0]["validation/loss"], "")
        self.assertEqual(rows[2]["train/loss"], "")

    def test_missing_or_single_observation_still_yields_thumbnail(self):
        self.assertEqual(read_history(self.folder, "microsam"), {})
        for history in ({}, {"train_loss": [1.2]}, {"loss": [None]}):
            learning_curve(history, self.curve)
            with Image.open(self.curve) as image:
                image.verify()


if __name__ == "__main__":
    unittest.main()
