"""Regression tests for the loss data and plots exported with a model."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
from PIL import Image
import tifffile

from cellmatchr.retraining import export_trained_model, list_trained_models, train_model
from cellmatchr.training_history import epoch_counts, series_labels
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

    def checkpoint(self, output, epoch, best_epoch, protocol=2):
        folder = output / "checkpoints" / "cellmatchr_microsam"
        folder.mkdir(parents=True, exist_ok=True)
        state = dict(iteration=70000, epoch=epoch, best_epoch=best_epoch,
                     model_state={"epoch": 0, "data": b"x" * 8192})
        with zipfile.ZipFile(folder / "latest.pt", "w") as archive:
            archive.writestr("latest/data.pkl", pickle.dumps(state, protocol=protocol))

    def test_microsam_checkpoint_is_zero_based_and_rejects_unverified_counts(self):
        for data, expected in ((None, (None, None)), ((0, 0, 2), (1, 1)),
                               ((299, 285, 4), (300, 286)), ((500, 0, 2), (None, None)),
                               ((7, 8, 2), (8, None))):
            with self.subTest(checkpoint=data):
                if data:
                    self.checkpoint(self.folder, *data)
                self.assertEqual(epoch_counts(self.folder, "microsam", 500),
                                 dict(requested_epochs=500, completed_epochs=expected[0],
                                      selected_epoch=expected[1]))
        checkpoint = self.folder / "checkpoints" / "cellmatchr_microsam" / "latest.pt"
        checkpoint.write_bytes(b"incomplete")
        self.assertEqual(epoch_counts(self.folder, "microsam", 100),
                         dict(requested_epochs=100, completed_epochs=None, selected_epoch=None))

    def test_microsam2_reads_only_isolated_worker_counts(self):
        self.checkpoint(self.folder, 3, 1)
        self.assertIsNone(epoch_counts(self.folder, "microsam2", 10)["completed_epochs"])
        for done, selected, expected in ((4, 1, (4, 1)), (4, None, (4, None)), (5, 6, (5, None)),
                                         (11, 1, (None, None)), ("3", 2, (None, None)), (1, True, (1, None))):
            with self.subTest(completed=done, selected=selected):
                (self.folder / "training_epochs.json").write_text(json.dumps(
                    dict(completed_epochs=done, selected_epoch=selected)))
                self.assertEqual(epoch_counts(self.folder, "microsam2", 10),
                                 dict(requested_epochs=10, completed_epochs=expected[0], selected_epoch=expected[1]))

    def test_early_stopping_survives_follow_up_export_and_report_failure(self):
        for i, name in enumerate(("a", "b")):
            sample = self.folder / "Segmentation" / name
            review = sample / "ROI Validation Results"
            review.mkdir(parents=True)
            image = np.arange(256, dtype=np.uint16).reshape(16, 16)
            tifffile.imwrite(sample / f"{name}_split_ch1.tif", image + i)
            tifffile.imwrite(sample / f"{name}_predict_original_ch1_sam.tif", (image < 32).astype(np.uint32))
            (review / "roi_verification_results_ch1.tsv").write_text("ROI_ID\tDecision\n1\tYES\n")
            (review / "_validation_complete_ch1").touch()

        def train(train_pairs, val_pairs, output, epochs, base, settings):
            self.checkpoint(output, 14, 3)
            path = output / "model.pth"
            path.touch()
            return str(path)

        with patch.dict(os.environ, CELLMATCHR_MODEL_LIBRARY=str(self.folder / "models")), \
             patch.dict("cellmatchr.retraining.TRAINERS", {"microsam": train}), \
             patch("cellmatchr.training_report.build_report", side_effect=RuntimeError("report failed")):
            args = (str(self.folder), "Segmentation", 1, "microsam", 100)
            first = train_model(*args, "vit_b_lm", generate_report=True,
                                preset="Custom · Default training", advanced={"batch_size": 2})
            record, = list_trained_models("", "microsam")
            manifest = export_trained_model(record, str(self.folder)) / "model.json"
            for info in (record, json.loads(manifest.read_text()),
                         json.loads(Path(first["report_path"]).read_text())):
                self.assertEqual(info["preset"], "Custom · Default training")
                self.assertEqual(info["advanced"]["batch_size"], 2)
                self.assertEqual(info["preprocess"], "local_bg_subtract")
            second = train_model(*args, first["model_path"])
            self.assertEqual(second["recorded_epochs"], 30)
            self.assertTrue(second["history_complete"])
            for data in (first, record, json.loads(manifest.read_text()), second,
                         json.loads(Path(first["report_path"]).read_text())):
                self.assertEqual((data["epochs"], data["requested_epochs"], data["completed_epochs"],
                                  data["selected_epoch"]), (100, 100, 15, 4))
            # A legacy parent may have recorded 100 even if it stopped at 15.
            record.pop("completed_epochs")
            record["recorded_epochs"] = 100
            with patch("cellmatchr.retraining.list_trained_models", return_value=[record]):
                legacy = train_model(*args, first["model_path"])
            self.assertEqual(legacy["recorded_epochs"], 15)
            self.assertFalse(legacy["history_complete"])

    def test_stardist_requires_evidence_of_best_weights_and_uses_first_minimum(self):
        save_history(self.folder, {"loss": [1., .5, .3], "val_loss": [.4, .2, .2]})
        self.assertEqual(epoch_counts(self.folder, "stardist", 10),
                         dict(requested_epochs=10, completed_epochs=3, selected_epoch=None))
        model = self.folder / "cellmatchr_stardist"
        model.mkdir()
        (model / "weights_best.h5").touch()
        self.assertEqual(epoch_counts(self.folder, "stardist", 10)["selected_epoch"], 2)

    def test_cellpose_omits_placeholders_but_keeps_measured_zeros(self):
        val = [0.] * 21
        val[0], val[5], val[20] = 2.0, 1.0, .5
        raw = {"train_loss": [1.] * 21, "val_loss": val}
        # Previously stored files do not have coordinate metadata.
        self.path.write_text(json.dumps(raw))
        old = read_history(self.folder, "cellpose")
        save_history(self.folder, raw, backend="cellpose")
        self.assertEqual(epoch_counts(self.folder, "cellpose", 21),
                         dict(requested_epochs=21, completed_epochs=21, selected_epoch=21))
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
        save_history(self.folder, {"train_loss": [1.] * 20, "val_loss": val[:20]}, backend="cellpose")
        self.assertEqual(epoch_counts(self.folder, "cellpose", 20)["selected_epoch"], 20)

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
