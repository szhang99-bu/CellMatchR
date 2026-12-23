"""Exercise the comparison controller with synthetic child outputs and an isolated library."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from cellmatchr.training_comparison import ComparisonJob, _check_split, _train_one, make_trial
from cellmatchr.training_models import training_input_choices
from cellmatchr.training_report import compare_scores


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class TrainingComparisonTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.library = self.root / "Model library"
        previous = self.library / "Previous"
        previous.mkdir(parents=True)
        self.previous = previous / "old.pth"
        self.previous.write_bytes(b"existing weights")
        self.enterContext(patch.dict(os.environ, CELLMATCHR_MODEL_LIBRARY=str(self.library)))
        self.common = dict(project=str(self.root / "Project"), model_name="Example",
                           validation_mode="whole_image", validation_key="B")
        self.trials = [
            make_trial("microsam", "", "High recall", "local_bg_subtract"),
            make_trial("cellpose", "", "Short trial", "raw_percentile"),
            make_trial("stardist", "", "Default training", "brightfield_invert"),
        ]
        self.job = ComparisonJob()
        self.requests = []

    def run_trials(self, *outcomes, keep_all=False, scopes=None):
        """An integer represents matched cells out of four. None means no reference."""
        def launch(request, log):
            self.requests.append(request)
            number = len(self.requests)
            outcome = outcomes[number - 1]
            if isinstance(outcome, Exception):
                raise outcome
            if outcome == "cancel":
                self.job.terminate()
                raise RuntimeError("Trainer exited with code -15")

            work, args = Path(request["work"]), request["args"]
            model = work / f"trial-{number}"
            model.mkdir()
            (model / "optimizer.pt").write_bytes(b"training state")
            relative = {"microsam": "model.pth", "microsam2": "model.pt", "cellpose": "models/cpsam",
                        "stardist": "stardist"}[args["backend"]]
            weights = model / relative
            if args["backend"] == "stardist":
                weights /= "weights.h5"
            weights.parent.mkdir(exist_ok=True)
            weights.write_text(str(number), encoding="ascii")
            report = Path(args["project"]) / "Training_Reports" / model.name / "report.json"
            report.parent.mkdir(parents=True)
            epochs = dict(requested_epochs=args["epochs"], completed_epochs=2, selected_epoch=1)
            record = dict(model_path=str(model / relative), model_relative_path=relative,
                          report_path=str(report), name=args["model_name"], **epochs)
            (work / "result.json").write_text(json.dumps(record), encoding="utf-8")
            reference = 0 if outcome is None else 4
            before = dict(true_positive=0, false_positive=0, missed_cell=reference)
            after = dict(true_positive=outcome or 0, false_positive=int(outcome is None),
                         missed_cell=reference - (outcome or 0))
            comparison = compare_scores([dict(before=before, after=after)])
            entry = dict(sample="B", before=comparison["before"], after=comparison["after"])
            data = dict(model=args["model_name"], backend=args["backend"], validation=[entry],
                        validation_plan={"mode": args["validation_mode"]},
                        comparison=comparison, model_path=record["model_path"], **epochs)
            if scopes:
                region = scopes[number - 1]
                entry["roi_applied"] = region == "roi"
                data.update(score_scope=region, whole_comparison=comparison)
                if region == "roi":
                    data["roi_comparison"] = comparison
            report.write_text(json.dumps(data), encoding="utf-8")

        with patch.object(self.job, "_launch", side_effect=launch):
            folder, rows = self.job.run(self.common, self.trials[:len(outcomes)],
                                        expected=["A", "B"], keep_all=keep_all, log=lambda _: None)
        self.assertEqual(self.job.poll(), 0)
        self.assertEqual(self.previous.read_bytes(), b"existing weights")
        self.assertFalse(list(self.library.glob(".cmp-*")))
        self.assertFalse(list(self.library.rglob("optimizer.pt")))
        self.assertEqual(read_json(folder / "comparison.json")["runs"], rows)
        self.assertTrue((folder / "comparison.html").is_file())
        return rows

    def test_best_only_retains_first_tied_winner_and_preserves_every_report(self):
        rows = self.run_trials(1, 3, 3)
        self.assertEqual([r["rank"] for r in rows], [3, 1, 2])
        self.assertEqual([r["status"] for r in rows], ["Report only", "Saved", "Report only"])
        self.assertEqual({p.name for p in self.library.iterdir()}, {"Previous", "trial-2"})
        self.assertEqual(Path(rows[1]["model_path"]).read_bytes(), b"2")
        self.assertEqual(len({r["seed"] for r in self.requests}), 1)
        for trial, request, row in zip(self.trials, self.requests, rows):
            self.assertEqual(request["expected"], ["A", "B"])
            args = request["args"]
            self.assertEqual(args["validation_key"], "B")
            for key in ("backend", "base_model", "advanced", "epochs", "preset"):
                self.assertEqual(args[key], trial[key])
            self.assertEqual(args["preprocess_mode"], trial["preprocess"])
            report = Path(row["report_path"])
            self.assertEqual(read_json(report)["model_path"], row.get("model_path", ""))
            self.assertNotIn(".cmp-", report.with_suffix(".html").read_text(encoding="utf-8"))

    def test_cellpose_epoch_comparison_keeps_brightfield_input_for_every_run(self):
        choices = training_input_choices("brightfield_invert", "cellpose", True)
        selected = next(mode for mode, label in choices.items() if label == "Project setting")
        self.trials = [make_trial("cellpose", "cpsam", "Default training", selected, epochs=count)
                       for count in (20, 50, 100)]
        self.run_trials(1, 3, 2)
        self.assertEqual([r["args"]["epochs"] for r in self.requests], [20, 50, 100])
        self.assertEqual({r["args"]["preprocess_mode"] for r in self.requests}, {"brightfield_invert"})
        self.assertEqual({r["args"]["preset"] for r in self.requests}, {"Custom · Default training"})

    def test_microsam2_compares_builtin_and_saved_weights(self):
        saved = self.library / "Previous" / "custom.pt"
        saved.write_bytes(b"starting model")
        self.trials = [
            make_trial("microsam2", "", "Default training", "native"),
            make_trial("microsam2", str(saved), "Gentle follow-up", "brightfield_invert"),
        ]
        rows = self.run_trials(3, 4)
        self.assertEqual([r["args"]["base_model"] for r in self.requests], ["hvit_b_cells", str(saved)])
        self.assertTrue(all(r["args"]["advanced"]["freeze_encoder"] is False for r in self.requests))
        self.assertEqual(Path(rows[1]["model_path"]).name, "model.pt")
        self.assertEqual(saved.read_bytes(), b"starting model")
        summary = Path(rows[1]["report_path"]).with_suffix(".html").read_text(encoding="utf-8")
        self.assertIn("Micro-SAM2", summary)
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            make_trial("microsam2", str(self.previous), "Short trial", "native")

    def test_microsam2_sends_seed_to_isolated_trainer(self):
        observed = []

        def record(**kwargs):
            observed.append((os.environ.get("CELLMATCHR_TRAINING_SEED"), kwargs["patch_seed"]))
            return {}

        with patch.dict(os.environ), patch("cellmatchr.training_comparison.train_model", side_effect=record):
            _train_one(dict(seed=42, args=dict(backend="microsam2"), work=str(self.root), expected=[]))
        self.assertEqual(observed, [("42", 42)])

    def test_keep_all_saves_files_and_directories_even_when_f1_is_zero(self):
        rows = self.run_trials(0, 2, 4, keep_all=True)
        self.assertEqual([r["rank"] for r in rows], [3, 2, 1])
        for row in rows:
            self.assertEqual(row["status"], "Saved")
            folder = self.library / f"trial-{row['number']}"
            manifest = read_json(folder / "model.json")
            weights = Path(row["model_path"])
            self.assertEqual(folder / manifest["model_relative_path"], weights)
            self.assertEqual(manifest["model_path"], str(weights))
            if weights.is_dir():
                weights /= "weights.h5"
            self.assertEqual(weights.read_text(encoding="ascii"), str(row["number"]))

    def test_changed_roi_cannot_beat_the_best_compatible_run(self):
        rows = self.run_trials(1, 4, 3, scopes=["roi", "whole", "roi"])
        self.assertEqual([r.get("rank") for r in rows], [2, None, 1])
        self.assertEqual(rows[1]["status"], "Unscored")
        self.assertIn("boundaries", rows[1]["error"])
        self.assertEqual(rows[2]["score_scope"], "roi")
        self.assertEqual(rows[2]["roi_comparison"], rows[2]["comparison"])
        self.assertIn("whole_comparison", rows[2])

    def test_scoring_mask_is_locked_for_copied_patch(self):
        mask = self.root / "drawn_roi.tif"
        mask.write_bytes(b"original")
        image = dict(key="A")
        patch = dict(image, crop=[0, 10, 20, 30], scoring_roi_path=str(mask))
        def check():
            _check_split(self.root / "split", ["A"], [image], [image], [patch],
                         (256, 256), (32, 32))
        check()
        mask.write_bytes(b"updated")
        with self.assertRaisesRegex(ValueError, "data changed"):
            check()

    def test_failed_and_empty_reference_trials_do_not_win_or_block_next_run(self):
        rows = self.run_trials(RuntimeError("No GPU memory"), None, 0)
        self.assertEqual([r["status"] for r in rows], ["Failed", "Unscored", "Saved"])
        self.assertIn("No GPU memory", rows[0]["error"])
        self.assertIn("reference", rows[1]["error"])
        self.assertEqual([r.get("rank") for r in rows], [None, None, 1])
        self.assertEqual([r["requested_epochs"] for r in rows], [t["epochs"] for t in self.trials])
        self.assertEqual([(r["completed_epochs"], r["selected_epoch"]) for r in rows],
                         [(None, None), (2, 1), (2, 1)])

    def test_no_usable_scores_does_not_publish_any_model(self):
        rows = self.run_trials(None, ValueError("Invalid mask"))
        self.assertFalse(any("rank" in row for row in rows))
        self.assertEqual(list(self.library.iterdir()), [self.previous.parent])

    def test_interrupted_child_cancels_queue_and_keeps_finished_best(self):
        rows = self.run_trials(2, "cancel", 4)
        self.assertEqual(len(self.requests), 2)
        self.assertEqual([r["status"] for r in rows], ["Saved", "Canceled"])
        self.assertEqual(Path(rows[0]["model_path"]).read_bytes(), b"1")

    def test_comparison_requires_multiple_runs_and_reserved_data(self):
        with patch.object(ComparisonJob, "_launch") as launch:
            with self.assertRaises(ValueError):
                self.job.run(self.common, self.trials[:1])
            with self.assertRaises(ValueError):
                ComparisonJob().run(dict(self.common, validation_mode="training_image"), self.trials)
            launch.assert_not_called()

    def test_locked_split_rejects_changed_selection_labels_crop_or_source(self):
        path = self.root / "split"
        mask = self.root / "mask.tif"
        mask.write_bytes(b"original")
        a = dict(key="A", accepted_ids=[1, 2], mask=str(mask))
        b = dict(key="B", crop=[10, 20, 30, 40])

        def check(training=a, validation=b, expected=("A", "B")):
            _check_split(path, expected, [training, validation], [training], [validation],
                         (256, 256), (32, 32))

        check()
        check()
        with self.assertRaises(ValueError):
            check(expected=("A", "C"))
        with self.assertRaises(ValueError):
            check(training=dict(a, accepted_ids=[1]))
        with self.assertRaises(ValueError):
            check(validation=dict(b, crop=[11, 21, 31, 41]))
        mask.write_bytes(b"edited")
        with self.assertRaises(ValueError):
            check()
