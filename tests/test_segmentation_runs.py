import tempfile
import unittest
from pathlib import Path

from cellmatchr.file_paths import write_json_atomically
from cellmatchr.segmentation_runs import (
    archive_unfinished_run, check_run_settings, next_run_number, numbered_run_name,
    prediction_settings, run_display_name, save_run_settings, saved_run_settings, segmentation_run_lock,
)


class SegmentationRunTests(unittest.TestCase):
    def setUp(self):
        self.project = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = self.project / "Segmentation"

    def test_numbered_run_keeps_prefix_and_avoids_using_old_number(self):
        number = next_run_number(["Segmentation", "Segmentation_microsam_old", "Segmentation_4"])
        self.assertEqual(number, 5)
        name = numbered_run_name(number, "New filters")
        self.assertEqual(name, "Segmentation_5_New_filters")
        self.assertEqual(run_display_name(name), "Segmentation #5 · New_filters")
        self.assertEqual(numbered_run_name(2), "Segmentation_2")
        for suffix in ("../elsewhere", "other\\folder", "file?", "trailing."):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                numbered_run_name(2, suffix)

    def test_model_pass_records_settings_separately(self):
        first = prediction_settings({"seg_channels": "0", "seg_backend": "microsam"})
        second = prediction_settings({"seg_channels": "1", "seg_backend": "microsam2"})
        for group, settings in enumerate((first, second), 1):
            save_run_settings(self.folder, settings, self.project / "exports", self.project,
                              resume=False, group=group)
            check_run_settings(self.folder, settings, resume=True, group=group)
        with self.assertRaisesRegex(ValueError, "backend"):
            check_run_settings(self.folder, second, resume=True, group=1)
        with self.assertRaisesRegex(ValueError, "already has saved"):
            check_run_settings(self.folder, second, resume=False, group=2)
        record = saved_run_settings(self.folder, 1)
        self.assertEqual(record["settings"], first)
        self.assertEqual(record["source"], {"path": "exports", "relative": True})

    def test_resume_requires_original_per_channel_model_assignments(self):
        config = {"seg_channels": "0,1", "seg_per_channel_models_enabled": True,
                  "seg_per_channel_models": {"1": {"seg_backend": "microsam2",
                                                   "seg_microsam2_model": "hvit_b_cells"}}}
        original = prediction_settings(config)
        save_run_settings(self.folder, original, self.project / "images", self.project, resume=False)
        check_run_settings(self.folder, original, resume=True)
        config["seg_per_channel_models"]["1"]["seg_microsam2_model"] = "hvit_l_cells"
        with self.assertRaisesRegex(ValueError, "per channel models"):
            check_run_settings(self.folder, prediction_settings(config), resume=True)
        self.assertEqual(saved_run_settings(self.folder)["settings"], original)

    def test_new_model_pass_inherits_generation_behavior_of_older_run(self):
        settings = prediction_settings({"seg_backend": "microsam"})
        source = self.project / "images"
        parent = save_run_settings(self.folder, settings, source, self.project, resume=True)
        model_pass = save_run_settings(self.folder, settings, source, self.project, resume=False, group=1)
        self.assertFalse(parent["microsam_per_channel_min_size"])
        self.assertFalse(model_pass["microsam_per_channel_min_size"])

    def test_archive_keeps_data_and_rejects_changed_or_completed_runs(self):
        self.folder.mkdir()
        mask = self.folder / "old_mask.tif"
        mask.write_bytes(b"keep these bytes")
        progress_path = self.folder / "_run_progress.json"
        complete = {"finished": True, "n_completed": 2}
        incomplete = {"finished": False, "n_completed": 1}
        write_json_atomically(progress_path, complete)
        for expected in (complete, incomplete):
            with self.assertRaisesRegex(ValueError, "changed"):
                archive_unfinished_run(self.project, self.folder.name, expected, trash=False)
        self.assertTrue(mask.is_file())
        write_json_atomically(progress_path, incomplete)
        with self.assertRaisesRegex(ValueError, "inside this project"):
            archive_unfinished_run(self.project, "../Segmentation", incomplete)
        with segmentation_run_lock(self.folder), self.assertRaisesRegex(ValueError, "in use"):
            archive_unfinished_run(self.project, self.folder.name, incomplete, trash=False)
        archive = Path(archive_unfinished_run(self.project, self.folder.name, incomplete, trash=False))
        self.assertEqual(archive.parent.name, "Archived Segmentation Runs")
        self.assertFalse(self.folder.exists())
        self.assertEqual((archive / mask.name).read_bytes(), b"keep these bytes")
