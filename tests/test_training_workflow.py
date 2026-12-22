"""Checks for multi-project training plans, previews, and saved reports."""

import csv
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from cellmatchr.launcher import _browse_microsam_checkpoint, _review_count_text, _validate_microsam_checkpoint
from cellmatchr.retraining import (collect_source_examples, plan_examples,
                                  project_runs, _prepare_tiles,
                                  microsam_architecture, select_training_labels, training_roi_mask,
                                  train_model)
from cellmatchr.roi_editor import _preserve_prediction_baseline
from cellmatchr.training_gallery import (composite_preview, page_previews, project_preview_settings,
                                        read_library, scan_library, unavailable_gallery_samples)
from cellmatchr.slide_roi_preview import slide_roi_for_sample
from cellmatchr.training_report import (build_report, compare_scores, object_scores, save_history)
from cellmatchr.validation_state import save_edited_mask


class TrainingWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def project(self, name):
        project = self.root / name
        run = project / "Segmentation_MicroSAM"
        run.mkdir(parents=True)
        (project / "cellmatchr_project.json").write_text(json.dumps({
            "project_name": name, "project_output_folder": "/old/path"}))
        return project, run

    def sample(self, run, name, channel=1, complete=True):
        folder = run / name
        folder.mkdir()
        raw = np.full((768, 768), 100, np.uint16)
        raw[80:180, 80:180] = 500
        raw[370:420, 370:420] = 300
        mask = np.zeros((768, 768), np.uint32)
        mask[90:145, 90:145] = 1
        mask[385:410, 385:410] = 2
        mask[650:710, 650:710] = 3
        tifffile.imwrite(folder / f"{name}_split_ch{channel}.tif", raw)
        tifffile.imwrite(folder / f"{name}_split_ch2.tif", raw // 2)
        tifffile.imwrite(folder / f"{name}_predict_original_ch{channel}_sam.tif", mask)
        review = folder / "ROI Validation Results"
        review.mkdir()
        (review / f"roi_verification_results_ch{channel}.tsv").write_text(
            "ROI_ID\tDecision\n1\tYES\n2\tARTIFACT\n3\tNO\n")
        if complete:
            (review / f"_validation_complete_ch{channel}").touch()
        (folder / f"_manual_deletions_ch{channel}.tsv").write_text(
            "label_id\tchannel\n9\t1\n")
        return folder

    def corrected_without_cell_review(self, run, name, channel=1):
        folder = self.sample(run, name, channel=channel, complete=False)
        shutil.rmtree(folder / "ROI Validation Results")
        mask_path = next(folder.glob(f"*_predict_original_ch{channel}*.tif"))
        baseline_path = Path(_preserve_prediction_baseline(str(mask_path), channel))
        before = tifffile.imread(mask_path)
        corrected = before.copy()
        corrected[corrected == 2] = 0
        corrected[480:510, 480:510] = 4
        save_edited_mask(str(mask_path), channel, before, corrected)
        return folder, mask_path, baseline_path

    def test_drawn_roi_blanks_only_exterior_in_staged_training_pairs(self):
        project, run = self.project("current")
        sample = "Slide_slice01_roi01_FULLRES_test"
        folder, mask, _ = self.corrected_without_cell_review(run, sample)
        edited = tifffile.imread(mask)
        save_edited_mask(str(mask), 1, edited, np.where(edited == 3, 0, edited))
        mask_original = mask.read_bytes()
        raw = folder / f"{sample}_split_ch1.tif"
        raw_original = raw.read_bytes()
        masks = project / "VSI_Converted_TIFF" / "DONOTDELETE-MASK_FOR_VSI"
        masks.mkdir(parents=True)
        roi_path = masks / "Slide_slice01_roi01_test_mask_overview.tif"
        y, x = np.ogrid[:32, :32]
        tifffile.imwrite(roi_path, ((x + y) < 44).astype(np.uint8))
        sources = [{"project": str(project), "seg_run": run.name, "channel": 1}]

        scoped, skipped = collect_source_examples(sources)
        self.assertEqual(skipped, [])
        self.assertEqual(scoped[0]["erased_prediction_ids"], [2])
        self.assertEqual(scoped[0]["original_count"], 2)
        unrestricted, _ = collect_source_examples(sources, limit_training_to_roi=False)
        self.assertEqual(unrestricted[0]["erased_prediction_ids"], [2, 3])
        self.assertFalse(unrestricted[0]["training_roi_warning"])
        self.assertIsNone(unrestricted[0]["training_roi_path"])
        roi, _ = training_roi_mask(scoped[0]["training_roi_path"], edited.shape)
        crop = (16, 720, 8, 752)
        y0, y1, x0, x1 = crop
        region = roi[y0:y1, x0:x1]
        stage = self.root / "stage"
        stage.mkdir()
        shape = (y1 - y0, x1 - x0)
        [scoped_pair] = _prepare_tiles(
            dict(scoped[0], crop=crop), stage, 0, "brightfield_invert", shape, (0, 0), "microsam")
        [unrestricted_pair] = _prepare_tiles(
            dict(unrestricted[0], crop=crop), stage, 1, "brightfield_invert", shape, (0, 0), "microsam")
        image, labels = map(tifffile.imread, scoped_pair)
        full_image, full_labels = map(tifffile.imread, unrestricted_pair)
        self.assertTrue((image[~region] == 0).all())
        self.assertTrue((labels[~region] == 0).all())
        self.assertTrue((full_image[~region] > 0).any())
        np.testing.assert_array_equal(image[region], full_image[region])
        np.testing.assert_array_equal(labels[region], full_labels[region])
        self.assertEqual(raw.read_bytes(), raw_original)
        self.assertEqual(mask.read_bytes(), mask_original)

        roi_path.unlink()
        no_examples, reasons = collect_source_examples(sources)
        self.assertEqual(no_examples, [])
        self.assertIn("drawn slide ROI missing or ambiguous", reasons[0])

    def test_missing_slide_roi_warns_only_when_using_whole_crop(self):
        project, run = self.project("copied")
        name = "Slide_slice01_roi01_FULLRES_test"
        folder, mask, _ = self.corrected_without_cell_review(run, name)
        source = [{"project": str(project), "seg_run": run.name, "channel": 1}]
        examples, unavailable, skipped, _ = scan_library(source, True)
        self.assertFalse(examples)
        self.assertEqual(len(skipped), 1)
        self.assertIn("drawn slide ROI missing or ambiguous", unavailable[0]["unavailable"])
        examples, unavailable, skipped, unfinished = scan_library(source, False)
        self.assertEqual((unavailable, skipped, unfinished), ([], [], []))
        self.assertIn("whole crop", examples[0]["training_roi_warning"])
        self.assertIsNone(examples[0]["training_roi_path"])
        self.assertEqual(examples[0]["final_count"], 3)

        def fake_trainer(train, val, output, *_args):
            self.assertEqual(set(np.unique(tifffile.imread(train[0][1]))), {0, 1, 3, 4})
            model = output / "weights.pth"
            model.touch()
            return str(model)

        with patch.dict(os.environ, {"CELLMATCHR_MODEL_LIBRARY": str(self.root / "models")}), \
             patch.dict("cellmatchr.retraining.TRAINERS", {"cellpose": fake_trainer}), \
             patch("cellmatchr.training_report._predict_mask", return_value=tifffile.imread(mask)):
            result = train_model(str(project), run.name, 1, "cellpose", 1,
                                 validation_mode="training_image", limit_training_to_roi=False,
                                 generate_report=True)
        self.assertEqual(result["skipped"], [])
        self.assertEqual(len(result["training_roi_warnings"]), 1)
        self.assertIn(name, result["training_roi_warnings"][0])
        report = json.loads(Path(result["report_path"]).read_text())
        self.assertEqual(report["training_roi_warnings"], result["training_roi_warnings"])
        (folder / f"{name}_split_ch1.tif").unlink()
        examples, skipped = collect_source_examples(source, limit_training_to_roi=False)
        self.assertFalse(examples)
        self.assertTrue(skipped)

    def test_saved_erase_and_draw_can_train_without_cell_review(self):
        project, run = self.project("current")
        folder, mask_path, baseline_path = self.corrected_without_cell_review(run, "edited")
        source = [{"project": str(project), "seg_run": run.name, "channel": 1}]
        examples, skipped, unfinished = collect_source_examples(
            source, with_review_status=True)
        self.assertEqual((skipped, unfinished), ([], []))
        example = examples[0]
        self.assertEqual(example["review_level"], "mask_correction")
        self.assertFalse(example["training_roi_warning"])
        self.assertEqual(example["accepted_ids"], [1, 3, 4])
        self.assertEqual(example["label_ids"], {})
        self.assertEqual(example["manual_added_ids"], [4])
        self.assertEqual(example["erased_prediction_ids"], [2])
        self.assertEqual((example["original_count"], example["incorrect_count"]), (3, 1))
        with tempfile.TemporaryDirectory() as stage:
            (_raw, labels_path), = _prepare_tiles(example, Path(stage), 0,
                                                  "raw_percentile", (768, 768), (0, 0), "cellpose")
            self.assertEqual(set(np.unique(tifffile.imread(labels_path))), {0, 1, 3, 4})
        with patch("cellmatchr.retraining.secrets.randbits", return_value=123456):
            train, heldout, plan = plan_examples(examples, "patch", patch_target_incorrect=1)
        self.assertTrue(train)
        self.assertEqual(plan["incorrect_objects_in_patch"], 1)
        self.assertEqual(heldout[0]["sample"], "edited")
        mask_bytes, baseline_bytes = mask_path.read_bytes(), baseline_path.read_bytes()

        def fake_trainer(train_pairs, _validation_pairs, output, *_args):
            self.assertEqual(set(np.unique(tifffile.imread(train_pairs[0][1]))),
                             {0, 1, 3, 4})
            model = output / "weights.pth"
            model.touch()
            return str(model)

        with patch.dict(os.environ, {"CELLMATCHR_MODEL_LIBRARY":
                                  str(self.root / "models")}), \
             patch.dict("cellmatchr.retraining.TRAINERS", {"cellpose": fake_trainer}):
            result = train_model(str(project), run.name, 1, "cellpose", 1,
                                 validation_mode="training_image", sources=source)
        self.assertEqual(result["training_images"][0]["review_level"], "mask_correction")
        corrected = tifffile.imread(mask_path)
        with patch("cellmatchr.training_report._predict_mask",
                   side_effect=[np.zeros_like(corrected), corrected]):
            report_path = build_report(project, Path(result["model_path"]).parent,
                                       result, examples, "", "raw_percentile")
        report = json.loads(report_path.read_text())
        self.assertEqual(report["validation"][0]["review_level"], "mask_correction")
        self.assertEqual(report["validation"][0]["validated_cell_count"], 0)
        self.assertEqual(report["validation"][0]["artifact_count"], 0)
        self.assertEqual(report["comparison"]["before"]["reference_count"], 3)
        self.assertEqual(mask_path.read_bytes(), mask_bytes)
        self.assertEqual(baseline_path.read_bytes(), baseline_bytes)

    def test_cell_label_training_excludes_unverified_corrected_masks(self):
        project, run = self.project("current")
        self.sample(run, "done")
        self.corrected_without_cell_review(run, "edited")
        source = [{"project": str(project), "seg_run": run.name, "channel": 1}]
        with self.assertRaisesRegex(ValueError, "Confirm training on ready images"):
            train_model(str(project), run.name, 1, "cellpose", 1,
                        validation_mode="training_image", sources=source,
                        selected_labels=["YES"])

        def fake_trainer(_train, _validation, output, *_args):
            model = output / "weights.pth"
            model.touch()
            return str(model)

        with patch.dict(os.environ, {"CELLMATCHR_MODEL_LIBRARY":
                                  str(self.root / "models")}), \
             patch.dict("cellmatchr.retraining.TRAINERS", {"cellpose": fake_trainer}):
            result = train_model(str(project), run.name, 1, "cellpose", 1,
                                 validation_mode="training_image", sources=source,
                                 selected_labels=["YES"], allow_completed_only=True)
        self.assertEqual(result["training_samples"], ["done"])
        self.assertEqual(result["selected_cell_labels"], ["YES"])

    def test_cell_label_selection_preserves_artifact_meaning(self):
        project, run = self.project("current")
        self.sample(run, "a")
        examples, _ = collect_source_examples([
            {"project": str(project), "seg_run": run.name, "channel": 1}])
        self.assertEqual(examples[0]["label_ids"], {"NO": [3], "YES": [1]})
        examples[0]["manual_added_ids"] = [3]
        all_cells, omitted = select_training_labels(examples, [])
        self.assertEqual((all_cells[0]["accepted_ids"], omitted), ([1, 3], []))
        no_cells, omitted = select_training_labels(examples, ["no"])
        self.assertEqual((no_cells[0]["accepted_ids"], omitted), ([3], []))
        self.assertEqual(no_cells[0]["manual_added_ids"], [3])
        self.assertEqual(no_cells[0]["rejected_ids"], [2])
        yes_cells, _ = select_training_labels(examples, ["YES"])
        self.assertEqual(yes_cells[0]["manual_added_ids"], [])
        with tempfile.TemporaryDirectory() as stage:
            (_image, labels_path), = _prepare_tiles(no_cells[0], Path(stage), 0,
                                                    "raw_percentile", (768, 768), (0, 0), "cellpose")
            staged = tifffile.imread(labels_path)
            self.assertEqual(set(np.unique(staged)), {0, 3})
        both, omitted = select_training_labels(examples, ["YES", "NO"])
        self.assertEqual((both[0]["accepted_ids"], omitted), ([1, 3], []))

    def test_unfinished_review_requires_explicit_completed_only_choice(self):
        project, run = self.project("current")
        self.sample(run, "done")
        self.sample(run, "unfinished", complete=False)
        sources = [{"project": str(project), "seg_run": run.name, "channel": 1}]
        examples, skipped, unfinished = collect_source_examples(
            sources, with_review_status=True)
        self.assertEqual([item["sample"] for item in examples], ["done"])
        self.assertEqual(len(skipped), 1)
        self.assertEqual(len(unfinished), 1)
        with self.assertRaisesRegex(ValueError, "Confirm training on ready images"):
            train_model(str(project), run.name, 1, "cellpose", 1,
                        validation_mode="training_image", sources=sources)

        def fake_trainer(train_pairs, _validation_pairs, output, *_args):
            staged = tifffile.imread(train_pairs[0][1])
            self.assertEqual(set(np.unique(staged)), {0, 3})
            model = output / "weights.pth"
            model.touch()
            return str(model)

        with patch.dict(os.environ, {"CELLMATCHR_MODEL_LIBRARY":
                                  str(self.root / "models")}), \
             patch.dict("cellmatchr.retraining.TRAINERS", {"cellpose": fake_trainer}):
            result = train_model(str(project), run.name, 1, "cellpose", 1,
                                 validation_mode="training_image", sources=sources,
                                 allow_completed_only=True, selected_labels=["NO"])
        self.assertEqual(result["selected_cell_labels"], ["NO"])
        self.assertEqual(result["training_samples"], ["done"])
        self.assertEqual(len(result["unfinished_review"]), 1)

    def test_imported_project_uses_project_file_folder_and_keeps_sources_unchanged(self):
        first, run_a = self.project("current")
        second, run_b = self.project("imported")
        self.sample(run_a, "a")
        imported = self.sample(run_b, "b")
        mask = next(imported.glob("*_predict_original_ch1*.tif"))
        before = mask.read_bytes()
        self.assertEqual(project_runs(str(second / "cellmatchr_project.json")),
                         [{"name": "Segmentation_MicroSAM", "channels": [1]}])
        examples, skipped = collect_source_examples([
            {"project": str(first), "seg_run": run_a.name, "channel": 1},
            {"project": str(second), "seg_run": run_b.name, "channel": 1},
        ])
        self.assertEqual(skipped, [])
        self.assertEqual(len(examples), 2)
        self.assertNotEqual(examples[0]["key"], examples[1]["key"])
        self.assertEqual(examples[1]["project"], str(second.resolve()))
        self.assertEqual((examples[1]["original_count"],
                          examples[1]["incorrect_count"],
                          examples[1]["final_count"]), (4, 2, 2))
        self.assertEqual(mask.read_bytes(), before)

    def test_three_validation_choices_are_explicit(self):
        project, run = self.project("current")
        self.sample(run, "a")
        distinct = self.sample(run, "b") / "b_split_ch1.tif"
        tifffile.imwrite(distinct, tifffile.imread(distinct) + 1)
        examples, _ = collect_source_examples([
            {"project": str(project), "seg_run": run.name, "channel": 1}])
        with self.assertRaisesRegex(ValueError, "Choose a validation approach"):
            plan_examples(examples, "")
        train, val, plan = plan_examples(examples, "whole_image", examples[1]["key"])
        self.assertEqual([entry["key"] for entry in train], [examples[0]["key"]])
        self.assertEqual(val[0]["key"], examples[1]["key"])
        self.assertEqual(plan["mode"], "whole_image")
        train, val, plan = plan_examples(examples[:1], "training_image")
        self.assertEqual(train[0]["key"], val[0]["key"])
        self.assertFalse(plan["independent"])

    def test_duplicate_images_across_runs_do_not_leak_into_training(self):
        project, run = self.project("current")
        first = self.sample(run, "a")
        distinct = self.sample(run, "b") / "b_split_ch1.tif"
        tifffile.imwrite(distinct, tifffile.imread(distinct) + 1)
        other_run = project / "Segmentation_2"
        other_run.mkdir()
        duplicate = self.sample(other_run, "renamed") / "renamed_split_ch1.tif"
        tifffile.imwrite(duplicate, tifffile.imread(first / "a_split_ch1.tif"),
                         compression="deflate", metadata={"description": "copied field"})
        examples, _ = collect_source_examples([
            {"project": str(project), "seg_run": entry.name, "channel": 1}
            for entry in (run, other_run)
        ])
        target = next(item for item in examples if item["sample"] == "a")
        for mode in ("whole_image", "patch", "automatic"):
            with self.subTest(mode=mode):
                train, val, _ = plan_examples(examples, mode, target["key"])
                self.assertNotIn("renamed", [item["sample"] for item in val])
                if mode == "automatic":
                    self.assertEqual({item["sample"] for item in train}, {"a", "renamed"})
                else:
                    self.assertNotIn("renamed", [item["sample"] for item in train])
                    self.assertEqual(val[0]["sample"], "a")
                    self.assertTrue(any(item["sample"] == "b" for item in train))
        duplicates = [item for item in examples if item["sample"] != "b"]
        with self.assertRaisesRegex(ValueError, "two distinct image fields"):
            plan_examples(duplicates, "whole_image", target["key"])

    def test_patch_holdout_never_reuses_its_pixels_for_training(self):
        project, run = self.project("current")
        self.sample(run, "a")
        examples, _ = collect_source_examples([
            {"project": str(project), "seg_run": run.name, "channel": 1}])
        with patch("cellmatchr.retraining.secrets.randbits", return_value=123456):
            train, val, plan = plan_examples(
                examples, "patch", patch_target_incorrect=1)
        self.assertEqual(plan["random_seed"], 123456)
        replay = plan_examples(examples, "patch", patch_target_incorrect=1, patch_seed=123456)
        self.assertEqual(replay, (train, val, plan))
        self.assertTrue(train)
        y0, y1, x0, x1 = plan["crop"]
        for entry in train:
            a, b, c, d = entry["crop"]
            self.assertFalse(a < y1 and b > y0 and c < x1 and d > x0)
        self.assertEqual(val[0]["crop"], tuple(plan["crop"]))
        with tempfile.TemporaryDirectory() as stage:
            (image, labels), = _prepare_tiles(val[0], Path(stage), 0,
                                              "raw_percentile", (768, 768), (0, 0), "cellpose")
            self.assertEqual(tifffile.imread(image).shape, (y1-y0, x1-x0))
            self.assertEqual(tifffile.imread(labels).shape, (y1-y0, x1-x0))

    def test_unreviewed_gallery_does_not_load_full_masks(self):
        project, run = self.project("unreviewed")
        self.sample(run, "wait", complete=False)
        sources = [{"project": str(project), "seg_run": run.name, "channel": 1}]
        with patch("cellmatchr.retraining.read_tiff", side_effect=AssertionError("full TIFF read")):
            ready, unavailable, _, pending = scan_library(sources, True)
        self.assertFalse(ready)
        self.assertEqual(len(pending), 1)
        self.assertFalse(unavailable[0]["verified"])
        (_, preview, error), = page_previews(unavailable, {}, lambda: False)
        self.assertFalse(error)
        self.assertEqual(preview.mode, "L")
        self.assertGreater(np.ptp(np.asarray(preview)), 0)
        with patch("subprocess.Popen") as launch:
            stream = read_library(sources, True, lambda: True)
            next(stream)
            self.assertEqual(list(stream), [])
            launch.assert_not_called()

    def test_gallery_streams_reviewed_outlines_and_keeps_bulk_corrections(self):
        project, run = self.project("example")
        self.sample(run, "reviewed")
        self.corrected_without_cell_review(run, "corrected")
        sources = [{"project": str(project), "seg_run": run.name, "channel": 1}]
        stream = read_library(sources, True, lambda: False)
        stage, listing = next(stream)
        self.assertEqual(stage, "listing")
        self.assertEqual(len(listing), 2)
        stage, (ready, unavailable, _, _) = next(stream)
        self.assertEqual(stage, "checked")
        self.assertEqual(len(ready), 2)
        self.assertFalse(unavailable)
        self.assertEqual(list(stream), [])
        corrected, reviewed = ready
        self.assertFalse(corrected["verified"])
        self.assertTrue(corrected["can_reserve_patch"])
        self.assertTrue(reviewed["verified"])
        self.assertEqual(reviewed["label_counts"], {"YES": 1, "NO": 1})
        self.assertNotIn("accepted_ids", reviewed)
        self.assertEqual(list(page_previews(ready, {}, lambda: True)), [])
        previews = list(page_previews(ready, {}, lambda: False))
        self.assertEqual(previews[0][1].mode, "L")
        _, image, error = previews[1]
        self.assertFalse(error)
        # The original signal itself can be green. Compare with an unmarked composite.
        plain = composite_preview(reviewed["folder"])
        overlay = np.any(np.asarray(image) != np.asarray(plain), axis=-1)
        self.assertTrue(overlay[24:46, 24:46].any())
        self.assertFalse(overlay[110:127, 110:127].any())  # ARTIFACT
        self.assertTrue(overlay[189:218, 189:218].any())  # NO is a real object

    def test_gallery_shows_unreviewed_sample_and_its_slide_roi(self):
        project, run = self.project("current")
        self.sample(run, "sample_a")
        wait = self.sample(run, "sample_b", complete=False)
        artifacts = self.sample(run, "sample_c")
        decisions = artifacts / "ROI Validation Results" / "roi_verification_results_ch1.tsv"
        decisions.write_text("ROI_ID\tDecision\n1\tARTIFACT\n2\tARTIFACT\n3\tARTIFACT\n")
        folder = project / "VSI_Converted_TIFF" / "DONOTDELETE-MASK_FOR_VSI"
        folder.mkdir(parents=True)
        mask = folder / "sample_b_mask_overview.tif"
        yy, xx = np.ogrid[:32, :32]
        tifffile.imwrite(mask, (((yy-15)**2 + (xx-16)**2) < 100).astype(np.uint8))
        sources = [{"project": str(project), "seg_run": run.name, "channel": 1}]
        examples, skipped, _ = collect_source_examples(sources, with_review_status=True)
        unavailable = {item["sample"]: item for item in
                       unavailable_gallery_samples(sources, examples, skipped)}
        self.assertEqual([item["sample"] for item in examples], ["sample_a"])
        self.assertEqual(examples[0]["review_level"], "cell_labels")
        self.assertFalse(unavailable[wait.name]["verified"])
        self.assertIn("finish channel 1", unavailable[wait.name]["unavailable"])
        self.assertTrue(unavailable[artifacts.name]["verified"])
        self.assertIn("no cells to train on", unavailable[artifacts.name]["unavailable"])
        region = slide_roi_for_sample(wait.name, run=run)
        self.assertEqual(Path(region), mask)
        preview = np.asarray(composite_preview(str(wait), roi_path=region))
        self.assertTrue(np.any(np.all(preview == (56, 228, 237), axis=-1)))

    def test_gallery_and_report_are_saved_without_changing_reviewed_data(self):
        project, run = self.project("current")
        folder = self.sample(run, "a")
        examples, _ = collect_source_examples([
            {"project": str(project), "seg_run": run.name, "channel": 1}])
        preview = composite_preview(str(folder), (360, 240),
                                    {1: "red", 2: "purple"})
        self.assertLessEqual(preview.width, 360)
        self.assertLessEqual(preview.height, 240)
        self.assertEqual(preview.mode, "RGB")
        output = self.root / "library_model"
        output.mkdir()
        model = output / "weights.pth"
        model.touch()
        save_history(output, {"train_loss": [2.0, 1.0],
                              "val_loss": [2.2, 1.4]})
        result = {"backend": "microsam", "model_path": str(model),
                  "name": "Trial", "microsam_architecture": "vit_l", "validation_plan": {"mode": "whole_image"},
                  "training_sources": [], "training_samples": [],
                  "excluded_keys": [], "epochs": 20, "advanced": {},
                  "requested_epochs": 20, "completed_epochs": 2, "selected_epoch": 1}
        raw_mask = next(folder.glob("*_predict_original_ch1*.tif"))
        before = raw_mask.read_bytes()
        labels = tifffile.imread(raw_mask)
        with patch("cellmatchr.training_report._predict_mask",
                   side_effect=[np.zeros_like(labels), labels]) as predict:
            report_path = build_report(project, output, result, examples,
                                       "vit_l_lm", "raw_percentile")
        report = json.loads(report_path.read_text())
        self.assertEqual([report[k] for k in ("epochs", "requested_epochs", "completed_epochs",
                                              "selected_epoch")], [20, 20, 2, 1])
        self.assertEqual(report["validation"][0]["before"]["missed_cell"], 2)
        self.assertEqual(report["validation"][0]["validated_cell_count"], 2)
        self.assertEqual(report["validation"][0]["artifact_count"], 1)
        self.assertEqual(report["validation"][0]["after"]["missed_cell"], 0)
        self.assertEqual(report["starting_model"], "vit_l_lm")
        self.assertNotIn("architecture", predict.call_args_list[0].kwargs)
        self.assertEqual(predict.call_args_list[1].kwargs["architecture"], "vit_l")
        scores = report["comparison"]
        self.assertEqual(scores["before"]["reference_count"], 2)
        self.assertEqual(scores["after"]["predicted_count"], 3)
        self.assertIsNone(scores["before"]["precision"])
        self.assertEqual(scores["change"]["f1"], .8)
        self.assertEqual(scores["change"]["false_positive"], 1)
        self.assertEqual(scores["change"]["missed_cell"], -2)
        with (report_path.parent / "validation_metrics.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({row["Scope"] for row in rows}, {"Overall", "Image"})
        self.assertEqual({(row["Epochs requested"], row["Epochs completed"], row["Selected epoch"])
                          for row in rows}, {("20", "2", "1")})
        self.assertEqual({(row["Validated cells"], row["Artifacts"]) for row in rows}, {("2", "1")})
        f1 = next(row for row in rows if row["Metric"] == "F1 score (%)" and row["Scope"] == "Image")
        self.assertEqual(float(f1["Change"]), 80)
        self.assertEqual(f1["Change unit"], "percentage points")
        self.assertEqual(f1["Channel"], "1")
        precision = next(row for row in rows if row["Metric"] == "Precision (%)")
        self.assertEqual((precision["Before"], precision["Change"]), ("", ""))
        self.assertTrue((report_path.parent / "learning_curve.png").is_file())
        self.assertTrue((report_path.parent / "learning_history.csv").is_file())
        self.assertNotIn("summary_error", report)
        html = report_path.with_suffix(".html").read_text(encoding="utf-8")
        self.assertIn("Trial", html)
        self.assertIn("<strong>2 of 20</strong>", html)
        self.assertIn("Selected epoch 1", html)
        self.assertIn("CellMatchR measures F1 after training", html)
        self.assertIn("learning_curve.png", html)
        self.assertTrue((report_path.parent / "image_1_reviewed.png").is_file())
        self.assertTrue((report_path.parent / "image_1_after.png").is_file())
        self.assertEqual(raw_mask.read_bytes(), before)

    def test_optional_plots_and_summary_cannot_discard_validation(self):
        project, run = self.project("report")
        self.sample(run, "slide")
        [entry], _ = collect_source_examples([
            {"project": str(project), "seg_run": run.name, "channel": 1}])
        mask = tifffile.imread(entry["mask"])
        entry.update(manual_added_ids=[1, 2, 3], crop=(20, 350, 20, 350))
        cropped = mask[20:350, 20:350]
        result = dict(backend="microsam", model_path="trial", name="Trial",
                      validation_plan={"mode": "patch"}, training_sources=[],
                      training_samples=[], excluded_keys=[], epochs=1, advanced={})
        with patch("cellmatchr.training_report._predict_mask",
                   side_effect=[np.zeros_like(cropped), cropped]), \
             patch("cellmatchr.training_report.read_history", side_effect=ValueError("corrupt")), \
             patch("cellmatchr.training_report.learning_curve", side_effect=OSError("plot")), \
             patch("cellmatchr.training_summary.write_summary", side_effect=OSError("html")):
            path = build_report(project, self.root, result, [entry], "", "raw_percentile")
        report = json.loads(path.read_text())
        self.assertEqual([report[k] for k in ("history_error", "curve_error", "summary_error")],
                         ["corrupt", "plot", "html"])
        self.assertEqual(report["comparison"]["manual_additions"],
                         {"reference_count": 1, "before": 0, "after": 1})
        self.assertEqual(report["comparison"]["change"]["f1"], 1)
        with (path.parent / "validation_metrics.csv").open(encoding="utf-8-sig") as stream:
            row = next(csv.DictReader(stream))
        self.assertEqual(row["Additions matched after"], "1")
        self.assertEqual((row["Epochs requested"], row["Epochs completed"], row["Selected epoch"]),
                         ("1", "", ""))

    def test_scoring_respects_roi_and_crop_when_csv_export_fails(self):
        from cellmatchr.retraining import DRAWN_MASK_NAME

        project, run = self.project("current")
        self.sample(run, "slide")
        [entry], _ = collect_source_examples([
            {"project": str(project), "seg_run": run.name, "channel": 1}])
        mask = tifffile.imread(entry["mask"])
        # Keep the first reference cell. The unselected object and the other
        # reference cell are both outside the drawn region, inside the crop.
        roi = self.root / DRAWN_MASK_NAME
        tifffile.imwrite(roi, (mask == 1).astype(np.uint8))
        entry.update(training_roi_path=str(roi), crop=(30, 740, 30, 740))
        cropped = mask[30:740, 30:740]
        result = dict(backend="cellpose", model_path="trial", name="Trial",
                      validation_plan={"mode": "patch"}, training_sources=[],
                      training_samples=[], excluded_keys=[], epochs=1, advanced={})
        with patch("cellmatchr.training_report._predict_mask",
                   side_effect=[cropped, np.zeros_like(cropped)]), \
             patch("cellmatchr.training_report._write_comparison_csv",
                   side_effect=OSError("unavailable")):
            path = build_report(project, self.root, result, [entry], "", "raw_percentile")
        report = json.loads(path.read_text())
        self.assertEqual(report["csv_error"], "unavailable")
        self.assertEqual(report["starting_model"], "cpsam")
        self.assertTrue(report["validation"][0]["roi_applied"])
        self.assertEqual(report["validation"][0]["validated_cell_count"], 1)
        self.assertEqual(report["validation"][0]["artifact_count"], 0)
        self.assertEqual(report["comparison"]["before"]["reference_count"], 1)
        self.assertEqual(report["comparison"]["before"]["false_positive"], 0)
        self.assertEqual(report["comparison"]["change"]["f1"], -1)

    def test_review_counts_are_scoped_to_each_example_before_label_selection(self):
        project, run = self.project("review-counts")
        self.sample(run, "a")
        examples, _ = collect_source_examples([
            {"project": str(project), "seg_run": run.name, "channel": 1}])
        [example], _ = select_training_labels(examples, ["YES"])
        patch_example = dict(example, crop=(0, 300, 0, 300))
        result = dict(backend="cellpose", model_path="trial", name="Trial",
                      validation_plan={"mode": "patch"}, selected_cell_labels=["YES"],
                      training_sources=[], training_samples=[], excluded_keys=[], epochs=1, advanced={})
        with patch("cellmatchr.training_report._predict_mask",
                   side_effect=lambda raw, *args, **kwargs: np.zeros_like(raw)):
            path = build_report(project, self.root, result, [example, patch_example], "", "raw_percentile")
        report = json.loads(path.read_text())
        full, crop = report["validation"]
        self.assertEqual((full["validated_cell_count"], full["artifact_count"]), (2, 1))
        self.assertEqual((crop["validated_cell_count"], crop["artifact_count"]), (1, 0))
        self.assertEqual(full["before"]["reference_count"], 1)
        self.assertEqual((report["comparison"]["validated_cell_count"],
                          report["comparison"]["artifact_count"]), (3, 1))
        self.assertIn("Validated cells  2", _review_count_text(full))
        self.assertIn("Artifacts  0", _review_count_text(crop))
        self.assertEqual(_review_count_text({"before": full["before"]}), "")
        with (path.parent / "validation_metrics.csv").open(encoding="utf-8-sig") as stream:
            counts = [(row["Validated cells"], row["Artifacts"], row["Reference cells"])
                      for row in csv.DictReader(stream) if row["Metric"] == "F1 score (%)"]
        self.assertEqual(counts, [("3", "1", "2"), ("2", "1", "1"), ("1", "0", "1")])

    def test_imported_preview_uses_its_own_colors_and_brightfield_mode(self):
        project, run = self.project("imported")
        folder = self.sample(run, "a", channel=0)
        next(folder.glob("*_split_ch2.tif")).unlink()
        project_file = project / "cellmatchr_project.json"
        project_file.write_text(json.dumps({
            "input_type": "vsi", "slide_signal_type": "brightfield",
            "val_channel_colors": "red,green"}))
        colors, brightfield = project_preview_settings(str(project))
        self.assertEqual(colors[0], "red")
        self.assertTrue(brightfield)
        active_colors, active_brightfield = project_preview_settings(
            str(project), str(project), {"val_channel_colors": "blue",
                                         "slide_signal_type": "fluorescence"})
        self.assertEqual(active_colors[0], "blue")
        self.assertFalse(active_brightfield)
        grayscale = np.asarray(composite_preview(str(folder), brightfield=True))
        np.testing.assert_array_equal(grayscale[..., 0], grayscale[..., 1])

    def test_object_counts_use_one_to_one_matching(self):
        true = np.array([[1, 1, 0, 2, 2], [1, 1, 0, 2, 2]])
        predicted = np.array([[8, 8, 0, 9, 9], [8, 8, 0, 9, 9]])
        self.assertEqual(object_scores(predicted, true)["true_positive"], 2)
        predicted[:, 3:] = 0
        self.assertEqual(object_scores(predicted, true)["missed_cell"], 1)

    def test_split_and_merge_at_exact_threshold_only_match_once(self):
        joined = np.array([[9, 9, 9, 9]])
        split = np.array([[1, 1, 2, 2]])
        for predicted, truth, fp, fn in ((joined, split, 0, 1), (split, joined, 1, 0)):
            scores = object_scores(predicted, truth)
            self.assertEqual(scores["true_positive"], 1)
            self.assertEqual(scores["false_positive"], fp)
            self.assertEqual(scores["missed_cell"], fn)
            self.assertEqual(scores["mean_matched_iou"], .5)
            self.assertAlmostEqual(scores["f1"], 2 / 3)

    def test_pooled_scores_weight_by_objects_and_only_average_matched_iou(self):
        small = np.array([[1, 1]])
        large = np.array([[1, 2, 3, 0]])
        rows = [{"before": object_scores(small, small),
                 "after": object_scores(np.array([[1, 0]]), small)},
                {"before": object_scores(np.array([[1, 0, 0, 0]]), large),
                 "after": object_scores(np.array([[1, 2, 3, 4]]), large)}]
        summary = compare_scores(rows)
        self.assertAlmostEqual(summary["before"]["f1"], 2 / 3)
        self.assertAlmostEqual(summary["after"]["f1"], 8 / 9)
        self.assertAlmostEqual(summary["change"]["f1"], 2 / 9)
        self.assertAlmostEqual(summary["change"]["precision"], -.2)
        self.assertEqual(summary["change"]["recall"], .5)
        self.assertEqual(summary["after"]["mean_matched_iou"], .875)
        self.assertEqual(summary["change"]["mean_matched_iou"], -.125)
        # Older reports have counts but no overlap measurement.
        del rows[0]["after"]["mean_matched_iou"]
        old = compare_scores(rows)
        self.assertIsNone(old["change"]["mean_matched_iou"])
        self.assertEqual(old["change"]["f1"], summary["change"]["f1"])

    def test_undefined_scores_are_distinct_from_missed_cells(self):
        blank = np.zeros((2, 2), dtype=int)
        cell = np.ones_like(blank)
        empty = object_scores(blank, blank)
        for key in ("precision", "recall", "f1", "mean_matched_iou"):
            self.assertIsNone(empty[key])
        miss = object_scores(blank, cell)
        self.assertEqual((miss["recall"], miss["f1"]), (0, 0))
        extra = object_scores(cell, blank)
        self.assertEqual(extra["precision"], 0)
        self.assertIsNone(extra["recall"])
        scores = compare_scores([{"before": object_scores(cell, cell), "after": miss}])
        self.assertEqual(scores["change"]["f1"], -1)
        self.assertIsNone(scores["change"]["mean_matched_iou"])

    def test_microsam_saved_model_keeps_its_backbone(self):
        folder = self.root / "trained_model"
        folder.mkdir()
        checkpoint = folder / "model.pth"
        checkpoint.touch()
        (folder / "model.json").write_text(json.dumps({
            "backend": "microsam", "microsam_architecture": "vit_l"}))
        self.assertEqual(microsam_architecture("vit_h_lm"), "vit_h")
        self.assertEqual(microsam_architecture(str(checkpoint)), "vit_l")
        (folder / "model.json").write_text(json.dumps({
            "backend": "microsam", "starting_model_name": "vit_h_lm"}))
        self.assertEqual(microsam_architecture(str(checkpoint)), "vit_h")

    def test_microsam_browse_rejects_metadata_and_only_accepts_pth(self):
        metadata = self.root / "model.json"
        renamed = self.root / "renamed.pth"
        legacy = self.root / "saved.pt"
        weights = self.root / "trained_model.pth"
        for path in (metadata, renamed):
            path.write_bytes(b'\xef\xbb\xbf\n{"backend": "microsam"}')
        for path in (legacy, weights):
            path.write_bytes(b"\x80\x02weights")
        for chosen in (metadata, renamed, legacy, weights, ""):
            with (self.subTest(chosen=chosen),
                  patch("cellmatchr.launcher.filedialog.askopenfilename", return_value=str(chosen)) as dialog,
                  patch("cellmatchr.launcher.messagebox.showwarning") as warning):
                accepted = chosen == weights
                self.assertEqual(_browse_microsam_checkpoint(None), str(weights) if accepted else "")
                self.assertEqual(dialog.call_args.kwargs["filetypes"],
                                 (("Micro-SAM weights", ("*.pth", "*.PTH")),))
                self.assertEqual(warning.call_count, int(bool(chosen) and not accepted))
        _validate_microsam_checkpoint(str(legacy))

    def test_training_aggregates_projects_excludes_image_and_reports_to_current_project(self):
        current, current_run = self.project("current")
        imported, imported_run = self.project("imported")
        (current / "cellmatchr_project.json").write_text(json.dumps({
            "seg_tile_h": 480, "seg_tile_w": 400, "seg_halo_h": 64, "seg_halo_w": 48}))
        (imported / "cellmatchr_project.json").write_text(json.dumps({
            "seg_tile_h": 640, "seg_tile_w": 640, "seg_halo_h": 0, "seg_halo_w": 0}))
        self.sample(current_run, "a")
        self.sample(current_run, "b")
        self.sample(imported_run, "exclude_me")
        raw = self.sample(imported_run, "holdout") / "holdout_split_ch1.tif"
        tifffile.imwrite(raw, tifffile.imread(raw) + 1)
        sources = [
            {"project": str(current), "seg_run": current_run.name, "channel": 1},
            {"project": str(imported), "seg_run": imported_run.name, "channel": 1},
        ]
        examples, skipped = collect_source_examples(sources)
        self.assertEqual(skipped, [])
        keys = {item["sample"]: item["key"] for item in examples}
        holdout_mask = tifffile.imread(next(
            (imported_run / "holdout").glob("*_predict_original_ch1*.tif")))

        def fake_trainer(train, val, output, _epochs, _base, advanced):
            self.assertEqual(advanced["tile_shape"], (480, 400))
            self.assertEqual((len(train), len(val)), (12, 6))
            curated = np.where(holdout_mask == 2, 0, holdout_mask)
            starts = [(y, x) for y in (0, 288) for x in (0, 304, 368)]
            for (y, x), (image, labels) in zip(starts, val):
                self.assertEqual(tifffile.imread(image).shape, (480, 400))
                np.testing.assert_array_equal(tifffile.imread(labels),
                                              curated[y:y+480, x:x+400])
            path = output / "model.pth"
            path.touch()
            save_history(output, {"train_loss": [1.0], "val_loss": [1.1]})
            return str(path)

        with patch.dict(os.environ, {"CELLMATCHR_MODEL_LIBRARY":
                                  str(self.root / "library")}), \
             patch.dict("cellmatchr.retraining.TRAINERS", {"cellpose": fake_trainer}), \
             patch("cellmatchr.training_report._predict_mask",
                   side_effect=[np.zeros_like(holdout_mask), holdout_mask]) as predict:
            result = train_model(
                str(current), current_run.name, 1, "cellpose", 1, "cpsam",
                "raw_percentile", "Multiple projects", sources=sources,
                excluded_keys={keys["exclude_me"]},
                advanced={"patch_size": 256},
                validation_mode="whole_image", validation_key=keys["holdout"],
                generate_report=True)

        self.assertEqual(result["training_samples"], ["a", "b"])
        self.assertEqual({item["project"] for item in result["training_images"]},
                         {str(current.resolve())})
        self.assertEqual(result["validation_samples"], ["holdout"])
        self.assertEqual(result["training_tiling"], {
            "tile_shape": [480, 400], "halo": [64, 48],
            "training_tiles": 12, "validation_tiles": 6})
        self.assertNotIn("patch_size", result["advanced"])
        self.assertEqual([call.kwargs for call in predict.call_args_list],
                         [{"tile_shape": (480, 400), "halo": (64, 48)}] * 2)
        self.assertEqual(result["excluded_keys"], [keys["exclude_me"]])
        self.assertTrue(Path(result["model_path"]).is_file())
        self.assertTrue(Path(result["report_path"]).resolve().is_relative_to(
            current.resolve()))
        self.assertFalse((imported / "Training_Reports").exists())
        report = json.loads(Path(result["report_path"]).read_text())
        self.assertEqual(report["validation"][0]["sample"], "holdout")


if __name__ == "__main__":
    unittest.main()
