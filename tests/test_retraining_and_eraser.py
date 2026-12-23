"""Focused checks for the reviewed-data and whole-object erase workflows."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import tifffile

from cellmatchr.roi_editor import (RoiEditorApp, _merge_additions,
                                  _model_prediction_mask,
                                  _prediction_baseline_path,
                                  _remove_touched_objects)
from cellmatchr.retraining import (available_channels, collect_examples,
                                  delete_managed_model, export_trained_model, list_trained_models,
                                  select_training_labels, train_model, validate_advanced,
                                  _prepare_tiles,
                                  _train_stardist)
from cellmatchr.validation_state import (finalize_if_ready, get_change_state,
                                         revise_saved_decision, saved_review_rows,
                                         save_edited_mask, save_review_decision)


class WholeObjectEraserTests(unittest.TestCase):
    def test_roi_editor_finish_only_closes_from_last_normal_image(self):
        samples = [{"name": "first"}, {"name": "last"}]
        with patch("cellmatchr.roi_editor._find_samples", return_value=samples):
            editor = RoiEditorApp("unused", channel=0)
        editor.viewer = Mock()
        editor._finish_btn = Mock()
        editor._auto_save_current = Mock(return_value=True)
        editor._load_sample = Mock()

        editor._refresh_labels()
        editor._finish_btn.setEnabled.assert_called_with(False)
        editor._finish()
        editor._auto_save_current.assert_not_called()
        editor.viewer.close.assert_not_called()

        editor._advance()
        editor._finish_btn.setEnabled.assert_called_with(True)
        editor._prev()
        editor._finish_btn.setEnabled.assert_called_with(False)
        editor._advance()
        editor._finish()
        editor.viewer.close.assert_called_once()

    def test_touching_one_pixel_removes_the_whole_prediction(self):
        predicted = np.zeros((8, 8), dtype=np.uint32)
        predicted[1:4, 1:4] = 1
        predicted[5:7, 5:7] = 2
        strokes = np.zeros_like(predicted)
        strokes[2, 2] = 1
        edited, removed = _remove_touched_objects(predicted, predicted, strokes)
        self.assertEqual(removed, {1})
        self.assertFalse(np.any(edited == 1))
        self.assertEqual(int(np.sum(edited == 2)), 4)
        self.assertEqual(int(np.sum(predicted == 1)), 9)

    def test_added_id_does_not_reuse_an_erased_prediction_id(self):
        current = np.zeros((8, 8), dtype=np.uint32)
        current[1:3, 1:3] = 1
        addition = np.zeros_like(current)
        addition[4:6, 4:6] = 1
        edited, count, ids = _merge_additions(current, addition, {2})
        self.assertEqual((count, ids), (1, {3}))
        self.assertEqual(int(edited[4, 4]), 3)

    def test_erase_undo_restores_preview_before_save(self):
        app = object.__new__(RoiEditorApp)
        original = np.zeros((5, 5), dtype=np.int32)
        original[1:4, 1:4] = 3
        app._base_display_mask = original
        stroke = np.zeros((5, 5), dtype=np.uint8)
        stroke[2, 2] = 1
        app._erase_lyr = Mock(native=stroke)
        app._active_mask = original
        app._add_lyr = Mock()
        app._erase_ids = set()
        app._mask_lyr = Mock()
        app._set_status = Mock()
        app._update_erasure_preview()
        self.assertFalse(np.any(app._mask_lyr.data == 3))
        def undo():
            app._erase_lyr.native[2, 2] = 0
            app._update_erasure_preview()
        app._erase_lyr.undo.side_effect = undo
        app._undo_steps = [app._erase_lyr]
        app._redo_steps = []
        app._undo_edit()
        np.testing.assert_array_equal(app._mask_lyr.data, original)


class StarDistRoutingTests(unittest.TestCase):
    def test_stardist_labels_use_existing_tile_filter_and_merge(self):
        from cellmatchr import segmentation as seg

        image = np.full((8, 8), 100, dtype=np.uint16)
        predicted = np.zeros((8, 8), dtype=np.uint16)
        predicted[2:6, 2:6] = 1
        model = Mock()
        model.predict_instances.return_value = (predicted, {})
        with patch.object(seg, "preprocess_tile_for_sam", return_value=(
                np.full((8, 8), 255, dtype=np.uint8),
                np.zeros((8, 8, 3), dtype=np.uint8))), \
             patch.object(seg, "MIN_OBJECT_SIZE", 0), \
             patch.object(seg, "MAX_OBJECT_SIZE", 0), \
             patch.object(seg, "MAX_MAJOR_MINOR_RATIO", 0), \
             patch.object(seg, "RAW_MEAN_MIN", 0), \
             patch.object(seg, "SKIP_EMPTY_TILES", False), \
             patch.object(seg, "TEST_RUN", False):
            result = seg.segment_by_tiling(None, None, image, (8, 8), (0, 0), 2,
                                           stardist_model=model)
        np.testing.assert_array_equal(result, predicted)
        model.predict_instances.assert_called_once()
        self.assertEqual(float(model.predict_instances.call_args.args[0].max()), 1.0)

    def test_stardist_training_passes_supported_overrides_to_its_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw, mask = root / "raw.tif", root / "mask.tif"
            tifffile.imwrite(raw, np.full((109, 128), 255, dtype=np.uint8))
            tifffile.imwrite(mask, np.ones((109, 128), dtype=np.uint32))
            original = SimpleNamespace(train_learning_rate=0.0003,
                                       train_batch_size=4,
                                       train_patch_size=(256, 256),
                                       train_shape_completion=False,
                                       train_dist_loss="mae")
            pretrained = SimpleNamespace(
                config=original, keras_model=SimpleNamespace(get_weights=lambda: [1]),
                thresholds=SimpleNamespace(prob=0.52, nms=0.4),
                _axes_div_by=lambda axes: (16, 16))
            trained = []
            class FakeStarDist:
                def __init__(self, config, name, basedir):
                    self.config = config
                    self.keras_model = SimpleNamespace(set_weights=lambda weights: None)
                    self.train = Mock()
                    trained.append(self)
            package = ModuleType("stardist")
            models = ModuleType("stardist.models")
            models.StarDist2D = FakeStarDist
            with patch.dict(sys.modules, {"stardist": package, "stardist.models": models}), \
                 patch("cellmatchr.stardist_runtime._load_stardist", return_value=pretrained) as load:
                result = _train_stardist([(str(raw), str(mask))],
                                         [(str(raw), str(mask))], root, 2,
                                         "2D_versatile_fluo",
                                         {"learning_rate": 0.0001,
                                          "batch_size": 2, "tile_shape": (109, 128),
                                          "loss": "mse"})
            load.assert_called_once_with(FakeStarDist, "")
            self.assertEqual(result, str(root / "cellmatchr_stardist"))
            self.assertEqual(trained[0].config.train_dist_loss, "mse")
            self.assertEqual(trained[0].config.train_patch_size, (112, 128))
            self.assertEqual(trained[0].config.train_batch_size, 2)
            self.assertEqual(trained[0].config.train_learning_rate, 0.0001)
            self.assertEqual(original.train_dist_loss, "mae")
            trained[0].train.assert_called_once()
            images, labels = trained[0].train.call_args.args
            self.assertEqual(images[0].shape, (112, 128))
            self.assertTrue(np.all(images[0][:109] == 1) and np.all(images[0][109:] == 0))
            self.assertTrue(np.all(labels[0][:109] == 1) and np.all(labels[0][109:] == 0))
            # Release mapped tiles before Windows removes the temporary directory.
            trained[0].train.reset_mock()
            del images, labels


class ReviewedTrainingDataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        library = self.project / "CellMatchR" / "Models"
        env = patch.dict(os.environ, {"CELLMATCHR_MODEL_LIBRARY": str(library)})
        env.start()
        self.addCleanup(env.stop)
        self.run = self.project / "Segmentation"
        self.run.mkdir()

    def sample(self, name, *, complete=True, decisions="1\tYES\n2\tARTIFACT\n"):
        sample = self.run / name
        sample.mkdir()
        raw = np.arange(64, dtype=np.uint16).reshape(8, 8)
        labels = np.zeros((8, 8), dtype=np.uint32)
        labels[1:3, 1:3] = 1
        labels[5:7, 5:7] = 2
        tifffile.imwrite(sample / f"{name}_split_ch1.tif", raw)
        tifffile.imwrite(sample / f"{name}_predict_original_ch1_method.tif", labels)
        validation = sample / "ROI Validation Results"
        validation.mkdir()
        (validation / "roi_verification_results_ch1.tsv").write_text(
            "ROI_ID\tDecision\n" + decisions)
        if complete:
            (validation / "_validation_complete_ch1").touch()
        return sample

    def test_reviewed_yes_cells_only_are_used(self):
        self.sample("sample_a")
        self.sample("unfinished", complete=False)
        examples, skipped = collect_examples(str(self.run), 1)
        self.assertEqual([e["sample"] for e in examples], ["sample_a"])
        self.assertEqual(examples[0]["accepted_ids"], [1])
        self.assertEqual(examples[0]["rejected_count"], 1)
        self.assertTrue(any("unfinished" in reason for reason in skipped))
        self.assertEqual(available_channels(str(self.run)), [1])

    def test_maybe_is_a_saved_cell_label_and_can_be_selected_for_training(self):
        self.sample("reviewed", decisions="1\tYES\n2\tMaybe\n")
        self.sample("unlabeled", decisions="1\tYES\n")
        examples, skipped, unfinished = collect_examples(str(self.run), 1, with_review_status=True)
        example, = examples
        self.assertEqual(example["sample"], "reviewed")
        self.assertEqual(example["review_level"], "cell_labels")
        self.assertEqual(example["label_ids"], {"MAYBE": [2], "YES": [1]})
        self.assertEqual(example["accepted_ids"], [1, 2])
        self.assertEqual(example["rejected_ids"], [])
        self.assertEqual(skipped, ["unlabeled: some current cells have no saved label"])
        self.assertEqual(unfinished, skipped)

        for chosen, expected in ((["MAYBE"], [2]), (["YES"], [1]), (["YES", "MAYBE"], [1, 2])):
            with self.subTest(chosen=chosen):
                filtered, omitted = select_training_labels(examples, chosen)
                self.assertEqual(omitted, [])
                self.assertEqual(filtered[0]["accepted_ids"], expected)
                with tempfile.TemporaryDirectory() as stage:
                    (_, label_path), = _prepare_tiles(filtered[0], Path(stage), 0,
                                                     "raw_percentile", (64, 64), (0, 0), "cellpose")
                    staged = tifffile.imread(label_path)
                    self.assertEqual(bool(staged[1, 1]), 1 in expected)
                    self.assertEqual(bool(staged[5, 5]), 2 in expected)

    def test_revisiting_a_custom_label_preserves_other_labels_after_later_mask_edit(self):
        sample = self.sample("reviewed", decisions="1\tMAYBE\n2\tARTIFACT\n")
        mask_path = sample / "reviewed_predict_original_ch1_method.tif"
        first_mask = tifffile.imread(mask_path)
        updated_mask = first_mask.copy()
        updated_mask[1, 3] = 1
        save_edited_mask(str(mask_path), 1, first_mask, updated_mask)
        save_review_decision(str(sample), 1, str(mask_path), 1, "Dim cell", "original note")
        saved = saved_review_rows(str(sample), 1, str(mask_path), decision="DIM CELL")
        self.assertEqual(saved, {1: {"ROI_ID": 1, "Decision": "Dim cell", "Note": "original note"}})
        revise_saved_decision(str(sample), 1, str(mask_path), saved[1], "YES", "rechecked")
        self.assertEqual(get_change_state(str(sample), 1, str(mask_path))["status"], "current")
        self.assertFalse(saved_review_rows(str(sample), 1, str(mask_path), decision="Dim cell"))
        edited = updated_mask.copy()
        edited[5, 7] = 2
        self.assertEqual(save_edited_mask(str(mask_path), 1, updated_mask, edited)["pending_ids"], [2])
        save_review_decision(str(sample), 1, str(mask_path), 2, "ARTIFACT", "")
        review = sample / "ROI Validation Results" / "roi_verification_results_ch1.tsv"
        self.assertEqual(review.read_text(), "ROI_ID\tDecision\tNote\n1\tYES\trechecked\n2\tARTIFACT\t\n")

    def test_exported_file_and_directory_checkpoints_are_portable(self):
        library = Path(os.environ["CELLMATCHR_MODEL_LIBRARY"])
        destination = self.project / "other-machine"
        destination.mkdir()
        for backend, name in (("microsam", "export.pt"), ("stardist", "checkpoint")):
            with self.subTest(backend=backend):
                folder = library / backend
                folder.mkdir(parents=True)
                path = folder / name
                if backend == "stardist":
                    path.mkdir()
                    (path / "weights_best.h5").write_bytes(b"weights")
                else:
                    path.write_bytes(b"weights")
                data = {"backend": backend, "name": backend, "channel": 1, "model_path": str(path),
                        "model_relative_path": name, "report_path": "private/source-report"}
                (folder / "model.json").write_text(json.dumps(data))
                model, = list_trained_models("", backend)
                exported = export_trained_model(model, str(destination))
                with self.assertRaises(FileExistsError):
                    export_trained_model(model, str(destination))
                with patch.dict(os.environ, {"CELLMATCHR_MODEL_LIBRARY": str(destination)}):
                    copied, = list_trained_models("", backend)
                copy_path = Path(copied["model_path"])
                self.assertEqual(copy_path.parent.resolve(), exported)
                self.assertNotIn("report_path", copied)
                weights = copy_path / "weights_best.h5" if backend == "stardist" else copy_path
                self.assertEqual(weights.read_bytes(), b"weights")

    def test_rejected_cell_is_background_in_staged_pair_only(self):
        sample = self.sample("reviewed", decisions="1\tYES\n2\tARTIFACT\n")
        examples, skipped = collect_examples(str(self.run), 1)
        self.assertEqual(skipped, [])
        original_path = sample / "reviewed_predict_original_ch1_method.tif"
        original = tifffile.imread(original_path).copy()
        with tempfile.TemporaryDirectory() as stage:
            (_, label_path), = _prepare_tiles(examples[0], Path(stage), 0,
                                             "raw_percentile", (64, 64), (0, 0), "cellpose")
            staged = tifffile.imread(label_path)
            self.assertEqual(set(np.unique(staged)), {0, 1})
            self.assertEqual(int(staged[1, 1]), 1)
            self.assertEqual(int(staged[5, 5]), 0)
        np.testing.assert_array_equal(tifffile.imread(original_path), original)

    def test_no_and_custom_cell_labels_are_training_targets(self):
        self.sample("no_is_a_cell", decisions="1\tYES\n2\tNO\n")
        self.sample("custom_cell", decisions="1\tNeuron\n2\tGlia\n")
        examples, skipped = collect_examples(str(self.run), 1)
        self.assertEqual(skipped, [])
        self.assertEqual([item["accepted_ids"] for item in examples], [[1, 2], [1, 2]])
        self.assertEqual([item["rejected_ids"] for item in examples], [[], []])
        self.assertEqual(examples[1]["label_ids"], {"NO": [2], "YES": [1]})
        self.assertEqual(examples[0]["label_ids"], {"GLIA": [2], "NEURON": [1]})

    def test_added_cell_enters_training_after_focused_review(self):
        sample = self.sample("corrected")
        mask_path = sample / "corrected_predict_original_ch1_method.tif"
        original = tifffile.imread(mask_path)
        additions = np.zeros_like(original)
        additions[3:5, 3:5] = 1
        edited, count, added_ids = _merge_additions(original, additions)
        self.assertEqual((count, added_ids), (1, {3}))
        state = save_edited_mask(str(mask_path), 1, original, edited)
        self.assertEqual(state["status"], "pending")
        self.assertEqual(state["pending_ids"], [3])
        save_review_decision(str(sample), 1, str(mask_path), 3, "YES", "added by reviewer")
        examples, skipped = collect_examples(str(self.run), 1)
        self.assertEqual(skipped, [])
        self.assertEqual(examples[0]["accepted_ids"], [1, 3])

    def test_erased_false_prediction_is_background_after_review(self):
        sample = self.sample("erased")
        mask_path = sample / "erased_predict_original_ch1_method.tif"
        original = tifffile.imread(mask_path)
        strokes = np.zeros_like(original)
        strokes[5, 5] = 1
        edited, removed = _remove_touched_objects(original, original, strokes)
        self.assertEqual(removed, {2})
        state = save_edited_mask(str(mask_path), 1, original, edited)
        self.assertEqual(state["pending_ids"], [])
        self.assertEqual(finalize_if_ready(str(sample), 1, str(mask_path))["status"],
                         "current")
        examples, skipped = collect_examples(str(self.run), 1)
        self.assertEqual(skipped, [])
        with tempfile.TemporaryDirectory() as stage:
            (_, label_path), = _prepare_tiles(examples[0], Path(stage), 0,
                                             "raw_percentile", (64, 64), (0, 0), "cellpose")
            staged = tifffile.imread(label_path)
            self.assertEqual(int(staged[5, 5]), 0)
            self.assertEqual(int(staged[1, 1]), 1)

    def test_editor_keeps_original_and_records_added_and_erased_objects(self):
        sample = self.sample("edited")
        mask_path = sample / "edited_predict_original_ch1_method.tif"
        original_bytes = mask_path.read_bytes()
        app = RoiEditorApp(str(self.run), 1)
        app._scale = 1
        app._orig_h = app._orig_w = 8
        app.idx = 0
        app.samples = [{"name": "edited", "mask": str(mask_path)}]
        app.test_mode = False
        app._mask_lyr = Mock()
        addition = np.zeros((8, 8), dtype=np.int32)
        addition[3:5, 3:5] = 1
        erasure = np.zeros((8, 8), dtype=np.uint8)
        erasure[5, 5] = 1
        app._add_lyr = Mock(native=addition)
        app._erase_lyr = Mock(native=erasure)
        app._active_mask = tifffile.imread(mask_path)
        app._base_display_mask = app._active_mask.copy()
        app._loaded_mask_stamp = app._mask_stamp(str(mask_path))
        app._erase_ids = set()
        app._set_status = Mock()

        app._update_erasure_preview()
        self.assertTrue(app._save_current())
        baseline = Path(_prediction_baseline_path(str(mask_path), 1))
        self.assertEqual(baseline.read_bytes(), original_bytes)
        edited = tifffile.imread(mask_path)
        self.assertEqual(set(np.unique(edited)), {0, 1, 3})
        self.assertIn("3\t", (sample / "_manual_additions_ch1.tsv").read_text())
        deletion_log = (sample / "_manual_deletions_ch1.tsv").read_text()
        self.assertIn("2\t1\tedited\tARTIFACT\t", deletion_log)
        self.assertEqual(int(_model_prediction_mask(str(mask_path), 1, edited)[3, 3]), 0)

        save_review_decision(str(sample), 1, str(mask_path), 3, "YES", "added by reviewer")
        examples, skipped = collect_examples(str(self.run), 1)
        self.assertEqual(skipped, [])
        self.assertEqual(examples[0]["original_count"], 2)
        self.assertEqual(examples[0]["manual_added_count"], 1)
        self.assertEqual(examples[0]["incorrect_count"], 1)
        focused = []
        with tempfile.TemporaryDirectory() as folder:
            pairs = _prepare_tiles(examples[0], Path(folder), 0, "raw_percentile", (8, 8),
                                   (0, 0), "cellpose", focus="rejected_cells", focused=focused)
            self.assertEqual(focused, pairs)
            self.assertEqual(len(focused), 1)

        app._add_lyr.native = np.zeros((8, 8), dtype=np.int32)
        app._erase_lyr.native = np.zeros((8, 8), dtype=np.uint8)
        app._erase_lyr.native[3, 3] = 1  # Remove this saved manual correction.
        app._update_erasure_preview()
        self.assertTrue(app._save_current())
        self.assertEqual(baseline.read_bytes(), original_bytes)
        np.testing.assert_array_equal(tifffile.imread(mask_path), np.where(edited == 3, 0, edited))
        self.assertEqual((sample / "_manual_deletions_ch1.tsv").read_text(),
                         deletion_log)

        app._erase_lyr.native = np.zeros((8, 8), dtype=np.uint8)
        app._add_lyr.native[7, 7] = 1
        app._update_erasure_preview()
        self.assertTrue(app._save_current())
        self.assertEqual(baseline.read_bytes(), original_bytes)
        self.assertEqual(int(tifffile.imread(mask_path)[7, 7]), 4)

    def test_advanced_controls_reject_unsupported_loss(self):
        self.assertEqual(validate_advanced("stardist", {"loss": "mse",
                         "learning_rate": "0.0003", "batch_size": "2"}),
                         {"loss": "mse", "learning_rate": 0.0003, "batch_size": 2})
        with self.assertRaisesRegex(ValueError, "Only StarDist"):
            validate_advanced("cellpose", {"loss": "mse"})
        with self.assertRaisesRegex(ValueError, "Batch size must be"):
            validate_advanced("microsam", {"batch_size": 0})

    def test_model_list_resolves_model_after_project_move(self):
        record = self.project / "Trained_Models" / "cellpose_ch1_old"
        record.mkdir(parents=True)
        model = record / "models" / "saved"
        model.parent.mkdir()
        model.touch()
        (record / "model.json").write_text(json.dumps({
            "backend": "cellpose", "channel": 1, "name": "Older result",
            "model_path": "/old/project/Trained_Models/cellpose_ch1_old/models/saved",
            "model_relative_path": "models/saved"}))
        self.assertEqual(list_trained_models(str(self.project))[0]["model_path"], str(model))
        (record / "model.json").write_text(json.dumps({
            "backend": "cellpose", "channel": 1, "name": "Older result",
            "model_path": "/old/project/Trained_Models/cellpose_ch1_old/models/saved"}))
        self.assertEqual(list_trained_models(str(self.project))[0]["model_path"], str(model))
        model.unlink()
        self.assertEqual(list_trained_models(str(self.project)), [])
        self.assertFalse(list_trained_models(str(self.project), include_missing=True)[0]["available"])

    def test_eraser_stroke_is_invisible_and_undo_restores_whole_cell(self):
        self.sample("eraser")
        app = RoiEditorApp(str(self.run), 1)
        app.viewer = Mock()

        def layer(data, **kwargs):
            result = Mock()
            result.data = data
            result.opacity = kwargs["opacity"]
            result.undo.side_effect = lambda: result.data.fill(0)
            return result

        app.viewer.add_labels.side_effect = layer
        app._load_sample(0)
        self.assertEqual(app._erase_lyr.opacity, 0)
        app._erase_lyr.brush_size = 1
        app._erase_lyr.paint((5, 5), 1)
        self.assertFalse(np.any(app._mask_lyr.data == 2))
        app._undo_edit()
        self.assertTrue(np.any(app._mask_lyr.data == 2))

    def test_erasing_rejected_cell_preserves_completed_legacy_review(self):
        sample = self.sample("a")
        mask_path = sample / "a_predict_original_ch1_method.tif"
        original = tifffile.imread(mask_path)
        stroke = np.zeros_like(original)
        stroke[5, 5] = 1
        edited, removed = _remove_touched_objects(original, original, stroke)
        self.assertEqual(removed, {2})
        app = RoiEditorApp(str(self.run), 1)
        app._scale = 1
        app._mask_lyr = Mock()
        app._add_lyr = Mock()
        app._erase_lyr = Mock()
        app._set_status = Mock()
        app._normal_save({"mask": str(mask_path)}, original, edited, 0, 1)
        self.assertEqual(get_change_state(str(sample), 1, str(mask_path))["status"],
                         "current")
        self.assertTrue((sample / "ROI Validation Results" /
                         "_validation_complete_ch1").exists())
        examples, skipped = collect_examples(str(self.run), 1)
        self.assertEqual(skipped, [])
        self.assertEqual(examples[0]["accepted_ids"], [1])

    def test_training_creates_new_model_folder_and_removes_staged_images(self):
        self.sample("a")
        raw = self.sample("b") / "b_split_ch1.tif"
        tifffile.imwrite(raw, tifffile.imread(raw) + 1)
        def trainer(train, val, output, epochs, base, advanced):
            self.assertEqual((len(train), len(val), epochs), (1, 1, 2))
            self.assertEqual(advanced, {"learning_rate": 0.0001, "tile_shape": (2048, 2048)})
            model = output / "trained_model"
            model.touch()
            return str(model)
        with patch.dict("cellmatchr.retraining.TRAINERS", {"cellpose": trainer}):
            result = train_model(str(self.project), "Segmentation", 1,
                                 "cellpose", 2, "cpsam", model_name="My cell model",
                                 advanced={"learning_rate": "0.0001"})
        folder = Path(result["model_path"]).parent
        self.assertIn("my_cell_model", folder.name)
        self.assertTrue((folder / "model.json").is_file())
        self.assertEqual(json.loads((folder / "model.json").read_text())["backend"],
                         "cellpose")
        self.assertFalse(list(folder.glob(".training_data_*")))
        self.assertEqual(list_trained_models(str(self.project), "cellpose")[0]["name"],
                         "My cell model")
        with patch.dict("cellmatchr.retraining.TRAINERS", {"cellpose": trainer}):
            second = train_model(str(self.project), "Segmentation", 1,
                                 "cellpose", 2, result["model_path"], model_name="Second model",
                                 advanced={"learning_rate": "0.0001"})
        self.assertNotEqual(result["model_path"], second["model_path"])
        self.assertEqual((second["training_rounds"], second["recorded_epochs"]), (2, 4))
        self.assertEqual(second["parent_model_path"], result["model_path"])
        self.assertEqual({m["name"] for m in list_trained_models(str(self.project))},
                         {"My cell model", "Second model"})
        another_project = self.project / "Another_Project"
        another_project.mkdir()
        self.assertEqual({m["name"] for m in list_trained_models(str(another_project))},
                         {"My cell model", "Second model"})
        delete_managed_model(str(Path(result["model_path"]).parent), str(self.project))
        self.assertEqual([m["name"] for m in list_trained_models(str(another_project))],
                         ["Second model"])
        with self.assertRaisesRegex(ValueError, "managed"):
            delete_managed_model(str(self.run), str(self.project))


if __name__ == "__main__":
    unittest.main()
