"""Check preset values and their handoff without downloading model weights."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import tifffile

from cellmatchr import retraining, stardist_training


class TrainingRecipeTests(unittest.TestCase):
    def test_sam_encoder_settings_are_independent_of_the_epoch_limits(self):
        from cellmatchr.training_comparison import make_trial

        for family, default in (("microsam", True), ("microsam2", False)):
            for name in retraining.TRAINING_PRESETS:
                with self.subTest(family=family, preset=name):
                    trial = make_trial(family, "", name, "raw_percentile")
                    self.assertIs(trial["advanced"]["freeze_encoder"], default)
                    self.assertEqual(trial["preset"], name)
                    custom = dict(trial["advanced"], freeze_encoder=not default)
                    self.assertEqual(retraining.preset_label(family, name, trial["epochs"], custom),
                                     f"Custom · {name}")
            self.assertEqual(make_trial(family, "", "Default training", "raw_percentile",
                                        epochs=40)["epochs"], 40)
        for family, flag in (("microsam2", "no"), ("cellpose", True), ("stardist", False)):
            with self.subTest(family=family, flag=flag), self.assertRaises(ValueError):
                retraining.validate_advanced(family, {"freeze_encoder": flag})

    def test_microsam2_cli_can_freeze_encoder_and_override_limit(self):
        argv = ["train", "--project", "test", "--seg-run", "Segmentation", "--channel", "0",
                "--backend", "microsam2", "--epochs", "40", "--preprocess", "native",
                "--freeze-encoder", "yes"]
        with patch.object(sys, "argv", argv), patch.object(retraining, "train_model") as train:
            retraining.main()
        self.assertEqual(train.call_args.args[4], 40)
        self.assertIs(train.call_args.args[8]["freeze_encoder"], True)
        self.assertEqual(train.call_args.kwargs["preset"], "Custom · Default training")

    def test_every_backend_and_preset(self):
        # Each row specifies Micro-SAM, Cellpose, StarDist and Micro-SAM2 epochs,
        # the transfer learning rate and the sampling policy.
        expected = {
            "Default training": (20, 40, 2, 2, 1e-5, "none"),
            "High recall": (16, 50, 1, 2, 1e-5, "missed_cells"),
            "High precision": (3, 15, 5, 2, 1e-5, "rejected_cells"),
            "Gentle follow-up": (8, 11, 1, 1, 3e-6, "none"),
            "Recall follow-up": (8, 11, 1, 1, 3e-6, "missed_cells"),
            "Precision follow-up": (8, 11, 1, 1, 3e-6, "rejected_cells"),
            "Short trial": (5, 11, 1, 1, 1e-5, "none"),
        }
        self.assertEqual(set(retraining.TRAINING_PRESETS), set(expected))
        for name, (sam, cp, sd, sam2, rate, focus) in expected.items():
            for backend, epochs in (("microsam", sam), ("cellpose", cp), ("stardist", sd),
                                    ("microsam2", sam2)):
                with self.subTest(backend=backend, preset=name):
                    recipe = retraining.training_recipe(backend, name)
                    self.assertEqual(recipe["epochs"], epochs)
                    self.assertEqual(recipe["learning_rate"], rate)
                    equal = backend == "cellpose" and name.startswith("High ")
                    self.assertEqual(recipe["sampling_focus"], "none" if equal else focus)

    def test_cli_and_comparison_match_for_all_goals_and_both_modalities(self):
        from cellmatchr.training_comparison import make_trial
        for backend in retraining.BACKENDS:
            for preset in retraining.TRAINING_PRESETS:
                for kind, mode in (("vsi", "brightfield_invert"), ("czi", "tile_clahe_mild")):
                    config = dict(input_type=kind, slide_signal_type="brightfield",
                                  seg_preprocess_mode=mode, seg_channels="0")
                    argv = ["train", "--project", "test", "--seg-run", "Segmentation",
                            "--channel", "0", "--backend", backend, "--preset", preset]
                    with self.subTest(backend=backend, preset=preset, kind=kind), \
                         patch.object(retraining, "load_project_config", return_value=config), \
                         patch.object(retraining, "train_model") as train, patch.object(sys, "argv", argv):
                        retraining.main()
                        trial = make_trial(backend, "", preset, mode)
                        args = train.call_args.args
                        self.assertEqual(args[4], trial["epochs"])
                        self.assertEqual(args[6], trial["preprocess"])
                        self.assertEqual(train.call_args.kwargs["preset"], preset)
                        for setting in ("learning_rate", "sampling_focus"):
                            self.assertEqual(args[8][setting], trial["advanced"][setting])

    def test_cli_manual_settings_override_preset_and_are_reported(self):
        argv = ["train", "--project", "test", "--seg-run", "Segmentation", "--channel", "1",
                "--backend", "cellpose", "--preset", "High recall", "--epochs", "100",
                "--preprocess", "native", "--sampling-focus", "missed_cells", "--learning-rate", "2e-5"]
        with patch.object(sys, "argv", argv), patch.object(retraining, "train_model") as train:
            retraining.main()
        args = train.call_args.args
        self.assertEqual((args[4], args[6]), (100, "native"))
        self.assertEqual(args[8], dict(learning_rate=2e-5, sampling_focus="missed_cells"))
        self.assertEqual(train.call_args.kwargs["preset"], "Custom · High recall")
        for family, settings in (("microsam", {"freeze_encoder": False}),
                                 ("cellpose", {"batch_size": 2}), ("stardist", {"loss": "mse"})):
            epochs = retraining.training_recipe(family, "Default training")["epochs"]
            self.assertEqual(retraining.preset_label(family, "Default training", epochs, settings),
                             "Custom · Default training")

    def test_comparison_uses_the_same_baseline_and_honours_manual_epochs(self):
        from cellmatchr.training_comparison import make_trial
        for family, default in (("microsam", 20), ("cellpose", 40), ("stardist", 2), ("microsam2", 2)):
            args = family, "", "Default training", "raw_percentile"
            trial = make_trial(*args)
            self.assertEqual(trial["epochs"], default)
            self.assertEqual(trial["advanced"]["learning_rate"], 1e-5)
            self.assertEqual(trial["advanced"]["batch_size"], 1)
            self.assertEqual(make_trial(*args, epochs=30)["epochs"], 30)

    def test_cellpose_rejects_zero_update_run_and_passes_warmup_recipe(self):
        model = Mock()
        train_seg = Mock(return_value=("saved", [1.0] * 11, [0.5] * 11))
        cellpose = SimpleNamespace(models=SimpleNamespace(CellposeModel=model),
                                   train=SimpleNamespace(train_seg=train_seg))
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False),
                                backends=SimpleNamespace())
        data = {"train": 10, "mask": 1, "holdout": 20, "reference": 2}
        pairs = ([("train", "mask")], [("holdout", "reference")])
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(sys.modules, {"cellpose": cellpose, "torch": torch}), \
             patch.object(retraining, "read_tiff", side_effect=data.__getitem__):
            with self.assertRaises(ValueError):
                retraining._train_cellpose(*pairs, Path(directory), 1, "")
            train_seg.assert_not_called()
            recipe = retraining.training_recipe("cellpose", "Gentle follow-up")
            retraining._train_cellpose(*pairs, Path(directory), recipe["epochs"], "previous",
                                       {"learning_rate": recipe["learning_rate"]})
        model.assert_called_once_with(gpu=False, pretrained_model="previous")
        train_seg.assert_called_once()
        kwargs = train_seg.call_args.kwargs
        self.assertEqual(kwargs["weight_decay"], 0.1)
        self.assertEqual((kwargs["n_epochs"], kwargs["learning_rate"], kwargs["batch_size"]),
                         (11, 3e-6, 1))
        self.assertEqual((kwargs["train_data"], kwargs["train_labels"]), ([10], [1]))
        self.assertEqual((kwargs["test_data"], kwargs["test_labels"]), ([20], [2]))

    def test_stardist_uses_transfer_rate_and_records_overrides(self):
        base = SimpleNamespace(train_learning_rate=0.0003, train_shape_completion=False)
        pretrained = Mock(config=base)
        pretrained.thresholds = SimpleNamespace(prob=0.45, nms=0.38)
        pretrained._axes_div_by.return_value = (16, 16)
        for name, rate, epochs in (("Default training", 1e-5, 2),
                                   ("Gentle follow-up", 3e-6, 1)):
            trained = Mock()
            model = Mock(side_effect=lambda config, **kw: trained if config else pretrained)
            modules = {"stardist": SimpleNamespace(),
                       "stardist.models": SimpleNamespace(StarDist2D=model)}
            with self.subTest(preset=name), tempfile.TemporaryDirectory() as directory, \
                 patch.dict(sys.modules, modules), \
                 patch("cellmatchr.stardist_runtime._load_stardist", return_value=pretrained) as load:
                root = Path(directory)
                pairs = []
                for i in (1, 2):
                    image, labels = root / f"image{i}.tif", root / f"labels{i}.tif"
                    tifffile.imwrite(image, np.full((16, 16), i, np.uint8))
                    tifffile.imwrite(labels, np.ones((16, 16), np.uint32))
                    pairs.append((str(image), str(labels)))
                recipe = retraining.training_recipe("stardist", name)
                lr = recipe["learning_rate"]
                source = str(root) if name == "Gentle follow-up" else ""
                if source:
                    (root / "config.json").write_text('{"n_dim": 2, "n_channel_in": 1}')
                    (root / "weights_best.h5").write_bytes(b"mock weights")
                retraining._train_stardist(pairs[:1], pairs[1:], root, recipe["epochs"], source,
                                           {} if lr is None else {"learning_rate": lr})
                if source:
                    load.assert_not_called()
                    model.assert_any_call(None, name=root.name, basedir=str(root.parent))
                else:
                    load.assert_called_once_with(model, "")
                config = model.call_args.args[0]
                self.assertEqual(config.train_learning_rate, rate)
                self.assertEqual(config.train_batch_size, 1)
                self.assertEqual(base.train_learning_rate, 0.0003)
                self.assertEqual(trained.train.call_args.kwargs["epochs"], epochs)
                self.assertEqual(config.train_epochs, epochs)
                self.assertEqual(config.train_steps_per_epoch, 1)
                self.assertEqual(trained.train.call_args.kwargs["steps_per_epoch"], 1)
                threshold_path = root / "cellmatchr_stardist" / "thresholds.json"
                self.assertEqual(json.loads(threshold_path.read_text()), {"prob": 0.45, "nms": 0.38})
                # Release TIFF memmaps before Windows removes the temporary directory.
                trained.reset_mock()

    def test_stardist_compacts_slide_ids_and_preserves_source_masks(self):
        cases = (
            (np.array([[0, 65536, 1], [65537, 65536, 0]], np.uint32),
             [[0, 2, 1], [3, 2, 0]], 0),
            (np.array([[65536, 65537], [65537, 65536]], np.uint32),
             [[1, 2], [2, 1]], 1),
        )
        for labels, expected, border in cases:
            with self.subTest(border=border), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "labels.tif"
                tifffile.imwrite(path, labels)
                padded = np.pad(expected, border)
                region = tuple(slice(border, border + size) for size in labels.shape)
                prepared = stardist_training._stardist_labels(path, padded.shape, region)
                np.testing.assert_array_equal(prepared, padded)
                del prepared
                np.testing.assert_array_equal(tifffile.imread(path), labels)

    def test_stardist_rejects_too_many_distinct_cells_in_one_tile(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "labels.tif"
            labels = np.arange(1, 65537, dtype=np.uint32).reshape(256, 256)
            tifffile.imwrite(path, labels)
            with self.assertRaisesRegex(ValueError, "65,535"):
                stardist_training._stardist_labels(path, labels.shape, np.s_[:, :])

    def test_isolated_stardist_forwards_seed_and_propagates_failed_training(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(sys.modules, {"stardist.models": None}), \
             patch.dict(os.environ, CELLMATCHR_TRAINING_SEED="81", PYTHONPATH="/ignored"), \
             patch.object(stardist_training.runtime, "_runtime", return_value="optional-python"), \
             patch.object(stardist_training.subprocess, "Popen") as launch:
            child = launch.return_value.__enter__.return_value
            child.wait.return_value = 9
            with self.assertRaisesRegex(RuntimeError, "code 9"):
                retraining._train_stardist([("raw", "mask")], [], Path(directory), 3, "")
            env = launch.call_args.kwargs["env"]
            self.assertEqual(env["CELLMATCHR_TRAINING_SEED"], "81")
            self.assertNotIn("PYTHONPATH", env)
            self.assertEqual(launch.call_args.args[0][:2], ["optional-python", "-I"])
            self.assertEqual(json.loads(child.stdin.write.call_args.args[0])[0], [["raw", "mask"]])
