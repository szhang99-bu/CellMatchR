"""Host/worker isolation, loss recording and portable Micro-SAM2 exports."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from cellmatchr import microsam2, microsam2_training as worker, retraining
from cellmatchr.launcher import _registered_preprocess


class MicroSam2TrainingTests(unittest.TestCase):
    def test_only_trained_weights_disable_the_second_tiling_pass(self):
        self.assertEqual(microsam2._prediction_options("model.pt"),
                         dict(min_size=0, tile_shape=(0, 0), halo=(0, 0)))
        for name in microsam2.MODELS:
            self.assertEqual(microsam2._prediction_options(name),
                             {} if name in microsam2.BASE_MODELS else {"min_size": 0})

    def test_direct_worker_refuses_host_interpreter_before_reading_request(self):
        env = dict(os.environ, CELLMATCHR_MICROSAM2_RUNTIME=sys.prefix)
        result = subprocess.run([sys.executable, worker.__file__], env=env,
                                input="", text=True, capture_output=True, timeout=10)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires the isolated", result.stderr)

    def test_host_requires_isolated_child_even_if_sam2_is_importable(self):
        command = ["sam2-python", "-I", worker.__file__]
        env = {"CELLMATCHR_TRAINING_SEED": "17"}
        with tempfile.TemporaryDirectory() as directory, \
             patch.dict(sys.modules, {"micro_sam.v2": Mock()}), \
             patch.object(microsam2, "training_command", return_value=(command, env)), \
             patch.object(worker.subprocess, "Popen") as start:
            child = start.return_value.__enter__.return_value
            child.wait.return_value = 1
            output = Path(directory)
            settings = {"tile_shape": (512, 512), "learning_rate": 3e-6}
            def run():
                return retraining.TRAINERS["microsam2"](
                    [("tile one", "label one")], [("test", "mask")], output, 3, "hvit_s_cells", settings)
            with self.assertRaisesRegex(RuntimeError, "code 1"):
                run()
            self.assertEqual(start.call_args.args[0], command)
            self.assertEqual(start.call_args.kwargs["env"], env)
            request = json.loads(child.stdin.write.call_args.args[0])
            self.assertEqual(request[:5], [[["tile one", "label one"]], [["test", "mask"]],
                                           str(output), 3, "hvit_s_cells"])
            self.assertEqual(request[5]["tile_shape"], [512, 512])
            self.assertFalse(Path(request[-1]).exists())
            child.wait.return_value = 0
            with self.assertRaisesRegex(RuntimeError, "without exporting"):
                run()
            (output / worker.MODEL_FILE).touch()
            self.assertEqual(run(), str(output / worker.MODEL_FILE))

    def test_host_rejects_unsupported_models_before_staging(self):
        for model in ("hvit_t", "hvit_s_em_mito", "vit_b_lm", "wrong.pth"):
            with self.subTest(model=model), self.assertRaises(ValueError):
                retraining.train_model(".", "Segmentation", 0, "microsam2", 1, model, "native")

    def test_loss_history_resets_accumulator_and_checks_finite_values(self):
        import torch
        logger = worker._LossLog(None, None)
        for loss in (1., 3.):
            logger.log_train(1, torch.tensor(loss), 1e-5)
        logger.log_validation(2, 0.5)
        logger.log_train(3, torch.tensor(0.3), 3e-6)
        logger.log_validation(3, 0.6)
        self.assertAlmostEqual(logger.history["train_loss"][0], 2.0)
        self.assertAlmostEqual(logger.history["train_loss"][1], 0.3)
        self.assertEqual(logger.history["val_loss"], [0.5, 0.6])
        self.assertEqual(logger.history["learning_rate"], [1e-5, 3e-6])
        logger.log_train(4, torch.tensor(float("nan")), 3e-6)
        with self.assertRaisesRegex(RuntimeError, "Non-finite"):
            logger.log_validation(4, 0.6)

    def test_best_export_has_trained_encoder_decoder_and_original_prompt_weights(self):
        import torch
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            original = {"image_encoder.a": torch.tensor(1), "prompt": torch.tensor(2)}
            weights = {"encoder.inner.a": torch.tensor(3), "out_conv.weight": torch.tensor(4)}
            worker._export(out, original, weights, {"val_loss": [0.3, 0.4]}, 1)
            state = torch.load(out / worker.MODEL_FILE, map_location="cpu", weights_only=True)
            self.assertEqual(set(state), {"model_state", "decoder_state"})
            self.assertEqual(state["model_state"]["image_encoder.a"].item(), 3)
            self.assertEqual(state["model_state"]["prompt"].item(), 2)
            self.assertEqual(state["decoder_state"]["out_conv.weight"].item(), 4)
            self.assertEqual(retraining.epoch_counts(out, "microsam2", 2),
                             dict(requested_epochs=2, completed_epochs=2, selected_epoch=1))
            with self.assertRaisesRegex(RuntimeError, "incomplete image encoder"):
                worker._export(out, original, {"out_conv.weight": torch.tensor(4)}, {}, 1)

    def test_external_export_only_uses_matching_manifest(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(retraining, "list_trained_models", return_value=[]):
            path = Path(directory) / "trained_model.pt"
            record = dict(model_relative_path=path.name, backend="microsam2", preprocess="brightfield_invert")
            manifest = path.with_name("model.json")
            manifest.write_text(json.dumps(record))
            self.assertEqual(_registered_preprocess("microsam2", str(path), ""), "brightfield_invert")
            self.assertEqual(_registered_preprocess("microsam2", str(path.with_name("other.pt")), ""), "")
            manifest.write_text("oops")
            self.assertEqual(_registered_preprocess("microsam2", str(path), ""), "")
