import io
import subprocess
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

from scripts import prepare_default_models as setup


class FirstInstallModelsTests(unittest.TestCase):
    def test_unavailable_models_do_not_stop_the_other_attempts(self):
        stdout = io.StringIO()
        with (TemporaryDirectory() as temp, redirect_stdout(stdout),
              patch.object(setup, "mkdtemp", return_value=temp),
              patch.object(setup.platform, "machine", return_value="arm64"),
              patch.object(setup, "prepare_model", side_effect=[False, True, OSError("offline"), True]) as prepare):
            setup.main()

        attempted = [call.args[:2] for call in prepare.call_args_list]
        self.assertEqual(attempted, [(backend, model) for _, backend, model in setup.DEFAULT_WIZARD_MODELS])
        self.assertIn("StarDist · 2D versatile fluorescence - ready", stdout.getvalue())
        self.assertIn("Models to retry: Micro-SAM · vit_b_lm, Cellpose-SAM", stdout.getvalue())
        self.assertIn("Additional Pretrained Model Downloads", stdout.getvalue())

    def test_progress_during_silent_model_preparation(self):
        for interactive in (True, False):
            with self.subTest(interactive=interactive), TemporaryDirectory() as temp:
                worker = MagicMock()
                worker.wait.side_effect = [subprocess.TimeoutExpired("model", 1), 0]
                stdout = io.StringIO()
                with (patch.object(setup.subprocess, "Popen") as spawn, redirect_stdout(stdout),
                      patch.object(stdout, "isatty", return_value=interactive)):
                    spawn.return_value.__enter__.return_value = worker
                    self.assertTrue(setup.prepare_model("microsam2", "hvit_b_cells", "Working", Path(temp) / "model.log"))
                self.assertIn("[|] Working", stdout.getvalue())
                self.assertEqual("\r" in stdout.getvalue(), interactive)


if __name__ == "__main__":
    unittest.main()
