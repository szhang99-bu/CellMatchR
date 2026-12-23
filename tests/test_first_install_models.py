import hashlib
import io
import subprocess
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from cellmatchr import install_state, stardist_runtime
from cellmatchr.launcher import _adopt_legacy_installation
from cellmatchr.microsam2 import _set_installer_pip_progress
from cellmatchr.model_download import MICROSAM_HYPHA_ARTIFACTS, fetch_microsam_weight
from scripts import prepare_default_models as setup


class FirstInstallModelsTests(unittest.TestCase):
    def test_pinned_microsam_uses_official_replacement_urls(self):
        import pooch

        data = b"fixture weights"
        digest = hashlib.sha256(data).hexdigest()
        with TemporaryDirectory() as temp:
            for artifact in MICROSAM_HYPHA_ARTIFACTS:
                for filename in ("vit_b.pt", "vit_b_decoder.pt"):
                    with self.subTest(artifact=artifact, filename=filename):
                        base = Path(temp) / artifact
                        retired = f"https://uk1s3.embassy.ebi.ac.uk/public-datasets/bioimage.io/{artifact}/1.2/files/{filename}"
                        registry = pooch.create(base, "", registry={filename: digest}, urls={filename: retired})

                        def supply(url, path, _registry):
                            self.assertEqual(url, f"https://hypha.aicell.io/bioimage-io/artifacts/{artifact}/files/{filename}?version=v2")
                            Path(path).write_bytes(data)

                        with patch("pooch.HTTPDownloader", return_value=supply):
                            self.assertEqual(Path(fetch_microsam_weight(registry, filename)).read_bytes(), data)
                        self.assertEqual(registry.get_url(filename), retired)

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
        self.assertIn("2/4", stdout.getvalue())
        self.assertIn("separate Python environment for segmentation and retraining", stdout.getvalue())
        self.assertIn("takes around 10 minutes. Model weights download afterward.", stdout.getvalue())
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

    def test_skip_stops_only_the_active_attempt(self):
        with TemporaryDirectory() as temp, patch.object(setup.subprocess, "Popen") as spawn, \
                patch.object(setup, "stop_worker") as stop, \
                patch.object(setup, "cellpose_cache_dir", return_value=Path(temp)):
            worker = spawn.return_value.__enter__.return_value
            worker.wait.side_effect = subprocess.TimeoutExpired("model", 1)
            ready = setup.prepare_model("cellpose", "cpsam", "Working", Path(temp) / "model.log",
                                        should_skip=lambda: True)
            self.assertEqual([p.name for p in Path(temp).iterdir()], ["model.log"])
        self.assertIsNone(ready)
        stop.assert_called_once_with(worker)

    def test_cancel_stops_remaining_model_attempts(self):
        with TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), \
                patch.object(setup, "mkdtemp", return_value=temp), \
                patch.object(setup, "prepare_model", side_effect=KeyboardInterrupt) as prepare:
            with self.assertRaises(KeyboardInterrupt):
                setup.main()
        self.assertEqual(prepare.call_count, 1)

    def test_cellpose_publishes_successful_download_from_its_own_temporary_directory(self):
        with TemporaryDirectory() as temp:
            output = Path(temp)
            worker = MagicMock()
            worker.__enter__.return_value = worker
            worker.wait.return_value = 0

            def download(*args, env, **kwargs):
                pending = Path(env["CELLPOSE_LOCAL_MODELS_PATH"])
                self.assertNotEqual(pending, output)
                (pending / "cpsam").write_bytes(b"downloaded weights")
                return worker

            with patch.object(setup, "cellpose_cache_dir", return_value=output), \
                    patch.object(setup.subprocess, "Popen", side_effect=download):
                self.assertTrue(setup.prepare_model("cellpose", "cpsam", "Working", output / "model.log"))
            self.assertEqual((output / "cpsam").read_bytes(), b"downloaded weights")
            self.assertEqual({p.name for p in output.iterdir()}, {"cpsam", "model.log"})

    def test_download_progress_reports_actual_bytes_and_speed(self):
        with TemporaryDirectory() as temp:
            log = Path(temp) / "model.log"
            log.write_text("Downloading package.whl\nProgress 1000000 of 10000000\n")
            _, previous = setup.progress_status(log, None, 1)
            log.write_text("Downloading package.whl\nProgress 6000000 of 10000000\n")
            summary, _ = setup.progress_status(log, previous, 3)
            self.assertIn("60%", summary)
            self.assertIn("6.0/10.0 MB", summary)
            self.assertIn("2.50 MB/s", summary)

    def test_older_venv_pip_keeps_its_supported_progress_setting(self):
        for output, expected in (("[on, off]", "on"), ("[auto, on, off, raw]", "raw")):
            with self.subTest(output=output), patch("cellmatchr.microsam2.subprocess.check_output",
                                                    return_value=output):
                env = {"CELLMATCHR_SETUP_MODEL": "1"}
                _set_installer_pip_progress("python", env)
                self.assertEqual(env.get("PIP_PROGRESS_BAR"), expected)
                self.assertEqual(env.get("FORCE_COLOR"), "1" if expected == "on" else None)

    def test_older_pip_progress_is_rendered_with_transfer_speed(self):
        with TemporaryDirectory() as temp:
            log = Path(temp) / "model.log"
            log.write_text("Downloading torch.whl\n\r\x1b[32m======\x1b[0m 120.4/2867.4 MB 26.4 MB/s eta 0:01:44")
            status, _ = setup.progress_status(log, None, 1)
            self.assertIn("120.4/2867.4 MB", status)
            self.assertIn("26.4 MB/s", status)
            self.assertTrue(status.startswith("Package download ["))
            self.assertNotIn("\x1b", status)

    def test_windows_stardist_loads_verified_extraction_directly(self):
        with TemporaryDirectory() as temp:
            extracted = Path(temp) / "2D_versatile_fluo_extracted"
            extracted.mkdir()
            model = MagicMock()
            model.__name__ = "StarDist2D"
            pretrained = SimpleNamespace(
                get_model_details=MagicMock(return_value=(
                    "2D_versatile_fluo", None, {"url": "https://example.test/model.zip", "hash": "registered"})),
                get_file=MagicMock(return_value=str(extracted)),
            )
            with patch.object(stardist_runtime, "os", SimpleNamespace(name="nt")), patch.dict(
                "sys.modules", {"csbdeep.models.pretrained": pretrained},
            ):
                self.assertIs(stardist_runtime._load_stardist(model, ""), model.return_value)
            pretrained.get_file.assert_called_once()
            self.assertEqual(pretrained.get_file.call_args.kwargs["file_hash"], "registered")
            model.assert_called_once_with(None, name=extracted.name, basedir=extracted.parent)
            model.from_pretrained.assert_not_called()
            self.assertIsNone(model.return_value.basedir)

    def test_complete_marker_prevents_any_startup_health_check(self):
        with TemporaryDirectory() as temp:
            prefix = Path(temp) / "cellmatchr"
            (prefix / "conda-meta").mkdir(parents=True)
            with patch.object(install_state.sys, "prefix", str(prefix)), \
                    patch.object(install_state, "core_health_error") as check:
                install_state.mark_installed()
                root = MagicMock()
                _adopt_legacy_installation(root)
            root.after.assert_not_called()
            check.assert_not_called()

    def test_background_check_adopts_a_healthy_legacy_environment(self):
        with TemporaryDirectory() as temp:
            prefix = Path(temp) / "cellmatchr"
            (prefix / "conda-meta").mkdir(parents=True)
            root = MagicMock()
            with patch.object(install_state.sys, "prefix", str(prefix)), \
                    patch.object(install_state, "core_health_error", return_value="") as check, \
                    patch("cellmatchr.launcher.threading.Thread") as worker:
                worker.side_effect = lambda **kwargs: MagicMock(start=kwargs["target"])
                _adopt_legacy_installation(root)
                installing, complete = install_state.installation_markers()
                self.assertTrue(complete.is_file())
                self.assertFalse(installing.exists())
                _adopt_legacy_installation(root)
            check.assert_called_once_with()
            root.after.assert_called_once()


if __name__ == "__main__":
    unittest.main()
