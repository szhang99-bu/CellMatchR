"""Exercise shortcut decisions without changing a developer's Git checkout."""

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import windows_desktop as desktop


class WindowDetectionTests(unittest.TestCase):
    def test_detect_open_app_and_standalone_helpers(self):
        for arguments in (["python", "-u", "scripts/run_cellmatchr.py"],
                          ["python", "cellmatchr/roi_editor.py"],
                          ["python", "-m", "cellmatchr.retraining"],
                          ["python", "unrelated/analysis.py"]):
            process = unittest.mock.Mock(info={"name": "python.exe", "cmdline": arguments})
            with self.subTest(args=arguments), patch("psutil.process_iter", return_value=[process]):
                self.assertEqual(desktop.in_use(), "unrelated" not in arguments[-1])


class WindowsDesktopTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.repo = Path(folder.name) / "CellMatchR App"
        (self.repo / ".git").mkdir(parents=True)
        (self.repo / "run-windows.cmd").touch()
        self.head = self.repo / ".git" / "HEAD"
        self.head.write_text("ref: refs/heads/main\n")
        self.responses = {"remote": desktop.ORIGIN, "fetch": "", "status": "",
                          "diff": "", "merge-base": "", "merge": ""}
        self.current = "old"
        self.commands = []
        for name, options in (("shutil.which", dict(return_value="git")),
                              ("in_use", dict(return_value=False)),
                              ("subprocess.run", dict(side_effect=self.git))):
            mock = patch("scripts.windows_desktop." + name, **options)
            mock.start()
            self.addCleanup(mock.stop)

    def git(self, argv, **kwargs):
        self.assertEqual(kwargs["cwd"], self.repo)
        command, *args = argv[3:]
        self.commands.append((command, *args))
        if command == "rev-parse":
            value = self.current if args[-1] == "HEAD" else "new"
        else:
            value = self.responses[command]
        if isinstance(value, Exception):
            raise value
        if command == "fetch":
            self.assertEqual(args[-1], "refs/heads/main:refs/remotes/origin/main")
            self.assertEqual(kwargs["env"]["GIT_TERMINAL_PROMPT"], "0")
            self.assertTrue(kwargs["timeout"])
        return subprocess.CompletedProcess(argv, 0, stdout=value.encode())

    def test_published_fast_forward_only(self):
        self.assertIn("Updated", desktop.update(self.repo))
        self.assertEqual(self.commands[-1], ("merge", "--ff-only", "--no-autostash", "new"))
        self.assertIn(("merge-base", "--is-ancestor", "HEAD", "new"), self.commands)

    def test_skip_when_current_in_use_dirty_untrusted_or_dependencies_changed(self):
        self.current = "new"
        self.assertIn("current", desktop.update(self.repo))
        self.current = "old"
        desktop.in_use.return_value = True
        self.assertIn("open", desktop.update(self.repo))
        desktop.in_use.return_value = False
        for key, value, hint in (("status", " M launcher.py", "Local files"),
                                 ("remote", "https://example.org/other", "Unrecognized"),
                                 ("diff", "environment-windows.yml", "dependencies"),
                                 ("merge-base", subprocess.CalledProcessError(1, "git"), "Could not")):
            with self.subTest(key=key), patch.dict(self.responses, {key: value}):
                self.assertIn(hint, desktop.update(self.repo))
        self.assertFalse(any(cmd[0] == "merge" for cmd in self.commands))

    @patch("scripts.windows_desktop.subprocess.call", return_value=0)
    def test_offline_still_launches_main_from_its_own_folder(self, call):
        self.responses["fetch"] = subprocess.TimeoutExpired("git", 8)
        self.assertEqual(desktop.main(self.repo), 0)
        self.assertEqual(call.call_args.kwargs["cwd"], self.repo)
        self.assertEqual(call.call_args.args[0][-1], "run-windows.cmd")
        self.assertFalse(any(cmd[0] == "merge" for cmd in self.commands))

    def test_refuse_test_even_when_git_is_unavailable(self):
        self.head.write_text("ref: refs/heads/test\n")
        with patch.object(desktop.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "main"):
                desktop.update(self.repo)
        self.assertFalse(self.commands)

    def test_recheck_before_merge(self):
        desktop.in_use.side_effect = [False, True]
        self.assertIn("in use", desktop.update(self.repo))
        self.assertFalse(any(cmd[0] == "merge" for cmd in self.commands))
