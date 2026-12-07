import json
from pathlib import Path
import os
import sys
import tempfile
from threading import Event, Timer
import unittest
from unittest.mock import patch
from venv import EnvBuilder
from zipfile import ZipFile

from cellmatchr.plugin_manager import PluginSession, PluginStore
from cellmatchr.plugin_workers import WorkerCancelled, run_worker


class PluginLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="CellMatchR plugin tests ")
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.store = PluginStore(self.root / "store")

    def wheel(self, version, *, entry="cm_test_tool:factory", dependency=""):
        info = f"cm_test_tool-{version}.dist-info"
        path = self.root / f"cm_test_tool-{version}-py3-none-any.whl"
        with ZipFile(path, "w") as wheel:
            wheel.writestr("cm_test_tool/__init__.py", f"def factory():\n    return {version!r}\n")
            wheel.writestr(f"{info}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\n")
            wheel.writestr(f"{info}/METADATA", f"Name: cm-test-tool\nVersion: {version}\n{dependency}")
            wheel.writestr(f"{info}/entry_points.txt", f"[cellmatchr.slide_tools.v1]\ncm-test-tool = {entry}")
        return path

    def test_install_enable_update_restore_and_uninstall(self):
        record = self.store.install(self.wheel("1.0"))
        self.assertFalse(record["enabled"])
        self.assertNotIn("cm_test_tool", sys.modules)
        self.assertEqual(PluginSession(self.store).records, {})
        self.store.set_enabled("cm-test-tool", True)
        session = PluginSession(self.store)
        original_path = sys.path[:]
        _, factory = session.factory("cm-test-tool")
        self.addCleanup(sys.modules.pop, "cm_test_tool", None)
        self.addCleanup(session._temp.cleanup)
        self.store.install(self.wheel("1.1"), update_id="cm-test-tool")
        self.assertEqual(self.store.installed()[0]["version"], "1.1")
        self.assertEqual(session.factory("cm-test-tool")[1](), "1.0")
        self.store.restore_previous("cm-test-tool")
        self.assertTrue(self.store.installed()[0]["enabled"])
        self.assertEqual(self.store.installed()[0]["version"], "1.0")
        self.store.uninstall("cm-test-tool")
        self.assertEqual(self.store.installed(), [])
        self.assertEqual(list(self.store.payloads.iterdir()), [])
        self.assertEqual(factory(), "1.0")
        self.assertEqual(sys.path, original_path)

    def test_invalid_upgrade_keeps_previous_version(self):
        self.store.install(self.wheel("1.0"))
        with self.assertRaisesRegex(ValueError, "module is absent"):
            self.store.install(self.wheel("1.1", entry="cm_test_tool.missing:factory"), update_id="cm-test-tool")
        with self.assertRaisesRegex(ValueError, "runtime is missing"):
            self.store.install(self.wheel("1.2", dependency="Requires-Dist: missing-example-package\n"),
                               update_id="cm-test-tool")
        self.assertEqual(self.store.installed()[0]["version"], "1.0")

    def test_changed_unopened_plugin_requires_restart(self):
        self.store.install(self.wheel("1.0"))
        self.store.set_enabled("cm-test-tool", True)
        session = PluginSession(self.store)
        self.store.install(self.wheel("1.1"), update_id="cm-test-tool")
        try:
            with self.assertRaisesRegex(ValueError, "Restart"):
                session.factory("cm-test-tool")
        finally:
            session._temp.cleanup()

    def test_invalid_registry_is_reported(self):
        self.store.install(self.wheel("1.0"))
        records = json.loads(self.store.index.read_text())
        del records["cm-test-tool"]["entry"]
        self.store.index.write_text(json.dumps(records))
        with self.assertRaisesRegex(ValueError, "registry is invalid"):
            self.store.installed()


class PluginWorkerTests(unittest.TestCase):
    def test_worker_uses_separate_environment_and_isolates_python_path(self):
        with tempfile.TemporaryDirectory(prefix="CellMatchR worker ") as directory:
            root = Path(directory)
            environment = root / "worker env"
            EnvBuilder(with_pip=False).create(environment)
            executable = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
            script = root / "predict.py"
            script.write_text(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "request = json.loads(Path(sys.argv[1]).read_text())\n"
                "Path(sys.argv[2]).write_text(json.dumps({"
                "'request': request, 'prefix': sys.prefix, 'path': os.environ.get('PYTHONPATH'), "
                "'isolated': sys.flags.isolated}))\n",
                encoding="utf-8",
            )
            with patch.dict("os.environ", {"PYTHONPATH": directory}):
                result = run_worker(executable, script, {"image": "example.tif"})
            self.assertEqual(Path(result.pop("prefix")).resolve(), environment.resolve())
            self.assertEqual(result, {"request": {"image": "example.tif"}, "path": None, "isolated": 1})

    def test_worker_can_be_cancelled(self):
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "slow.py"
            script.write_text("import time\ntime.sleep(30)\n", encoding="utf-8")
            cancel = Event()
            timer = Timer(0.3, cancel.set)
            timer.start()
            try:
                with self.assertRaises(WorkerCancelled):
                    run_worker(sys.executable, script, {}, cancelled=cancel.is_set)
            finally:
                timer.cancel()
                timer.join()
