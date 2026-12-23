"""The isolated StarDist worker must stop on cancellation without blocking imports."""

import sys
import unittest
from unittest.mock import Mock, call, patch

from cellmatchr import stardist_runtime, stardist_training


class StarDistWorkerTests(unittest.TestCase):
    def test_windows_worker_defaults_to_standard_cpu_kernels_only_when_unset(self):
        with patch.object(stardist_runtime, "os") as system, \
             patch.object(stardist_runtime, "_environment", side_effect=[{}, {"TF_ENABLE_ONEDNN_OPTS": "1"}, {}]):
            system.name = "nt"
            self.assertEqual(stardist_runtime._worker_environment()["TF_ENABLE_ONEDNN_OPTS"], "0")
            self.assertEqual(stardist_runtime._worker_environment()["TF_ENABLE_ONEDNN_OPTS"], "1")
            system.name = "posix"
            self.assertNotIn("TF_ENABLE_ONEDNN_OPTS", stardist_runtime._worker_environment())

    def test_windows_polls_until_pipe_closes_without_blocking_stdin(self):
        kernel, crt = Mock(), Mock()
        crt.get_osfhandle.return_value = 123
        kernel.PeekNamedPipe.side_effect = [(0, 0), BrokenPipeError()]
        with patch.dict(sys.modules, {"_winapi": kernel, "msvcrt": crt}), \
             patch.object(stardist_training, "os") as system, \
             patch.object(sys, "stdin") as stdin, patch("time.sleep") as sleep:
            system.name = "nt"
            system._exit.side_effect = SystemExit(1)
            with self.assertRaises(SystemExit):
                stardist_training._watch_parent()
            crt.get_osfhandle.assert_called_once_with(stdin.fileno())
            self.assertEqual(kernel.PeekNamedPipe.call_args_list, [call(123, 0)] * 2)
            sleep.assert_called_once()
            system.read.assert_not_called()
            system._exit.assert_called_once_with(1)

    def test_posix_stops_on_pipe_eof(self):
        with patch.object(stardist_training, "os") as system, patch.object(sys, "stdin") as stdin:
            system.name = "posix"
            system.read.return_value = b""
            stardist_training._watch_parent()
            system.read.assert_called_once_with(stdin.fileno(), 1)
            system._exit.assert_called_once_with(1)
