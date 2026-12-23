"""Parent liveness check shared by isolated training interpreters."""

import os
import sys


def watch_parent():
    fd = sys.stdin.fileno()
    if os.name == "nt":
        # A blocking Windows pipe read can stall imports when
        # another thread checks stdin. Poll for a broken pipe without reading.
        import _winapi
        import msvcrt
        import time

        pipe = msvcrt.get_osfhandle(fd)
        while True:
            try:
                _winapi.PeekNamedPipe(pipe, 0)
            except OSError:
                os._exit(1)
            time.sleep(0.25)
    elif not os.read(fd, 1):
        os._exit(1)
