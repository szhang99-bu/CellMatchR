"""Prepare the wizard's built-in models after creating a new app environment."""

from contextlib import ExitStack, contextmanager
from itertools import cycle
import os
from pathlib import Path
import platform
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
from time import monotonic


REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
from cellmatchr.file_paths import write_json_atomically
from cellmatchr.model_download import DEFAULT_WIZARD_MODELS, cellpose_cache_dir


@contextmanager
def skip_key():
    """Read Ctrl+K in an interactive console while retaining normal Ctrl+C."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        yield None
        return
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        import msvcrt

        # Read Ctrl+C as a key here so the hosting batch file and micromamba
        # cannot exit before the model process tree has been cleaned up.
        console = ctypes.windll.kernel32
        handle = wintypes.HANDLE(msvcrt.get_osfhandle(sys.stdin.fileno()))
        mode = wintypes.DWORD()
        if not console.GetConsoleMode(handle, ctypes.byref(mode)):
            yield None
            return
        if not console.SetConsoleMode(handle, mode.value & ~0x0001):  # ENABLE_PROCESSED_INPUT
            yield None
            return

        def pending():
            while msvcrt.kbhit():
                key = msvcrt.getwch()
                if key in ("\x00", "\xe0"):
                    msvcrt.getwch()
                elif key == "\x03":
                    raise KeyboardInterrupt
                elif key == "\x0b":
                    return True
            return False

        try:
            yield pending
        finally:
            console.SetConsoleMode(handle, mode.value)
        return

    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    original = termios.tcgetattr(fd)

    def pending():
        while select.select([fd], [], [], 0)[0]:
            if os.read(fd, 1) == b"\x0b":
                return True
        return False

    try:
        tty.setcbreak(fd, termios.TCSANOW)
        yield pending
    finally:
        termios.tcsetattr(fd, termios.TCSANOW, original)


def stop_worker(worker):
    """Interrupt the model and its package/download subprocesses."""
    if worker.poll() is not None:
        return
    if os.name == "nt":
        try:
            worker.send_signal(signal.CTRL_BREAK_EVENT)
            worker.wait(timeout=5)
            return
        except (OSError, subprocess.TimeoutExpired):
            # /T also stops descendants such as pip and the isolated runtimes.
            subprocess.run(["taskkill.exe", "/PID", str(worker.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
            if worker.poll() is None:
                worker.kill()
    else:
        try:
            os.killpg(worker.pid, signal.SIGINT)
        except ProcessLookupError:
            return
        try:
            worker.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        # A child can outlive the worker that spawned it.
        try:
            os.killpg(worker.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    worker.wait()


_PIP_PROGRESS = re.compile(r"Progress (\d+) of (\d+)$")
_KERAS_PROGRESS = re.compile(r"^(\d+)/(\d+)\s+.+/step$")
_PIP_RICH_PROGRESS = re.compile(r"\b(\d+(?:\.\d+)?)/(\d+(?:\.\d+)?)\s+[kMGT]?B\b")
_TQDM_PROGRESS = re.compile(r"^(?:\d+%\||[\d.]+\s*[kMGT]?i?B\s*\[)")
_PERCENT = re.compile(r"(\d+)%")
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def download_bar(percent):
    filled = min(16, 16 * percent // 100)
    return f"[{'=' * filled}{' ' * (16 - filled)}] {percent:3d}%"


def progress_status(log_path, previous, now):
    """Read the newest download or installation activity from the worker log."""
    with log_path.open("rb") as log:
        size = log.seek(0, os.SEEK_END)
        log.seek(max(0, size - 16_384))
        lines = log.read().decode("utf-8", errors="replace").splitlines()

    for index in range(len(lines) - 1, -1, -1):
        line = _ANSI.sub("", lines[index]).strip()
        pip_progress = _PIP_PROGRESS.fullmatch(line)
        raw = pip_progress or _KERAS_PROGRESS.fullmatch(line)
        if raw:
            count, total = map(int, raw.groups())
            label = next((heading.strip() for heading in reversed(lines[:index])
                          if heading.strip().startswith("Downloading ")), "Downloading package")
            bar = download_bar(100 * count // total) + " " if total > 0 else ""
            if not previous or previous[:2] != (label, total) or count < previous[2]:
                previous = (label, total, count, now, 0.0)
            elif count != previous[2]:
                speed = (count - previous[2]) / max(now - previous[3], 0.001) / 1_000_000
                previous = (label, total, count, now, speed)
            speed = previous[4] if now - previous[3] < 3 else 0
            amount = f"{count / 1_000_000:.1f}"
            if total > 0:
                amount += f"/{total / 1_000_000:.1f}"
            kind = "Package download" if pip_progress else "Model download"
            return f"{kind} {bar}{amount} MB · {speed:.2f} MB/s", previous
        if _TQDM_PROGRESS.match(line) or re.match(r"^\d+/\d+\s+\[", line):
            return line, None
        rich = _PIP_RICH_PROGRESS.search(line)
        if rich:
            downloaded, total = map(float, rich.groups())
            bar = download_bar(min(100, int(100 * downloaded / total))) + " " if total else ""
            return f"Package download {bar}{line[rich.start():]}", None
        if line.startswith("[MODEL] "):
            activity = line.removeprefix("[MODEL] ")
            percent = _PERCENT.search(activity)
            if percent and activity.startswith("Downloading ") and " MB/s" in activity:
                return f"{download_bar(int(percent[1]))} {activity}", None
            return activity, None
        if line.startswith(("Downloading ", "Installing collected packages", "Building wheel",
                            "Preparing metadata", "Collecting ")):
            return line, None
    return "Preparing model", None


def prepare_model(backend, model, caption, log_path, should_skip=None):
    command = [sys.executable, "-u", "-m", "cellmatchr.model_download", backend, model]
    console = sys.stdout.isatty()
    frames = cycle("|/-\\")
    started = monotonic()
    previous = None
    progress = "Preparing model"
    last_report = started
    process_group = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                     else {"start_new_session": True})
    with ExitStack() as resources:
        scratch = resources.enter_context(TemporaryDirectory(dir=log_path.parent))
        log = resources.enter_context(log_path.open("wb"))
        env = dict(os.environ, TMPDIR=scratch, TMP=scratch, TEMP=scratch,
                   CELLMATCHR_SETUP_MODEL="1")
        cellpose_target = None
        if backend == "cellpose" and model == "cpsam":
            target = cellpose_cache_dir() / model
            if not target.exists():
                # Upstream writes its temporary file inside its model directory.
                # Give this attempt its own directory on the same filesystem.
                target.parent.mkdir(parents=True, exist_ok=True)
                pending = Path(resources.enter_context(TemporaryDirectory(
                    prefix=".cellmatchr-setup-", dir=target.parent)))
                env["CELLPOSE_LOCAL_MODELS_PATH"] = str(pending.resolve())
                cellpose_target = target
        with subprocess.Popen(
            command, cwd=REPO_DIR, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT, **process_group,
        ) as worker:
            try:
                while True:
                    now = monotonic()
                    if now - last_report >= (0.5 if console else 15):
                        progress, previous = progress_status(log_path, previous, now)
                        last_report = now
                    elapsed = int(now - started)
                    if console:
                        print(f"\r[{next(frames)}] {caption}  {elapsed // 60:02}:{elapsed % 60:02}"
                              f"  {progress[:115]:115}", end="", flush=True)
                    try:
                        ready = worker.wait(timeout=0.2 if console else 15) == 0
                        if ready and cellpose_target is not None and not cellpose_target.exists():
                            downloaded = pending / model
                            if not downloaded.is_file() or not downloaded.stat().st_size:
                                raise OSError("Cellpose-SAM did not save a complete checkpoint.")
                            downloaded.replace(cellpose_target)
                        return ready
                    except subprocess.TimeoutExpired:
                        if should_skip and should_skip():
                            stop_worker(worker)
                            return None
                        if not console:
                            now = monotonic()
                            progress, previous = progress_status(log_path, previous, now)
                            last_report = now
                            elapsed = int(now - started)
                            print(f"[{next(frames)}] {caption}  {elapsed // 60:02}:{elapsed % 60:02}"
                                  f"  {progress[:115]}", flush=True)
            except KeyboardInterrupt:
                stop_worker(worker)
                raise
            finally:
                if console:
                    print(flush=True)


def main():
    logs = Path(mkdtemp(prefix="CellMatchR-model-setup-"))
    print("\nPreparing the four default Model Selection Wizard models.", flush=True)
    print(f"Model setup logs: {logs}", flush=True)
    unavailable = []
    outcomes = {}
    with skip_key() as should_skip:
        if should_skip:
            print("Ctrl+K skips the current optional model. Ctrl+C stops setup.", flush=True)
        for index, (label, backend, model) in enumerate(DEFAULT_WIZARD_MODELS, start=1):
            caption = f"{index}/{len(DEFAULT_WIZARD_MODELS)}  {label}"
            if backend == "microsam2" and sys.platform == "darwin" and platform.machine() != "arm64":
                print(f"{caption} - skipped because its runtime requires Apple Silicon.", flush=True)
                outcomes[backend] = "unsupported"
                continue
            timing = (" · First-time setup of its separate Python environment for segmentation "
                      "and retraining takes around "
                      "10 minutes. Model weights download afterward." if backend == "microsam2" else "")
            print(f"{caption} - starting{timing}", flush=True)
            log_path = logs / f"{backend}.log"
            try:
                ready = prepare_model(backend, model, caption, log_path, should_skip)
            except OSError as exc:
                ready = False
                print(f"Could not start model setup: {exc}", flush=True)
            if ready:
                outcomes[backend] = "ready"
                print(f"{label} - ready", flush=True)
            else:
                unavailable.append(label)
                outcomes[backend] = "skipped" if ready is None else "failed"
                reason = "skipped" if ready is None else "could not be prepared"
                print(f"{label} - {reason}. Continuing. See {log_path}", flush=True)
    write_json_atomically(logs / "model-status.json", outcomes)
    if unavailable:
        print("Models to retry: " + ", ".join(unavailable), flush=True)
        print("CellMatchR can open with the models that are ready. "
              "Retry unavailable models in Step 3 under Additional Pretrained Model Downloads.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCellMatchR setup canceled.", flush=True)
        raise SystemExit(130)
