"""Prepare the wizard's built-in models after creating a new app environment."""

from itertools import cycle
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic


REPO_DIR = Path(__file__).resolve().parents[1]
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))
from cellmatchr.model_download import DEFAULT_WIZARD_MODELS


def prepare_model(backend, model, caption, log_path):
    command = [sys.executable, "-u", "-m", "cellmatchr.model_download", backend, model]
    console = sys.stdout.isatty()
    frames = cycle("|/-\\")
    started = monotonic()
    with log_path.open("wb") as log, subprocess.Popen(
        command, cwd=REPO_DIR,
        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
    ) as worker:
        try:
            while True:
                elapsed = int(monotonic() - started)
                if console:
                    print(f"\r[{next(frames)}] {caption}  {elapsed // 60:02}:{elapsed % 60:02}",
                          end="", flush=True)
                try:
                    return worker.wait(timeout=0.2 if console else 15) == 0
                except subprocess.TimeoutExpired:
                    if not console:
                        elapsed = int(monotonic() - started)
                        print(f"[{next(frames)}] {caption}  {elapsed // 60:02}:{elapsed % 60:02}",
                              flush=True)
        except KeyboardInterrupt:
            if worker.poll() is None:
                worker.terminate()
            raise
        finally:
            if console:
                print(flush=True)


def main():
    logs = Path(mkdtemp(prefix="CellMatchR-model-setup-"))
    print("\nPreparing the four default Model Selection Wizard models.", flush=True)
    print("Leave this terminal open. micro-SAM2 creates a separate environment "
          "and can take 10 minutes or longer, especially on a slow connection.", flush=True)
    print(f"Model setup logs: {logs}", flush=True)
    unavailable = []
    for index, (label, backend, model) in enumerate(DEFAULT_WIZARD_MODELS, start=1):
        caption = f"{index}/{len(DEFAULT_WIZARD_MODELS)}  {label}"
        if backend == "microsam2" and sys.platform == "darwin" and platform.machine() != "arm64":
            print(f"{caption} - skipped because its runtime requires Apple Silicon.", flush=True)
            continue
        print(f"{caption} - starting", flush=True)
        log_path = logs / f"{backend}.log"
        try:
            ready = prepare_model(backend, model, caption, log_path)
        except OSError as exc:
            ready = False
            print(f"Could not start model setup: {exc}", flush=True)
        if ready:
            print(f"{label} - ready", flush=True)
        else:
            unavailable.append(label)
            print(f"{label} - could not be prepared. Continuing. See {log_path}", flush=True)
    if unavailable:
        print("Models to retry: " + ", ".join(unavailable), flush=True)
        print("CellMatchR can open with the models that are ready. "
              "Retry unavailable models in Step 3 under Additional Pretrained Model Downloads.", flush=True)


if __name__ == "__main__":
    main()
