"""Run a plugin's inference or other compute in an explicitly selected Python environment."""

import json
import os
from pathlib import Path
import subprocess
import tempfile


class WorkerCancelled(RuntimeError):
    """The caller cancelled a plugin worker."""


def _environment(python):
    prefix = python.parent.parent if python.parent.name.lower() in ("bin", "scripts") else python.parent
    env = {key: value for key, value in os.environ.items()
           if not key.upper().startswith(("PYTHON", "CONDA", "DYLD_", "QT_"))
           and key.upper() not in ("PATH", "LD_LIBRARY_PATH", "VIRTUAL_ENV", "CELLMATCHR_MANAGED_RUNTIME")}
    if os.name == "nt":
        windows = Path(env.get("SystemRoot", r"C:\Windows"))
        paths = [prefix, prefix / "Scripts", prefix / "Library" / "bin", windows / "System32", windows]
        env["PATH"] = os.pathsep.join(map(str, paths))
    else:
        env["PATH"] = os.pathsep.join((str(python.parent), os.defpath))
        if os.name == "posix" and (prefix / "lib").is_dir():
            env["LD_LIBRARY_PATH"] = str(prefix / "lib")
    return env


def run_worker(python, script, request, *, cancelled=lambda: False):
    """Run outside the GUI thread. Script receives a request and a response JSON path.

    Supply absolute paths in the request for large data. The child should write
    output files before its response and keep its own children short lived.
    """
    python = Path(python).absolute()
    script = Path(script).absolute()
    if not python.is_file() or not script.is_file() or script.suffix.lower() != ".py":
        raise ValueError("Select an existing worker Python and a .py entry script.")
    if not isinstance(request, dict):
        raise ValueError("The plugin worker request must be a JSON object.")
    if cancelled():
        raise WorkerCancelled("Plugin worker cancelled.")
    with tempfile.TemporaryDirectory(prefix="cellmatchr-worker-") as directory:
        job = Path(directory)
        input_path, output_path, log_path = (job / name for name in ("request.json", "response.json", "worker.log"))
        input_path.write_text(json.dumps(request, allow_nan=False), encoding="utf-8")
        with log_path.open("wb") as log:
            process = subprocess.Popen([str(python), "-I", "-u", str(script), str(input_path), str(output_path)],
                                       cwd=job, env=_environment(python), stdin=subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    if cancelled():
                        raise WorkerCancelled("Plugin worker cancelled.")
                    try:
                        process.wait(timeout=0.2)
                    except subprocess.TimeoutExpired:
                        pass
            finally:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        if cancelled():
            raise WorkerCancelled("Plugin worker cancelled.")
        if process.returncode:
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 4096))
                detail = log.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"Plugin worker exited with code {process.returncode}.\n{detail}")
        try:
            result = json.loads(output_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise RuntimeError("The plugin worker did not write a valid JSON response.") from error
        if not isinstance(result, dict):
            raise RuntimeError("The plugin worker response must be a JSON object.")
        return result
