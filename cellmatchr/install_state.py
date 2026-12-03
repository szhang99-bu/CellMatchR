"""First-install bookkeeping shared by setup and the application launcher."""

import importlib.util
import os
from pathlib import Path
import stat
import subprocess
import sys

from .file_paths import write_json_atomically


HEALTH_TIMEOUT = 8
CORE_MODULES = ("tkinter", "numpy", "tifffile", "cv2", "torch", "qtpy")
WINDOWS_LAUNCHERS = ("setup-windows.cmd", "run-windows.cmd", "Launch CellMatchR (Windows).lnk")
MACOS_LAUNCHERS = ("CellMatchR (macOS 26 and earlier).app", "CellMatchR (macOS 27+).app")
LINUX_LAUNCHERS = ("run-linux.sh",)


def installation_markers(prefix=None):
    prefix = Path(sys.prefix if prefix is None else prefix)
    return (prefix.with_name(prefix.name + ".cellmatchr-installing"),
            prefix.with_name(prefix.name + ".cellmatchr-installed.json"))


def core_health_error():
    """Verify core imports without loading any checkpoints or starting a GUI."""
    command = "import " + ", ".join(CORE_MODULES)
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-c", command],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            text=True, errors="replace", timeout=HEALTH_TIMEOUT,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except subprocess.TimeoutExpired:
        return f"The core environment check did not finish within {HEALTH_TIMEOUT} seconds."
    except OSError as exc:
        return str(exc)
    if result.returncode:
        return next((line for line in reversed(result.stderr.splitlines()) if line.strip()),
                    f"The core environment check exited with code {result.returncode}.")
    missing = [module for module in ("micro_sam", "cellpose") if importlib.util.find_spec(module) is None]
    return f"Missing required package(s): {', '.join(missing)}." if missing else ""


def mark_installed(*, finish_setup=False):
    installing, complete = installation_markers()
    write_json_atomically(complete, {"version": 1, "core_ready": True})
    if finish_setup:
        installing.unlink(missing_ok=True)


def _hide_on_windows(path):
    import ctypes

    kernel = ctypes.windll.kernel32
    attrs = kernel.GetFileAttributesW(str(path))
    if attrs == -1 or not kernel.SetFileAttributesW(str(path), attrs | 2):
        raise ctypes.WinError()


def tidy_platform_launchers(repo, platform=None):
    """Hide other systems' launchers without moving or replacing tracked files."""
    platform = sys.platform if platform is None else platform
    if platform == "win32":
        # The Windows Hidden attribute on regular files can make editors'
        # attempts to overwrite them fail. Hide only the foreign app bundles.
        names = MACOS_LAUNCHERS
    elif platform == "darwin":
        names = WINDOWS_LAUNCHERS + LINUX_LAUNCHERS
    elif platform.startswith("linux"):
        names = WINDOWS_LAUNCHERS + MACOS_LAUNCHERS
    else:
        return

    paths = [repo / name for name in names if (repo / name).exists() and not (repo / name).is_symlink()]
    if not paths:
        return
    if platform == "win32":
        for path in paths:
            _hide_on_windows(path)
    elif platform == "darwin":
        for path in paths:
            os.chflags(path, path.stat().st_flags | stat.UF_HIDDEN)
    else:
        hidden = repo / ".hidden"
        if hidden.is_symlink():
            raise OSError(f"Unexpected symbolic link at {hidden}")
        if (repo / ".git").exists():
            try:
                tracked = subprocess.run(
                    ["git", "ls-files", "--", ".hidden"], cwd=repo,
                    capture_output=True, text=True, timeout=5,
                )
            except (OSError, subprocess.SubprocessError):
                return
            if tracked.returncode or tracked.stdout.strip():
                return
        contents = hidden.read_text(encoding="utf-8") if hidden.exists() else ""
        existing = set(contents.splitlines())
        additions = [path.name for path in paths if path.name not in existing]
        if additions:
            with hidden.open("a", encoding="utf-8") as stream:
                if contents and not contents.endswith("\n"):
                    stream.write("\n")
                stream.writelines(name + "\n" for name in additions)
