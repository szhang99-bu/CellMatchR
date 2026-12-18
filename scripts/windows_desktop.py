"""Optional Windows desktop launcher for a published CellMatchR checkout."""

import os
from pathlib import Path
import shutil
import subprocess
import sys


ORIGIN = "https://github.com/szhang99-bu/CellMatchR.git"
MANIFESTS = ("environment-windows.yml", "scripts/windows-stardist-requirements.txt",
             "scripts/linux-pip-constraints.txt")


def require_main(repo):
    # Keep this guard usable offline, even if Git is no longer on PATH.
    if (not (repo / "run-windows.cmd").is_file() or
            (repo / ".git" / "HEAD").read_text().strip() != "ref: refs/heads/main"):
        raise RuntimeError("The selected folder must be a CellMatchR clone on main.")


def in_use():
    try:
        import psutil
    except ImportError:
        # Older runtimes may lack the ability to check running workers.
        return True

    for process in psutil.process_iter(["name", "cmdline"]):
        if (process.info["name"] or "").lower() not in ("python.exe", "pythonw.exe"):
            continue
        for arg in process.info["cmdline"] or ():
            path = Path(arg)
            if (path.name.lower() == "run_cellmatchr.py" or
                    (path.parent.name.lower() == "cellmatchr" and path.suffix.lower() == ".py") or
                    arg.lower().startswith("cellmatchr.")):
                return True
    return False


def update(repo):
    """Only take published fast-forwards. Never switch branches or stash edits."""
    require_main(repo)
    git = shutil.which("git")
    if not git:
        return "Git unavailable. Using installed main."

    def run(*args, timeout=None):
        result = subprocess.run(
            [git, "-c", "credential.interactive=never", *args], cwd=repo,
            env=dict(os.environ, GIT_TERMINAL_PROMPT="0"), stdin=subprocess.DEVNULL,
            capture_output=True, check=True, timeout=timeout)
        return result.stdout.decode("utf-8", errors="replace").strip()

    try:
        if in_use():
            return "CellMatchR is open. Close all windows before updating."
        remote = run("remote", "get-url", "origin").lower().removesuffix(".git")
        if remote != ORIGIN.lower().removesuffix(".git"):
            return "Unrecognized origin. Skipping automatic updates."
        if run("status", "--porcelain", "--untracked-files=normal"):
            return "Local files or changes found. Skipping automatic updates."
        print("Checking GitHub for updates to CellMatchR main...", flush=True)
        run("fetch", "--no-tags", "--no-recurse-submodules", "origin",
            "refs/heads/main:refs/remotes/origin/main", timeout=8)
        revision = run("rev-parse", "--verify", "refs/remotes/origin/main")
        if revision == run("rev-parse", "HEAD"):
            return f"CellMatchR main is current ({revision[:7]})."
        run("merge-base", "--is-ancestor", "HEAD", revision)
        if run("diff", "--name-only", "HEAD", revision, "--", *MANIFESTS):
            return "Windows dependencies changed. Use the full upgrade steps in README.md."
        require_main(repo)
        if in_use() or run("status", "--porcelain", "--untracked-files=normal"):
            return "Checkout now in use or changed. Skipping automatic updates."
        run("merge", "--ff-only", "--no-autostash", revision)
        return f"Updated CellMatchR main to {revision[:7]}."
    except (OSError, subprocess.SubprocessError) as exc:
        return f"Could not update ({exc}). Using installed main."


def main(repo):
    try:
        print(update(repo), flush=True)
        require_main(repo)
        runtime = Path(sys.executable).parent.parent
        return subprocess.call(["cmd.exe", "/d", "/c", "run-windows.cmd"], cwd=repo,
                               env=dict(os.environ, CELLMATCHR_WINDOWS_RUNTIME=str(runtime)))
    except (RuntimeError, OSError) as exc:
        print(f"Cannot launch CellMatchR from {repo}. {exc}")
        if sys.stdin.isatty():
            input("Press Enter to close.")
        return 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
