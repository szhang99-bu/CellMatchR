"""Use the selected runtime to check or mark a CellMatchR installation."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cellmatchr.install_state import core_health_error, mark_installed, tidy_platform_launchers


if __name__ == "__main__":
    if sys.argv[1:] == ["--mark"]:
        mark_installed(finish_setup=True)
    elif sys.argv[1:] == ["--check"]:
        error = core_health_error()
        if error:
            print(error, file=sys.stderr)
            raise SystemExit(1)
    elif sys.argv[1:] == ["--tidy-launchers"]:
        try:
            tidy_platform_launchers(Path(__file__).resolve().parents[1])
        except (OSError, UnicodeError) as exc:
            print(f"Could not tidy the platform launchers: {exc}", file=sys.stderr)
    else:
        raise SystemExit("Usage: check_installation.py --check | --mark | --tidy-launchers")
