#!/usr/bin/env bash
set -euo pipefail
trap 'exit 130' INT

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --update ) ]]; then
    printf '%s\n' 'Usage: bash scripts/setup_unix.sh [--update]' >&2
    exit 2
fi

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
os="$(uname -s)"
if ! command -v conda >/dev/null 2>&1; then
    printf '%s\n' 'Conda was not found. Install or initialize Miniforge, then reopen Terminal.' >&2
    exit 1
fi

case "$os" in
    Darwin)
        runtime_file="$repo_dir/.cellmatchr-runtime-macos"
        requested="${CELLMATCHR_MACOS_ENV:-}"
        ;;
    Linux)
        runtime_file="$repo_dir/.cellmatchr-runtime-linux"
        requested="${CELLMATCHR_LINUX_ENV:-}"
        conda_base="$(conda info --base)"
        # pip splits PIP_CONSTRAINT on whitespace. Encode the path as a file URI.
        PIP_CONSTRAINT="$("$conda_base/bin/python" -c 'from pathlib import Path; import sys; print(Path(sys.argv[1]).resolve().as_uri())' \
            "$repo_dir/scripts/linux-pip-constraints.txt")"
        export PIP_CONSTRAINT
        ;;
    *)
        printf '%s\n' 'Use setup-windows.cmd for the Windows installer.' >&2
        exit 1
        ;;
esac

env_dir="$requested"
if [[ -z "$env_dir" && -s "$runtime_file" ]]; then
    IFS= read -r saved_runtime < "$runtime_file" || true
    if [[ -x "$saved_runtime/bin/python" || -f "$saved_runtime.cellmatchr-installing" ]]; then
        env_dir="$saved_runtime"
    fi
fi
if [[ -z "$env_dir" ]]; then
    if [[ "$os" == Linux ]]; then
        env_dir="$repo_dir/../CellMatchR-linux-env"
    else
        # Follow Conda's configured env directories, including custom envs_dirs.
        conda_base="$(conda info --base)"
        env_dir="$(conda info --json | "$conda_base/bin/python" -c '
import json
import os
from pathlib import Path
import sys

roots = [Path(path) for path in json.load(sys.stdin)["envs_dirs"]]
prefixes = [root / "cellmatchr" for root in roots]
existing = next((p for p in prefixes if (p / "conda-meta" / "history").is_file()
                 or (p / "bin" / "python").is_file()
                 or Path(str(p) + ".cellmatchr-installing").is_file()), None)

def writable_location(prefix):
    parent = next(parent for parent in prefix.parents if parent.exists())
    return parent.is_dir() and os.access(parent, os.W_OK | os.X_OK)

print(existing or next((p for p in prefixes if writable_location(p)), prefixes[0]))
')"
    fi
fi

mkdir -p -- "$(dirname -- "$env_dir")"
env_dir="$(cd -- "$(dirname -- "$env_dir")" && pwd -P)/$(basename -- "$env_dir")"
python="$env_dir/bin/python"
installing="$env_dir.cellmatchr-installing"
complete="$env_dir.cellmatchr-installed.json"

if [[ "$os" == Linux ]]; then
    export LD_LIBRARY_PATH="$env_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export MICROSAM_CACHEDIR="${MICROSAM_CACHEDIR:-$env_dir/model-cache/micro-sam}"
    export CELLPOSE_LOCAL_MODELS_PATH="${CELLPOSE_LOCAL_MODELS_PATH:-$env_dir/model-cache/cellpose}"
fi

save_launcher() {
    local pending
    if pending="$(mktemp "$runtime_file.XXXXXX")"; then
        if ! { printf '%s\n' "$env_dir" > "$pending" && mv -f -- "$pending" "$runtime_file"; }; then
            rm -f -- "$pending"
            printf '%s\n' 'Could not save the environment path for the desktop launcher.' >&2
        fi
    else
        printf '%s\n' 'Could not save the environment path for the desktop launcher.' >&2
    fi
    if [[ "$os" == Linux ]]; then
        bash "$repo_dir/scripts/install_linux_launcher.sh"
    fi
}

check_environment() {
    printf '%s\n' 'Checking core Python packages.'
    "$python" "$repo_dir/scripts/check_installation.py" --check
}

if [[ "${1:-}" == --update ]]; then
    if [[ ! -f "$env_dir/conda-meta/history" ]]; then
        printf 'No existing Conda environment at %s. Run setup without --update first.\n' "$env_dir" >&2
        exit 1
    fi
    printf '%s\n' 'Core Python environment. Resolving and downloading updated packages.'
    conda env update --prefix "$env_dir" --file "$repo_dir/environment.yml" --prune
    check_environment
    save_launcher
    "$python" "$repo_dir/scripts/check_installation.py" --tidy-launchers
    printf '%s\n' 'Update complete. Open the CellMatchR launcher.'
    exit 0
fi

if [[ -x "$python" && ! -f "$installing" ]]; then
    if [[ -s "$complete" ]] || check_environment; then
        save_launcher
        if [[ ! -s "$complete" ]]; then
            "$python" "$repo_dir/scripts/check_installation.py" --mark ||
                printf '%s\n' 'Could not save the completion marker for this existing environment.' >&2
        fi
        "$python" "$repo_dir/scripts/check_installation.py" --tidy-launchers
        printf '%s\n' 'The CellMatchR environment already exists. Use the update instructions to refresh its packages.'
        exit 0
    fi
fi

# Keep state beside the prefix so an interrupted Conda create can be retried.
: > "$installing"
if [[ ! -x "$python" ]] || ! check_environment; then
    printf '%s\n' 'Core Python environment. Resolving packages, then downloading and extracting them.'
    if [[ -f "$env_dir/conda-meta/history" || -x "$python" ]]; then
        conda env update --prefix "$env_dir" --file "$repo_dir/environment.yml"
    else
        conda env create --prefix "$env_dir" --file "$repo_dir/environment.yml"
    fi
    check_environment
fi
save_launcher

printf '\n%s\n' 'Core setup is ready. Preparing the optional microscopy models and their runtimes.'
model_exit=0
conda run --no-capture-output --prefix "$env_dir" python -u "$repo_dir/scripts/prepare_default_models.py" || model_exit=$?
if [[ "$model_exit" == 130 ]]; then
    exit 130
fi
if [[ "$model_exit" != 0 ]]; then
    printf '%s\n' 'Model setup could not finish. You can retry missing models from Step 3 in CellMatchR.' >&2
fi
"$python" "$repo_dir/scripts/check_installation.py" --mark
"$python" "$repo_dir/scripts/check_installation.py" --tidy-launchers
printf '%s\n' 'Setup complete. Open the CellMatchR launcher.'
