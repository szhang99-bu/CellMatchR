#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
os="$(uname -s)"
if ! command -v conda >/dev/null 2>&1; then
    printf '%s\n' 'Conda was not found. Install or initialize Miniforge, then reopen Terminal.' >&2
    exit 1
fi

case "$os" in
    Darwin)
        if conda list --name cellmatchr --json >/dev/null 2>&1; then
            printf '%s\n' 'The cellmatchr environment already exists. Use the update instructions for an existing installation.'
            exit 0
        fi
        prefix_args=(--name cellmatchr)
        ;;
    Linux)
        env_dir="${CELLMATCHR_LINUX_ENV:-$repo_dir/../CellMatchR-linux-env}"
        if [[ -f "$env_dir/conda-meta/history" || -x "$env_dir/bin/python" ]]; then
            printf '%s\n' 'The CellMatchR environment already exists. Use the update instructions to refresh its packages.'
            bash "$repo_dir/scripts/install_linux_launcher.sh"
            exit 0
        fi
        prefix_args=(--prefix "$env_dir")
        export PIP_CONSTRAINT="$repo_dir/scripts/linux-pip-constraints.txt"
        ;;
    *)
        printf '%s\n' 'Use setup-windows.cmd for the Windows installer.' >&2
        exit 1
        ;;
esac

conda env create "${prefix_args[@]}" --file "$repo_dir/environment.yml"
if [[ "$os" == Linux ]]; then
    env_dir="$(cd -- "$env_dir" && pwd)"
    export LD_LIBRARY_PATH="$env_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export MICROSAM_CACHEDIR="${MICROSAM_CACHEDIR:-$env_dir/model-cache/micro-sam}"
    export CELLPOSE_LOCAL_MODELS_PATH="${CELLPOSE_LOCAL_MODELS_PATH:-$env_dir/model-cache/cellpose}"
fi

if ! conda run --no-capture-output "${prefix_args[@]}" python -u "$repo_dir/scripts/prepare_default_models.py"; then
    printf '%s\n' 'Model setup could not finish. You can retry missing models from Step 3 in CellMatchR.' >&2
fi

if [[ "$os" == Linux ]]; then
    bash "$repo_dir/scripts/install_linux_launcher.sh"
fi
printf '%s\n' 'Setup complete. Open the CellMatchR launcher.'
