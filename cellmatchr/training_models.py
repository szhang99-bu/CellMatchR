"""Training choices and an offline inventory of weights, independent of ML runtimes."""

from __future__ import annotations

import json
import os
from collections.abc import Collection
from pathlib import Path
from stat import S_ISREG
from zipfile import is_zipfile

from .file_paths import filesystem_path
from .config import (PREPROCESS_LABELS, channel_model_profile, per_channel_model_enabled,
                     segmentation_preprocessing_modes)
from . import microsam2
from .model_download import (MICROSAM_BASE_MODELS, MICROSAM_MODELS, STARDIST_MODEL,
                             cellpose_cache_dir)
from .slide_signal import is_brightfield


TRAINING_FAMILIES = {"microsam": "Micro-SAM", "cellpose": "Cellpose",
                     "stardist": "StarDist", "microsam2": "Micro-SAM2"}


def project_preprocessing(config: dict, channel) -> str:
    """Read the current Step 3 choice, including a channel-specific model."""
    channels = {part.strip() for part in str(config.get("seg_channels") or "").split(",")
                if part.strip()}
    profile = config
    if str(channel) in channels and per_channel_model_enabled(config, channels):
        profile = channel_model_profile(config, channel)
    sam2 = profile.get("seg_backend") == "microsam2"
    mode = profile.get("seg_microsam2_preprocess_mode" if sam2 else "seg_preprocess_mode")
    if mode in PREPROCESS_LABELS and (mode != "brightfield_invert" or is_brightfield(config)):
        return mode
    if sam2:
        return "native"
    if is_brightfield(config):
        return "brightfield_invert"
    return "local_bg_subtract"


def training_preprocessing(mode: str, backend: str, brightfield: bool) -> str:
    """Use only inputs the family can reproduce at segmentation time."""
    if mode in segmentation_preprocessing_modes(backend, brightfield):
        return mode
    return "brightfield_invert" if brightfield else "raw_percentile"


def training_input_choices(project_mode: str, backend: str, brightfield: bool,
                           saved_mode: str = "") -> dict[str, str]:
    """Step 6 choices in display order, keyed by the exact input used for training."""
    preferred = training_preprocessing(project_mode, backend, brightfield)
    modes = segmentation_preprocessing_modes(backend, brightfield)
    choices = {}
    for mode in dict.fromkeys([preferred, *modes]):
        if mode == "brightfield_invert":
            # Only offer inversion when it belongs to the project or saved weights.
            if mode == preferred:
                choices[mode] = "Project setting" if mode == project_mode else "Brightfield default"
            elif mode == saved_mode:
                choices[mode] = "Saved model setting"
            continue
        label = "Original RGB or grayscale" if mode == "native" and brightfield else PREPROCESS_LABELS[mode]
        if mode == project_mode:
            label += "  ·  Project setting"
        elif mode == saved_mode:
            label += "  ·  Saved model setting"
        choices[mode] = label
    return choices


def brightfield_input_note(choices: dict[str, str], selected: str = "") -> str:
    """Describe the actual model input without changing the displayed or measured pixels."""
    if "brightfield_invert" in choices and selected in ("", "brightfield_invert"):
        return (f"“{choices['brightfield_invert']}” automatically inverts the brightfield image so dark cells "
                "appear bright to the model. Original images and measurements stay unchanged.")
    return "No inversion is applied to this input."


def preset_recommendation(backend: str, brightfield: bool) -> str:
    """Identify a starting point within the selected family, without ranking models."""
    family = "Cellpose-SAM" if backend == "cellpose" else TRAINING_FAMILIES[backend]
    modality = "brightfield" if brightfield else "fluorescence / confocal"
    return f"★ Recommended start for {family} · {modality}"


def saved_input_note(saved_mode: str, available: Collection[str], selected: Collection[str]) -> str:
    """Explain a known preprocessing mismatch without silently switching the input."""
    if saved_mode not in PREPROCESS_LABELS or not selected or all(mode == saved_mode for mode in selected):
        return ""
    start = f"Starting weights used {PREPROCESS_LABELS[saved_mode].lower()}."
    if saved_mode not in available:
        return f"{start} This input is unavailable for this project and model family."
    return f"{start} Check preprocessing before training."


def schedule_note(backend: str, brightfield: bool) -> str:
    """Explain the scope of the pilot without implying transfer to another modality."""
    detail = {
        "microsam": "Micro-SAM exports the checkpoint selected by its validation metric.",
        "microsam2": "Micro-SAM2 runs in its own environment and selects weights by validation loss.",
        "cellpose": "Cellpose-SAM normalizes inputs internally. Match preprocessing when segmenting.",
        "stardist": "Experimental. Check for missed cells even when validation loss falls.",
    }[backend]
    if brightfield:
        return detail
    return detail + " Epoch limits come from a brightfield pilot. Verify on your own fluorescence images."


def training_models(backend: str) -> list[str]:
    """Return built-in starting weights, default first, for the supported trainers."""
    if backend == "microsam":
        # Tiny requires MobileSAM and is not supported by our checkpoint exporter.
        return [name for name in MICROSAM_MODELS if name.startswith(("vit_b", "vit_l", "vit_h"))]
    if backend == "microsam2":
        return list(microsam2.TRAINABLE_MODELS)
    if backend == "cellpose":
        return ["cpsam"]  # Legacy Cellpose models have an inference-only runtime.
    if backend == "stardist":
        return [STARDIST_MODEL]  # Training and prediction both use a single 2D channel.
    return []


def _cached_files(backend: str, name: str) -> list[Path]:
    if backend == "microsam":
        root = os.environ.get("MICROSAM_CACHEDIR")
        if not root:
            # Same location as pooch.os_cache without importing the downloader.
            from platformdirs import user_cache_dir
            root = user_cache_dir("micro_sam")
        cache = Path(root).expanduser() / "models"
        files = [cache / name]
        if name not in MICROSAM_BASE_MODELS:
            files.append(cache / f"{name}_decoder")
        return files
    if backend == "microsam2":
        cache = microsam2.model_cache_dir()
        return [cache / name, cache / f"{name}_decoder"]
    if backend == "cellpose":
        return [cellpose_cache_dir() / name]
    cache = Path(os.environ.get("KERAS_HOME") or Path.home() / ".keras")
    return [cache / "models" / "StarDist2D" / name / f"{name}.zip"]


def _nonempty_file(path: Path) -> bool | None:
    """Distinguish a missing file from an empty or invalid one with one stat."""
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    return S_ISREG(info.st_mode) and info.st_size > 0


def _local_status(backend: str, base: str) -> str:
    path = Path(filesystem_path(Path(base).expanduser()))
    if backend == "microsam2" and path.suffix.lower() != ".pt":
        return "Incompatible"
    if backend != "stardist":
        present = _nonempty_file(path)
        if present is None:
            return "Missing file"
        return "Local file" if present else "Incomplete"
    if not path.is_dir():
        return "Missing folder"
    # CSBDeep may silently start with random weights when the directory is empty.
    try:
        with (path / "config.json").open(encoding="utf-8") as stream:
            config = json.load(stream)
    except (FileNotFoundError, ValueError):
        return "Incomplete"
    if not isinstance(config, dict):
        return "Incomplete"
    if config.get("n_dim", 2) != 2 or config.get("n_channel_in", 1) != 1:
        return "Incompatible"
    if any(_nonempty_file(p) for p in path.iterdir() if p.suffix in (".h5", ".hdf5")):
        return "Local folder"
    return "Incomplete"


def model_status(backend: str, base: str) -> str:
    """Check file presence only. Full integrity checks belong to the model loader."""
    builtins = training_models(backend)
    if not builtins:
        return "Unsupported"
    name = base or builtins[0]
    try:
        if name not in builtins:
            return _local_status(backend, name)
        files = _cached_files(backend, name)
        states = [_nonempty_file(path) for path in files]
        if all(state is None for state in states):
            return "Not downloaded"
        if not all(states):
            return "Incomplete"
        if backend == "stardist" and not is_zipfile(files[0]):
            return "Incomplete"
        return "Downloaded"
    except (ImportError, OSError, RuntimeError, ValueError):
        return "Unavailable"
