"""
CellMatchr configuration management.
Config is stored as a flat JSON dict at ~/.cellmatchr/config.json.
"""

from __future__ import annotations

import json
import os
from pathlib import PurePosixPath, PureWindowsPath

if __package__:
    from .file_paths import filesystem_path, write_json_atomically
else:
    from file_paths import filesystem_path, write_json_atomically

CONFIG_PATH = os.path.expanduser("~/.cellmatchr/config.json")

PREPROCESS_LABELS = {
    "native": "Original values",
    "raw_percentile": "Percentile scaling",
    "local_bg_subtract": "Background subtraction",
    "local_bg_subtract_mild": "Mild background subtraction",
    "tile_clahe_mild": "Mild local contrast (CLAHE)",
    "tile_clahe": "Local contrast (CLAHE)",
    "brightfield_invert": "Inverted brightfield",
}


def segmentation_preprocessing_modes(backend, brightfield, variant="cpsam"):
    modes = list(PREPROCESS_LABELS)
    if backend != "microsam2" and not (backend == "cellpose" and variant == "cpsam"):
        modes.remove("native")
    if not brightfield:
        modes.remove("brightfield_invert")
    return modes


DEFAULT_CONFIG: dict = {
    # --- Project identity ---
    "project_name": "",
    "project_output_folder": "",   # single root folder for all outputs

    # --- Input ---
    "input_type": "czi",           # "czi" (CZI/LIF/ND2/OIB-OIF/TIF direct) | "vsi"
    "input_root_folder": "",       # where raw CZI/LIF/ND2/OIB-OIF/TIF files live
    "vsi_output_dir": "",          # Slide Scanner Converter output folder (vsi_converter.py)
    "slide_signal_type": "fluorescence",  # slide scanner: fluorescence | brightfield

    # --- Segmentation ---
    "seg_channels": "",
    "seg_backend": "microsam",          # "microsam" | "microsam2" | "cellpose" | "stardist"
    "seg_model_type": "vit_b_lm",       # Micro-SAM model (when backend == microsam)
    "seg_microsam2_model": "hvit_b_cells",
    "seg_microsam2_model_path": "",   # optional fine-tuned micro-SAM2 checkpoint
    "seg_microsam2_preprocess_mode": "native",
    "seg_custom_model_path": "",       # optional fine-tuned Micro-SAM checkpoint
    "seg_cellpose_model_path": "",     # optional fine-tuned Cellpose checkpoint
    "seg_cellpose_variant": "cpsam",   # cpsam | cyto2 | rat_nissl_v2
    "seg_stardist_model_path": "",     # optional fine-tuned StarDist model folder
    "seg_cellpose_diameter": 0.0,            # 0 = auto-estimate
    "seg_cellpose_flow_threshold": 0.4,
    "seg_cellpose_cellprob_threshold": 0.0,
    "seg_preprocess_mode": "local_bg_subtract",
    "seg_min_object_size": 0,
    "seg_max_object_size": 0,
    "seg_max_ratio": 0.0,
    "seg_raw_mean_min": 0.0,
    "seg_raw_mean_max": 0.0,
    "seg_dynamic_acceleration": False,
    "seg_acceleration_cpu_percent": "85",
    "seg_acceleration_ram_gib": "",
    "seg_acceleration_gpu_gib": "",
    "seg_tile_h": 2048,
    "seg_tile_w": 2048,
    "seg_halo_h": 256,
    "seg_halo_w": 256,
    "seg_qc_downsample": 4,
    "seg_test_run": False,
    "seg_dry_run": False,
    "seg_resume": False,                # skip files already segmented (resume after a crash)
    "seg_skip_subdirs": False,
    "seg_per_channel_filters_enabled": False,
    "seg_per_channel_filters": "{}",    # JSON: {channel_int: size/shape/intensity bounds}
    "seg_per_channel_models_enabled": False,
    "seg_per_channel_models": {},
    "seg_input_subfolder": "",          # launcher-internal: which converter output Steps 3/4/5 currently point at

    # --- Validation ---
    "val_enabled": False,
    "val_mask_pattern": "*_predict_original_ch2*.tif",
    "val_channel_names": "",   # comma-separated channel display names, e.g. "DAPI,GAD67,AAV Cre,NeuN"
    "val_channel_colors": "",  # comma-separated colors: Blue,Green,Red,Purple,Cyan,Yellow
    "val_main_folder": "",     # segmentation output folder the validator window was pointed at

    # --- Analysis ---
    "ana_enabled": True,
    "ana_measurements": None,
    "ana_measurement_output": False,   # true for the ROI measurement workflow
    "ana_imports": [],
    "ana_reviewed_only": False,
    "ana_region_mode": "auto",  # auto, roi (clip all measurements), whole
    "ana_iou_report": None,
    "ana_coloc_enabled": True,
    "ana_red_channel": "1",
    "ana_pv_channel": "3",
    "ana_iou_threshold": "0.35",
    "ana_roi_cell_rule": "centroid",
    "ana_roi_mask_folder": "",
    "ana_subfolder_name": "analysis_results",
    "ana_save_qc": True,
    "ana_microsam_output_root": "",   # segmentation output folder analysis.py reads from
    "apply_partial_validation": False,  # filter ARTIFACT ROIs even for channels not fully reviewed

    # --- Shared runtime path (written by the launcher just before each
    #     Segmentation/Validation/Analysis subprocess run) ---
    "output_root_folder": "",
}


SEGMENTATION_CHECKPOINT_KEYS = {
    "microsam": "seg_custom_model_path",
    "microsam2": "seg_microsam2_model_path",
    "cellpose": "seg_cellpose_model_path",
    "stardist": "seg_stardist_model_path",
}

MODEL_PROFILE_KEYS = {
    "microsam": ("seg_model_type", "seg_custom_model_path", "seg_preprocess_mode"),
    "microsam2": ("seg_microsam2_model", "seg_microsam2_model_path", "seg_microsam2_preprocess_mode"),
    "cellpose": ("seg_cellpose_variant", "seg_cellpose_model_path", "seg_preprocess_mode",
                 "seg_cellpose_diameter", "seg_cellpose_flow_threshold", "seg_cellpose_cellprob_threshold"),
    "stardist": ("seg_stardist_model_path", "seg_preprocess_mode"),
}

MODEL_CHECKPOINT_KEYS = {
    "microsam": ("seg_model_type", "seg_custom_model_path"),
    "microsam2": ("seg_microsam2_model", "seg_microsam2_model_path"),
    "cellpose": ("seg_cellpose_variant", "seg_cellpose_model_path"),
    "stardist": ("seg_stardist_model_path",),
}


def segmentation_model_profile(config):
    backend = config.get("seg_backend") or DEFAULT_CONFIG["seg_backend"]
    return {"seg_backend": backend, **{key: config.get(key, DEFAULT_CONFIG[key])
                                       for key in MODEL_PROFILE_KEYS[backend]}}


def per_channel_model_enabled(config, channels):
    return (bool(config.get("seg_per_channel_models_enabled")) and len(set(channels)) > 1
            and not (config.get("input_type") == "vsi" and config.get("slide_signal_type") == "brightfield"))


def channel_model_profile(config, channel):
    saved = config.get("seg_per_channel_models") or {}
    profile = saved.get(str(channel)) if isinstance(saved, dict) else None
    return segmentation_model_profile(profile or config)


def channel_model_groups(config):
    if not config.get("seg_per_channel_models_enabled"):
        return []
    channels = list(dict.fromkeys(int(part) for part in str(config.get("seg_channels") or "").split(",")
                                  if part.strip()))
    if not per_channel_model_enabled(config, channels):
        return []
    groups = {}
    for channel in channels:
        profile = channel_model_profile(config, channel)
        key = tuple(profile.items())
        groups.setdefault(key, []).append(channel)
    return [(channels, dict(profile)) for profile, channels in groups.items()]


def channel_model_passes(groups):
    """Collect channels that can use the same loaded model."""
    passes = {}
    for channels, profile in groups:
        backend = profile["seg_backend"]
        key = (backend, *(profile[field] for field in MODEL_CHECKPOINT_KEYS[backend]))
        passes.setdefault(key, {}).update((channel, profile) for channel in channels)
    return list(passes.values())


def recorded_channel_models(profiles):
    """Keep built-in SAM2 run identities readable across the introduction of custom weights."""
    return {str(channel): {key: value for key, value in profile.items()
                           if key != "seg_microsam2_model_path" or value}
            for channel, profile in profiles.items()}


def channel_model_run_identity(config, groups):
    channels = list(dict.fromkeys(int(part) for part in str(config["seg_channels"]).split(",") if part.strip()))
    return {"backend": "per_channel", "channels": channels,
            "channel_models": recorded_channel_models(
                {channel: profile for subset, profile in groups for channel in subset})}


PROJECT_CONFIG_FILE = "cellmatchr_project.json"


def project_tile_geometry(config: dict) -> tuple[tuple[int, int], tuple[int, int]]:
    """Read the segmentation tile size and per-edge halo in Y, X order."""
    keys = ("seg_tile_h", "seg_tile_w", "seg_halo_h", "seg_halo_w")
    try:
        height, width, halo_y, halo_x = (int(config.get(key, DEFAULT_CONFIG[key]))
                                       for key in keys)
    except (TypeError, ValueError) as exc:
        raise ValueError("Tile and halo dimensions in Step 3 must be whole pixels") from exc
    if min(height, width) <= 0 or min(halo_y, halo_x) < 0:
        raise ValueError("In Step 3, use positive tile dimensions and a non-negative halo")
    return (height, width), (halo_y, halo_x)


def load_config() -> dict:
    cfg = DEFAULT_CONFIG.copy()
    if os.path.exists(CONFIG_PATH):
        try:
            with open(CONFIG_PATH) as f:
                saved = json.load(f)
            cfg.update(saved)
        except Exception as e:
            print(f"[config] Warning: could not load {CONFIG_PATH}: {e}")
    return cfg


def save_config(cfg: dict) -> None:
    os.makedirs(os.path.dirname(CONFIG_PATH), exist_ok=True)
    with open(CONFIG_PATH, "w") as f:
        json.dump(cfg, f, indent=2)


def save_project_config(cfg: dict) -> None:
    """Save config into the project output folder for later re-opening."""
    folder = cfg.get("project_output_folder", "").strip()
    if not folder:
        return
    try:
        os.makedirs(filesystem_path(folder), exist_ok=True)
        write_json_atomically(os.path.join(folder, PROJECT_CONFIG_FILE), cfg)
    except Exception as e:
        print(f"[config] Warning: could not save project config: {e}")


def load_project_config(folder: str) -> dict | None:
    """Load config from a project folder. Returns None if not found."""
    path = os.path.join(folder, PROJECT_CONFIG_FILE)
    if not os.path.exists(path):
        return None
    try:
        cfg = DEFAULT_CONFIG.copy()
        with open(path) as f:
            saved = json.load(f)
        cfg.update(saved)
        folder = os.path.abspath(folder)
        old_root = str(saved.get("project_output_folder") or "").strip()
        path_type = PureWindowsPath if PureWindowsPath(old_root).drive else PurePosixPath
        old_project = path_type(old_root)
        for key in ("input_root_folder", "vsi_output_dir", "ana_roi_mask_folder"):
            value = cfg.get(key)
            if not isinstance(value, str) or not value.strip():
                continue
            try:
                saved_path = path_type(value.strip())
                if saved_path.is_absolute() and old_project.is_absolute():
                    relative = saved_path.relative_to(old_project)
                    if ".." not in relative.parts:
                        cfg[key] = os.path.join(folder, *relative.parts)
            except ValueError:
                continue  # External data and manually selected folders keep their paths.
        cfg["project_output_folder"] = folder
        return cfg
    except Exception as e:
        print(f"[config] Warning: could not load project config from {path}: {e}")
        return None
