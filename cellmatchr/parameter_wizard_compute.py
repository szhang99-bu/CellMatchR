"""
parameter_wizard_compute.py
============================
Stage 1 (headless) of the Parameter Wizard: runs UNFILTERED segmentation
on an expanded model comparison patch, or on the first sample when there
is no comparison, for every channel configured in Step 3, and writes
the raw channel image + raw label mask for each to disk, plus a manifest
describing what was produced.

This file deliberately has NO napari/Qt import anywhere. Combining the
segmentation stack (torch, cv2, micro_sam) with a live napari window in
one process crashes the interpreter on macOS here -- the same reason
segmentation.py (headless) and roi_editor.py (napari-only, no torch/cv2)
are already two separate scripts in this codebase rather than one. Stage
2 (parameter_wizard.py) is the napari display -- it only ever reads the
files this script writes, and never imports this module or cv2/torch/
micro_sam.

Launched by the CellMatchR launcher (Step 3 -> "Parameter Wizard"), which
runs this script first and parameter_wizard.py second. Can also be run
standalone:

    python parameter_wizard_compute.py --config ~/.cellmatchr/config.json --out-dir /path/to/scratch
"""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

# Standalone-subprocess bootstrap -- see parameter_wizard.py for why.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import tifffile

from cellmatchr import segmentation as seg
from cellmatchr.config import DEFAULT_CONFIG, channel_model_groups
from cellmatchr.file_paths import filesystem_path, read_tiff, write_json_atomically
from cellmatchr.microsam2 import DEFAULT_MODEL as MICROSAM2_DEFAULT_MODEL, MicroSam2
from cellmatchr.model_wizard_compute import calibration_box, file_identity, patch_pixels, prediction_sources, source_pixels


def _load_cfg(path: str) -> dict:
    cfg = DEFAULT_CONFIG.copy()
    if os.path.exists(path):
        try:
            with open(path) as f:
                cfg.update(json.load(f))
        except Exception as exc:
            print(f"[parameter_wizard_compute] [WARNING] Could not read {path}: {exc}")
    return cfg


def _iter_samples(cfg: dict):
    """Use the same file and confocal scene discovery as segmentation."""
    root = cfg.get("input_root_folder", "").strip()
    files = seg.find_input_files(root)
    for fp in files:
        fb = os.path.splitext(os.path.basename(fp))[0]
        if fp.lower().endswith(".lif"):
            try:
                scenes = seg.lif_scenes_to_process(fp)
            except Exception as exc:
                print(f"[parameter_wizard_compute] Could not read '{fb}': {exc} -- trying next file.")
                continue
            for scene, _ in scenes:
                yield fp, scene, fb
        else:
            yield fp, None, fb


def _find_first_sample(cfg: dict):
    return next(_iter_samples(cfg), (None, None, None))


def _find_missing_channels(cfg, first_source, missing, out_dir, split_paths):
    samples = {}
    for index, (path, scene, name) in enumerate(_iter_samples(cfg), 1):
        if (path, scene) == first_source:
            continue
        with TemporaryDirectory(prefix="cellmatchr-calibration-") as scratch:
            try:
                sources = prediction_sources(path, scene, Path(scratch), False)
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"[parameter_wizard_compute] Could not read '{name}': {exc}")
                continue
            for channel in sorted(missing.intersection(sources)):
                pixels = source_pixels(sources[channel])
                seg._save_split_tiff(pixels, channel, out_dir, f"sample{index}_{name}", split_paths)
                samples[channel] = f"{name} (scene {scene + 1})" if scene is not None else name
        missing.difference_update(samples)
        if not missing:
            break
    return samples


def _setup_backend(cfg: dict, resources):
    import torch
    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"
    print(f"[parameter_wizard_compute] Using device: {device}")

    if cfg.get("seg_backend") == "microsam2":
        model = (str(cfg.get("seg_microsam2_model_path") or "").strip()
                 or cfg.get("seg_microsam2_model") or MICROSAM2_DEFAULT_MODEL)
        return None, None, None, None, resources.enter_context(MicroSam2(model, device))

    if cfg.get("seg_backend") == "cellpose":
        from cellpose import models as cp_models
        variant = str(cfg.get("seg_cellpose_variant") or "cpsam")
        checkpoint = str(cfg.get("seg_cellpose_model_path") or "").strip()
        if variant != "cpsam" and checkpoint:
            raise ValueError("Choose either a legacy Cellpose model or a custom "
                             "Cellpose-SAM checkpoint in Step 3")
        if variant != "cpsam" and not checkpoint:
            checkpoint = os.environ.get("CELLMATCHR_LEGACY_CELLPOSE_MODEL_PATH", "")
            if not os.path.isfile(checkpoint):
                raise RuntimeError("The selected legacy Cellpose model is not prepared "
                                   "for the Parameter Wizard. Start from the CellMatchR app.")
        print(f"[parameter_wizard_compute] Backend: Cellpose {variant}")
        return (None, None, cp_models.CellposeModel(
            gpu=(device != "cpu"), pretrained_model=checkpoint or "cpsam"), None, None)

    if cfg.get("seg_backend") == "stardist":
        from cellmatchr.stardist_runtime import StarDistRuntime

        checkpoint = str(cfg.get("seg_stardist_model_path") or "").strip()
        return None, None, None, resources.enter_context(StarDistRuntime(checkpoint)), None

    model_type = cfg.get("seg_model_type") or DEFAULT_CONFIG["seg_model_type"]
    print(f"[parameter_wizard_compute] Backend: Micro-SAM (model {model_type})")
    checkpoint = str(cfg.get("seg_custom_model_path") or "").strip() or None
    predictor, segmenter = seg.load_microsam_model(model_type, device, checkpoint)
    return predictor, segmenter, None, None, None


def _prepare_calibration_patch(image_path, scene, base_name, out_dir, channels, comparison, reused,
                               brightfield, native_color):
    selected = comparison["channel"]
    original = tuple(comparison["box"])
    split_paths = {}
    source_rgb = native_brightfield = None
    with TemporaryDirectory(prefix="cellmatchr-calibration-") as scratch:
        sources = prediction_sources(image_path, scene, Path(scratch), brightfield)
        selected_pixels = source_pixels(sources[selected])
        height, width = selected_pixels.shape[:2]
        source_dtype = selected_pixels.dtype
        # Release the mapped file before TemporaryDirectory removes it on Windows.
        del selected_pixels
        box = calibration_box(original, width, height)
        if box != original:
            reused.clear()
        elif selected in reused and (source_dtype.kind != "u" or source_dtype.itemsize > 2):
            try:
                with tifffile.TiffFile(filesystem_path(reused[selected]["raw"])) as cached:
                    if cached.series[0].dtype == np.uint16:
                        reused.clear()
            except (OSError, ValueError, KeyError, IndexError):
                reused.clear()
        left, top, right, bottom = box
        print(f"[parameter_wizard_compute] Calibration area: {right - left} × {bottom - top} pixels "
              f"around the model comparison, at ({left}, {top}).")
        for channel in channels:
            if channel in reused or channel not in sources:
                continue
            pixels = patch_pixels(sources[channel], box)
            source_dtype = pixels.dtype
            if brightfield:
                if pixels.ndim == 3:
                    source_rgb = str(Path(out_dir) / f"{base_name}_calibration_rgb.tif")
                    tifffile.imwrite(source_rgb, pixels, photometric="rgb")
                if native_color:
                    native_brightfield = pixels
                pixels = seg._brightfield_gray(pixels, "YXS")
            seg._save_split_tiff(pixels, channel, out_dir, base_name, split_paths,
                                 source_dtype=source_dtype)
    return split_paths, source_rgb, native_brightfield


def main() -> None:
    with ExitStack() as resources:
        _run(resources)


def _calibrate_channel_model_groups(args, cfg, groups):
    from cellmatchr.legacy_cellpose import segmentation_command

    target = Path(args.out_dir)
    target.mkdir(parents=True, exist_ok=True)
    manifest = None
    with TemporaryDirectory(prefix="cellmatchr-calibration-models-") as scratch:
        for index, (channels, profile) in enumerate(groups, 1):
            channel_list = ",".join(map(str, channels))
            print(f"[MODEL] Calibrating channels {channel_list} with {profile['seg_backend']}.", flush=True)
            job = {**cfg, **profile, "seg_channels": channel_list, "seg_per_channel_models_enabled": False}
            config_path = str(Path(scratch) / f"group-{index}.json")
            write_json_atomically(config_path, job)
            group_output = target / f"model-group-{index}"
            command, env = segmentation_command(__file__, config_path, job)
            args_for_group = ["--out-dir", str(group_output)]
            if args.reuse_manifest:
                args_for_group += ["--reuse-manifest", args.reuse_manifest]
            completed = subprocess.run(command + args_for_group, env=dict(env, PYTHONUNBUFFERED="1"))
            if completed.returncode:
                raise SystemExit(completed.returncode)
            entries = json.loads((group_output / "parameter_wizard_manifest.json").read_text(encoding="utf-8"))
            if manifest is None:
                manifest = entries
            else:
                manifest["channels"].extend(entries["channels"])
    order = {int(channel): index for index, channel in enumerate(cfg["seg_channels"].split(",")) if channel.strip()}
    manifest["channels"].sort(key=lambda item: order[item["channel"]])
    write_json_atomically(target / "parameter_wizard_manifest.json", manifest)


def _run(resources):
    parser = argparse.ArgumentParser(description="CellMatchR Parameter Wizard -- compute stage")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--reuse-manifest", help="Use a saved model comparison to locate the calibration area.")
    args = parser.parse_args()

    cfg = _load_cfg(args.config)
    groups = channel_model_groups(cfg)
    if groups:
        _calibrate_channel_model_groups(args, cfg, groups)
        return
    seg.SKIP_SUBDIRS = bool(cfg.get("seg_skip_subdirs"))
    channels = list(dict.fromkeys(
        int(x) for x in str(cfg.get("seg_channels", "")).split(",") if x.strip()))
    if not channels:
        print("[ERROR] No channels configured. Set 'Channels to predict' in Step 3 first.")
        sys.exit(1)

    reused = {}
    comparison = None
    if args.reuse_manifest:
        with open(args.reuse_manifest, encoding="utf-8") as source:
            saved = json.load(source)
        comparison = saved.get("comparison")
        for entry in saved["channels"]:
            if all(entry.get(key) and os.path.isfile(entry[key]) for key in ("raw", "labels")):
                reused[entry["channel"]] = entry

    image_path, lif_scene, base_name = _find_first_sample(cfg)
    if image_path is None:
        print("[ERROR] No usable input image found. Check the input folder in Step 2.")
        sys.exit(1)
    print(f"[parameter_wizard_compute] First sample: '{base_name}'  ({image_path})")
    print(f"[parameter_wizard_compute] Channels to calibrate: {channels}")

    os.makedirs(args.out_dir, exist_ok=True)
    brightfield = (cfg.get("input_type") == "vsi"
                   and cfg.get("slide_signal_type") == "brightfield")
    backend = cfg.get("seg_backend")
    native_color = ((backend == "microsam2" and cfg.get("seg_microsam2_preprocess_mode") == "native")
                    or (backend == "cellpose" and cfg.get("seg_preprocess_mode") == "native"))
    if comparison and (comparison["scene"] != lif_scene or
                       tuple(comparison["source"]) != file_identity(image_path)):
        print("[parameter_wizard_compute] The input changed since the model comparison. "
              "Using the first image for calibration.")
        comparison = None
        reused.clear()
    print("[parameter_wizard_compute] Preparing channels for calibration...")
    if comparison:
        split_paths, source_rgb, native_brightfield = _prepare_calibration_patch(
            image_path, lif_scene, base_name, args.out_dir, channels, comparison, reused,
            brightfield, native_color)
    else:
        split_paths, native_brightfield = seg.prepare_prediction_channels(
            image_path, args.out_dir, base_name, lif_scene=lif_scene,
            brightfield=brightfield, native_color=native_color)
        source_rgb = image_path if brightfield else None
    missing = set(channels) - split_paths.keys() - reused.keys()
    channel_samples = _find_missing_channels(
        cfg, (image_path, lif_scene), missing, args.out_dir, split_paths
    ) if missing and not brightfield else {}
    if any(ch in split_paths and ch not in reused for ch in channels):
        predictor, segmenter, cellpose_model, stardist_model, microsam2_model = _setup_backend(
            cfg, resources)

    # Match the configured tiling/preprocessing exactly, and disable every
    # post-filter (size/ratio/intensity) so the user sees every object the
    # backend detects and can decide where to draw the line themselves.
    # Match production tile behavior. Brightfield runs process every tile
    # because the fluorescence-style empty-tile rule would miss dark cells.
    seg.PREPROCESS_MODE = cfg.get("seg_preprocess_mode", "local_bg_subtract")
    seg.MICROSAM2_PREPROCESS_MODE = cfg.get("seg_microsam2_preprocess_mode") or "native"
    seg.SLIDE_SIGNAL_TYPE = "brightfield" if brightfield else "fluorescence"
    seg.SEG_BACKEND = str(cfg.get("seg_backend") or "microsam")
    seg.CELLPOSE_VARIANT = str(cfg.get("seg_cellpose_variant") or "cpsam")
    seg.CELLPOSE_DIAMETER = float(cfg.get("seg_cellpose_diameter", 0) or 0)
    seg.CELLPOSE_FLOW_THRESHOLD = float(cfg.get("seg_cellpose_flow_threshold", 0.4))
    seg.CELLPOSE_CELLPROB_THRESHOLD = float(cfg.get("seg_cellpose_cellprob_threshold", 0.0))
    microsam_generate_kwargs = {}
    if seg.SEG_BACKEND == "microsam" and cfg.get("seg_custom_model_path"):
        from cellmatchr.retraining import registered_microsam_foreground_threshold
        tested_threshold = registered_microsam_foreground_threshold(
            str(cfg["seg_custom_model_path"]),
            str(cfg.get("project_output_folder") or ""))
        if tested_threshold is not None:
            microsam_generate_kwargs["foreground_threshold"] = tested_threshold
            print(f"[parameter_wizard_compute] Micro-SAM tested foreground threshold: {tested_threshold:g}")
    seg.TILE_SHAPE_2D = (int(cfg.get("seg_tile_h", 2048)), int(cfg.get("seg_tile_w", 2048)))
    seg.HALO_2D = (int(cfg.get("seg_halo_h", 256)), int(cfg.get("seg_halo_w", 256)))
    seg.MIN_OBJECT_SIZE = 0
    seg.MAX_OBJECT_SIZE = 0
    seg.MAX_MAJOR_MINOR_RATIO = 0
    seg.RAW_MEAN_MIN = 0
    seg.RAW_MEAN_MAX = 0

    manifest = {"base_name": base_name, "channels": [],
                "slide_signal_type": seg.SLIDE_SIGNAL_TYPE}
    for ch in channels:
        if ch in reused:
            print(f"[parameter_wizard_compute] Channel {ch}: using the model comparison patch.")
            manifest["channels"].append(reused[ch])
            continue
        tiff_path = split_paths.get(ch)
        if tiff_path is None:
            print(f"[parameter_wizard_compute] Channel {ch} was not found in any usable input sample.")
            manifest["channels"].append(
                {"channel": ch, "raw": None, "labels": None, "n_objects": 0})
            continue

        print(f"[parameter_wizard_compute] Channel {ch}: running unfiltered segmentation "
              "(this can take a while)...")
        image = read_tiff(tiff_path)
        labels = seg.segment_by_tiling(
            predictor, segmenter, image,
            seg.TILE_SHAPE_2D, seg.HALO_2D, seg.NDIM,
            debug_folder=None, cellpose_model=cellpose_model,
            stardist_model=stardist_model,
            microsam2_model=microsam2_model,
            native_brightfield=native_brightfield,
            min_size=0,
            **microsam_generate_kwargs,
        )
        n_objects = int(len(np.unique(labels[labels > 0])))
        print(f"[parameter_wizard_compute] Channel {ch}: {n_objects} unfiltered object(s) detected.")

        labels_path = os.path.join(args.out_dir, f"{base_name}_ch{ch}_unfiltered_labels.tif")
        seg.save_segmentation_tiff(labels_path, labels)

        manifest["channels"].append({
            "channel": ch, "raw": tiff_path, "labels": labels_path, "n_objects": n_objects,
            "source_rgb": source_rgb,
            "sample": channel_samples.get(ch, base_name),
        })
        seg._free_memory()

    manifest_path = os.path.join(args.out_dir, "parameter_wizard_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[parameter_wizard_compute] Wrote manifest: {manifest_path}")
    print("[parameter_wizard_compute] Done.")


if __name__ == "__main__":
    main()
