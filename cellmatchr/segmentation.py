import os
import sys
import gc
import json
from contextlib import ExitStack
from uuid import uuid4

# Prompt-grid SAM models use torchvision NMS, which can fall back to CPU
# while the encoder still runs on Apple Silicon's GPU.
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch
from czifile import CziFile
import numpy as np
import tifffile
from tifffile import imwrite
from tqdm import tqdm
import cv2
from PIL import Image

import micro_sam
import micro_sam.automatic_segmentation
import pandas as pd
from skimage.measure import regionprops_table
from skimage.segmentation import find_boundaries

if __package__:
    from .file_paths import filesystem_path, read_tiff, write_json_atomically
else:
    from file_paths import filesystem_path, read_tiff, write_json_atomically
    # The launcher starts this file directly, so make its sibling package
    # available for the training-model registry used during prediction.
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cellmatchr.microsam2 import DEFAULT_MODEL as MICROSAM2_DEFAULT_MODEL
from cellmatchr.microsam2 import DISPLAY_NAME as MICROSAM2_DISPLAY, MicroSam2, preprocessing_name
from cellmatchr.file_paths import is_appledouble_sidecar, prediction_channel, scan_image_files
from cellmatchr.config import project_tile_geometry, recorded_channel_models
from cellmatchr.segmentation_acceleration import (
    AccelerationLimits, AdaptiveTileWorkers, ResourceMonitor, torch_device,
)
from cellmatchr.channel_checks import (
    ACQUISITION_NOTE, PROMPT_PREFIX, channel_summary, classify_channels, inspect_channels,
    read_channel_report, sample_label, tiff_axes_index, write_channel_report,
)
from cellmatchr.segmentation_checkpoints import (
    prediction_is_current, prediction_mask_path, record_prediction, recover_prediction,
    verify_written_prediction,
)
from cellmatchr.segmentation_runs import (
    check_run_settings, prediction_settings, save_run_settings, saved_run_settings, segmentation_run_lock,
)


def _save_png(path, image):
    Image.fromarray(image).save(filesystem_path(path), format="PNG")


def _free_memory():
    """Release Python/torch memory between tiles, channels and files.

    Without this the process steadily accumulates RAM (and Apple-GPU/MPS) memory
    across a batch and macOS eventually kills it with SIGKILL (exit code -9).
    """
    try:
        gc.collect()
    except Exception:
        pass
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass


# =============================================================================
# USER SETTINGS
# =============================================================================

ROOT_INPUT_FOLDER = "/run/user/1000/gvfs/smb-share:server=rstore.it.tufts.edu,share=tusm_bygravelab01$/Confocal data archive/Matt/20260413 RO ENS Trim 2Male"
MAIN_OUTPUT_FOLDER = "/run/user/1000/gvfs/smb-share:server=rstore.it.tufts.edu,share=tusm_bygravelab01$/Confocal data archive/Matt/Micro_SAM/ENS_Trim_BG_Deletion_2"
PROJECT_OUTPUT_FOLDER = ""
INPUT_TYPE = "czi"  # input routing metadata only; image processing is unchanged

DRY_RUN = False
TEST_RUN = False
SKIP_SUBDIRS = False
ACCELERATION_LIMITS = None

# If TEST_RUN = True, only the first file is processed.
# Debug PNGs are saved only when TEST_RUN=True and SAVE_DEBUG_IMAGES=True.

# For slide scanner images:
# 0: DAPI-405, 1: Red-567, 2: Green-488, 3: FarRed-647
CHANNELS_TO_PREDICT = [2]

NDIM = 2

# IMPORTANT:
# Always use custom tiled micro-SAM prediction.
# Do not use full-image automatic_instance_segmentation.
ALWAYS_USE_TILING = True

# Your working settings
TILE_SHAPE_2D, HALO_2D = project_tile_geometry({})


# =============================================================================
# SEGMENTATION BACKEND
# =============================================================================
# "microsam"  → tiled Micro-SAM (default, uses MODEL_TYPE below)
# "cellpose"  → Cellpose-SAM (cellpose 4.x, the "cpsam" model)
# "stardist"  → StarDist 2D (optional TensorFlow backend)
SEG_BACKEND = "microsam"
CUSTOM_MODEL_PATH = ""
MICROSAM2_MODEL_PATH = ""
CELLPOSE_MODEL_PATH = ""
CELLPOSE_VARIANT = "cpsam"
STARDIST_MODEL_PATH = ""
SLIDE_SIGNAL_TYPE = "fluorescence"

# Cellpose-SAM parameters (only used when SEG_BACKEND == "cellpose").
CELLPOSE_DIAMETER          = 0.0   # cell diameter in px; 0 = let Cellpose estimate
CELLPOSE_FLOW_THRESHOLD    = 0.4   # higher = more permissive shapes
CELLPOSE_CELLPROB_THRESHOLD = 0.0  # lower = more (smaller/dimmer) cells

# =============================================================================
# MICRO-SAM SETTINGS
# =============================================================================

MODEL_TYPE = "vit_b_lm"
MICROSAM2_MODEL = MICROSAM2_DEFAULT_MODEL
MICROSAM2_PREPROCESS_MODE = "native"

# Options:
# "raw_percentile"
# "brightfield_invert" (native stain remains visible; only the model input is inverted)
# "local_bg_subtract"
# "local_bg_subtract_mild"
# "tile_clahe_mild"
# "tile_clahe"
PREPROCESS_MODE = "local_bg_subtract"

# This is passed into segmenter.generate()
MIN_OBJECT_SIZE = 1200

# Post-filtering settings
MAX_OBJECT_SIZE = 30000
MAX_MAJOR_MINOR_RATIO = 15.0

# Mean intensity filter only
RAW_MEAN_MIN = 5000
RAW_MEAN_MAX = 0

# Per-channel filter overrides (populated from config)
PER_CHANNEL_FILTERS_ENABLED = False
PER_CHANNEL_FILTERS = {}   # {channel_int: {"min_size", "max_size", "max_ratio", "min_intensity"}}

# Resume mode: skip samples/channels whose prediction TIFF already exists.
# Lets a crashed batch continue without redoing finished files.
RESUME = False

# Skip basically empty tiles
SKIP_EMPTY_TILES = True
BRIGHT_PIXEL_THRESHOLD = 4000
MIN_TILE_RAW_MAX = 5000
MIN_TILE_BRIGHT_PIXEL_COUNT = 20

# Debug output
SAVE_DEBUG_IMAGES = True
MAX_DEBUG_TILES = 25
DEBUG_TILE_EVERY_N = 1

# Final QC outputs. These are saved after every prediction, even when TEST_RUN=False.
SAVE_FINAL_QC_OVERLAY = True
FINAL_QC_DOWNSAMPLE = 4  # 4 = detailed; 8 or 10 = smaller/faster


# # This is example setting for using it with slide scanner data on 20x lens
# MIN_OBJECT_SIZE = 200

# # Post-filtering settings
# MAX_OBJECT_SIZE = 5000
# MAX_MAJOR_MINOR_RATIO = 15.0

# # Mean intensity filter only
# RAW_MEAN_MIN = 1000

# # Skip basically empty tiles
# SKIP_EMPTY_TILES = True
# BRIGHT_PIXEL_THRESHOLD = 4000
# MIN_TILE_RAW_MAX = 5000
# MIN_TILE_BRIGHT_PIXEL_COUNT = 20

# # Debug output
# SAVE_DEBUG_IMAGES = True
# MAX_DEBUG_TILES = 25
# DEBUG_TILE_EVERY_N = 1


# =============================================================================
# PREPROCESSING
# =============================================================================

def _as_preprocessing_float(image):
    """Use extra precision for wide integers and 64-bit floating-point input."""
    wide = image.dtype.itemsize > (4 if image.dtype.kind == "f" else 2)
    return image.astype(np.float64 if wide else np.float32, copy=False)


def robust_percentile_normalize_to_uint8(image, p_low=0.5, p_high=99.8):
    img = _as_preprocessing_float(image)

    low, high = np.percentile(img, [p_low, p_high])

    if high <= low:
        return np.zeros_like(img, dtype=np.uint8)

    img = np.clip(img, low, high)
    img = (img - low) / (high - low)
    img = (img * 255).astype(np.uint8)

    return img


def apply_tile_clahe_uint8(tile_uint8, clip_limit=1.5, grid_size=(8, 8)):
    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=grid_size
    )
    return clahe.apply(tile_uint8)


def preprocess_tile_for_sam(tile_data, mode="raw_percentile"):
    if mode in ("raw_percentile", "brightfield_invert"):
        tile_uint8 = robust_percentile_normalize_to_uint8(
            tile_data,
            p_low=0.5,
            p_high=99.8
        )
        if mode == "brightfield_invert":
            tile_uint8 = 255 - tile_uint8

    elif mode == "local_bg_subtract":
        img = _as_preprocessing_float(tile_data)

        background = cv2.GaussianBlur(
            img,
            ksize=(0, 0),
            sigmaX=35,
            sigmaY=35
        )

        corrected = img - background
        corrected[corrected < 0] = 0

        tile_uint8 = robust_percentile_normalize_to_uint8(
            corrected,
            p_low=0.3,
            p_high=99.9
        )

    elif mode == "local_bg_subtract_mild":
        img = _as_preprocessing_float(tile_data)

        background = cv2.GaussianBlur(
            img,
            ksize=(0, 0),
            sigmaX=55,
            sigmaY=55
        )

        corrected = img - background
        corrected[corrected < 0] = 0

        tile_uint8 = robust_percentile_normalize_to_uint8(
            corrected,
            p_low=0.3,
            p_high=99.9
        )

    elif mode == "tile_clahe_mild":
        tile_uint8 = robust_percentile_normalize_to_uint8(
            tile_data,
            p_low=0.5,
            p_high=99.8
        )

        tile_uint8 = apply_tile_clahe_uint8(
            tile_uint8,
            clip_limit=1.2,
            grid_size=(8, 8)
        )

    elif mode == "tile_clahe":
        tile_uint8 = robust_percentile_normalize_to_uint8(
            tile_data,
            p_low=0.5,
            p_high=99.8
        )

        tile_uint8 = apply_tile_clahe_uint8(
            tile_uint8,
            clip_limit=2.0,
            grid_size=(8, 8)
        )

    else:
        raise ValueError(f"Unknown PREPROCESS_MODE: {mode}")

    tile_rgb = np.stack((tile_uint8,) * 3, axis=-1)

    return tile_uint8, tile_rgb


# =============================================================================
# TILE SELECTION
# =============================================================================

def tile_has_enough_signal(tile_data, min_raw_max=None, bright_thresh=None):
    """Whether a tile holds enough signal to be worth segmenting.

    The default thresholds are tuned for 16-bit slide-scanner data; for
    lower-bit-depth images (e.g. 8-bit confocal, max 255) the caller passes
    range-scaled thresholds so the tile isn't wrongly judged "empty".
    """
    if min_raw_max is None:
        min_raw_max = MIN_TILE_RAW_MAX
    if bright_thresh is None:
        bright_thresh = BRIGHT_PIXEL_THRESHOLD

    tile_max = float(tile_data.max())
    bright_pixel_count = int(np.sum(tile_data > bright_thresh))

    if tile_max < min_raw_max:
        return False

    if bright_pixel_count < MIN_TILE_BRIGHT_PIXEL_COUNT:
        return False

    return True


# =============================================================================
# DEBUG OUTPUT
# =============================================================================

def should_save_debug_images():
    return TEST_RUN and SAVE_DEBUG_IMAGES


def save_debug_pngs(
    debug_folder,
    tile_index,
    corner_coord,
    raw_tile,
    processed_uint8,
    labeled_tile,
    segmentation_results
):
    os.makedirs(filesystem_path(debug_folder), exist_ok=True)

    y, x = corner_coord
    prefix = f"tile_{tile_index:04d}_y{y}_x{x}"

    raw_preview = robust_percentile_normalize_to_uint8(
        raw_tile,
        p_low=0.5,
        p_high=99.8
    )

    raw_path = os.path.join(debug_folder, f"{prefix}_01_raw_percentile.png")
    processed_path = os.path.join(debug_folder, f"{prefix}_02_processed_sent_to_sam.png")
    mask_path = os.path.join(debug_folder, f"{prefix}_03_sam_binary_mask.png")
    overlay_path = os.path.join(debug_folder, f"{prefix}_04_overlay_boundaries.png")
    csv_path = os.path.join(debug_folder, f"{prefix}_05_raw_sam_masks.csv")

    _save_png(raw_path, raw_preview)
    _save_png(processed_path, processed_uint8)

    mask_preview = np.zeros_like(processed_uint8, dtype=np.uint8)

    if labeled_tile.max() > 0:
        mask_preview = ((labeled_tile > 0) * 255).astype(np.uint8)

    _save_png(mask_path, mask_preview)

    boundaries = find_boundaries(labeled_tile > 0, mode="outer")

    overlay = np.stack(
        [processed_uint8, processed_uint8, processed_uint8],
        axis=-1
    )

    overlay[boundaries, 0] = 255
    overlay[boundaries, 1] = 0
    overlay[boundaries, 2] = 0

    _save_png(overlay_path, overlay)

    rows = []

    for i, mask_dict in enumerate(segmentation_results, 1):
        mask = mask_dict["segmentation"]

        rows.append({
            "raw_sam_mask_index": i,
            "area": int(mask.sum()),
            "predicted_iou": mask_dict.get("predicted_iou", None),
            "stability_score": mask_dict.get("stability_score", None),
        })

    pd.DataFrame(rows).to_csv(filesystem_path(csv_path), index=False)

    print(f"      Saved debug PNGs for tile {tile_index}: {debug_folder}")


# =============================================================================
# FILTERING SAM MASKS
# =============================================================================

def filter_labeled_tile_by_raw_mean_and_shape(labeled_tile, raw_tile):
    """
    Post-filter SAM masks using:
    - area
    - minimum or maximum raw mean intensity
    - shape

    Both intensity limits default to zero (disabled).
    """
    if labeled_tile.max() == 0:
        return labeled_tile.astype(np.uint32)

    props = regionprops_table(
        labeled_tile,
        intensity_image=raw_tile,
        properties=(
            "label",
            "area",
            "mean_intensity",
            "major_axis_length",
            "minor_axis_length",
        )
    )

    props_df = pd.DataFrame(props)

    valid_labels = []

    for _, row in props_df.iterrows():
        label = int(row["label"])
        area = float(row["area"])
        mean_intensity = float(row["mean_intensity"])

        major = float(row["major_axis_length"])
        minor = max(float(row["minor_axis_length"]), 1e-6)
        ratio = major / minor

        if MIN_OBJECT_SIZE > 0 and area < MIN_OBJECT_SIZE:
            continue

        if MAX_OBJECT_SIZE > 0 and area > MAX_OBJECT_SIZE:
            continue

        if RAW_MEAN_MIN > 0 and mean_intensity < RAW_MEAN_MIN:
            continue

        if RAW_MEAN_MAX > 0 and mean_intensity > RAW_MEAN_MAX:
            continue

        if MAX_MAJOR_MINOR_RATIO > 0 and ratio > MAX_MAJOR_MINOR_RATIO:
            continue

        valid_labels.append(label)

    filtered = np.where(np.isin(labeled_tile, valid_labels), labeled_tile, 0)

    return filtered.astype(np.uint32)


# =============================================================================
# FINAL GLOBAL RE-FILTER
# =============================================================================

def _refilter_final_segmentation(label_image: np.ndarray,
                                  min_size: float,
                                  max_size: float) -> np.ndarray:
    """
    Remove objects that are too small or too large from the FULLY ASSEMBLED
    segmentation image.

    Why this is needed
    ------------------
    Per-tile size filtering runs on the complete tile before the halo region
    is cropped away.  A cell with area 800 px may pass the 400-px minimum on
    the tile, but have only 200 px inside the tile's core region.  That 200-px
    fragment then gets written into the final image — well below the user's
    threshold.  This function catches those fragments after stitching.
    """
    if label_image.max() == 0:
        return label_image

    props = regionprops_table(label_image, properties=("label", "area"))
    props_df = pd.DataFrame(props)

    valid_labels = []
    for _, row in props_df.iterrows():
        area = float(row["area"])
        if min_size > 0 and area < min_size:
            continue
        if max_size > 0 and area > max_size:
            continue
        valid_labels.append(int(row["label"]))

    n_before  = len(props_df)
    n_removed = n_before - len(valid_labels)

    if n_removed > 0:
        print(
            f"    [GLOBAL RE-FILTER] Removed {n_removed} object(s) "
            f"that fell below min_size={min_size} after halo trimming. "
            f"({n_before} → {len(valid_labels)} kept)"
        )
    else:
        print(f"    [GLOBAL RE-FILTER] All {n_before} objects passed (no halo fragments).")

    filtered = np.where(np.isin(label_image, valid_labels), label_image, 0)
    return filtered.astype(np.uint32)


# =============================================================================
# SMART TILING
# =============================================================================

def make_smart_tile_starts(image_size, tile_size, step_size):
    """
    Cover the full image without creating tiny edge tiles.
    Final tile is anchored to image_size - tile_size.
    """
    if image_size <= tile_size:
        return [0]

    starts = list(range(0, image_size - tile_size + 1, step_size))

    final_start = image_size - tile_size

    if starts[-1] != final_start:
        starts.append(final_start)

    starts = sorted(set(starts))

    return starts


def make_tile_coordinates(image_shape, tile_shape, halo, *, verbose=True):
    step_y = max(1, tile_shape[0] - 2 * halo[0])
    step_x = max(1, tile_shape[1] - 2 * halo[1])

    y_starts = make_smart_tile_starts(
        image_size=image_shape[0],
        tile_size=tile_shape[0],
        step_size=step_y
    )

    x_starts = make_smart_tile_starts(
        image_size=image_shape[1],
        tile_size=tile_shape[1],
        step_size=step_x
    )

    coords = [(y, x) for y in y_starts for x in x_starts]

    if verbose:
        print("    Smart tiling:")
        print(f"      Image shape: {image_shape}")
        print(f"      Tile shape: {tile_shape}")
        print(f"      Halo: {halo}")
        print(f"      Step Y/X: {step_y}, {step_x}")
        print(f"      Y starts: {y_starts}")
        print(f"      X starts: {x_starts}")
        print(f"      Total tiles: {len(coords)}")

    return coords


def _tile_overlap_matches(previous, current, axis, start, end):
    """Match objects only when both predictions agree across a core seam."""
    first = max(1, min(start, end))
    last = min(previous.shape[axis] - 1, max(start, end))
    if first > last:
        return []
    foreground = (previous > 0) & (current > 0)
    if not foreground.any():
        return []
    pairs = (previous[foreground].astype(np.uint64) << 32) | current[foreground]
    ids, counts = np.unique(pairs, return_counts=True)
    previous_ids, previous_counts = np.unique(previous, return_counts=True)
    current_ids, current_counts = np.unique(current, return_counts=True)
    left_areas = dict(zip(previous_ids, previous_counts))
    right_areas = dict(zip(current_ids, current_counts))
    previous, current = np.moveaxis(previous, axis, 0), np.moveaxis(current, axis, 0)
    before = (previous[first - 1:last], current[first - 1:last])
    after = (previous[first:last + 1], current[first:last + 1])
    crossing = (before[0] == after[0]) & (before[1] == after[1]) & (before[0] > 0) & (before[1] > 0)
    crossing_pairs = set(zip(before[0][crossing], before[1][crossing]))
    matches = []
    for pair, count in zip(ids.tolist(), counts):
        left, right = pair >> 32, pair & 0xFFFFFFFF
        if ((left, right) in crossing_pairs
                and 2 * count > max(left_areas[left], right_areas[right])):
            matches.append((left, right))
    return matches


# =============================================================================
# MICRO-SAM TILED SEGMENTATION
# =============================================================================
def make_full_image_preview_uint8(image, p_low=0.5, p_high=99.8):
    """
    Convert full 16-bit image to uint8 for PNG preview.
    """
    return robust_percentile_normalize_to_uint8(
        image,
        p_low=p_low,
        p_high=p_high
    )


def draw_tile_boundaries_on_rgb(rgb, tile_records, color=(255, 255, 0), core_color=(0, 255, 255)):
    """
    Draw tile boundaries and tile labels onto an RGB preview.

    Yellow = full tile boundary.
    Cyan = written core boundary, if available.
    """
    out = rgb.copy()

    for rec in tile_records:
        tile_index = rec["tile_index"]

        y0 = rec["tile_y0"]
        y1 = rec["tile_y1"]
        x0 = rec["tile_x0"]
        x1 = rec["tile_x1"]

        status = rec["status"]

        # Full tile boundary
        cv2.rectangle(
            out,
            (x0, y0),
            (x1 - 1, y1 - 1),
            color,
            thickness=4
        )

        # Core boundary if present
        if (
            rec.get("core_y0") is not None
            and rec.get("core_y1") is not None
            and rec.get("core_x0") is not None
            and rec.get("core_x1") is not None
        ):
            cy0 = rec["core_y0"]
            cy1 = rec["core_y1"]
            cx0 = rec["core_x0"]
            cx1 = rec["core_x1"]

            cv2.rectangle(
                out,
                (cx0, cy0),
                (cx1 - 1, cy1 - 1),
                core_color,
                thickness=2
            )

        label_text = f"T{tile_index}: {status}"

        text_x = x0 + 20
        text_y = y0 + 45

        # Black text outline
        cv2.putText(
            out,
            label_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 0),
            thickness=6,
            lineType=cv2.LINE_AA
        )

        # White text
        cv2.putText(
            out,
            label_text,
            (text_x, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 255, 255),
            thickness=2,
            lineType=cv2.LINE_AA
        )

    return out


def save_combined_debug_pngs(
    debug_folder,
    raw_image,
    final_segmentation,
    coverage_map,
    tile_records
):
    """
    Save full-image debug PNGs:
    1. raw image with tile boundaries
    2. final combined ROI mask
    3. final ROI overlay with tile boundaries
    4. tile core coverage map
    5. tile summary CSV
    """
    if debug_folder is None:
        return

    os.makedirs(filesystem_path(debug_folder), exist_ok=True)

    print("    Saving combined full-image debug PNGs...")

    raw_u8 = make_full_image_preview_uint8(raw_image)

    raw_rgb = np.stack(
        [raw_u8, raw_u8, raw_u8],
        axis=-1
    )

    # -------------------------------------------------------------------------
    # Final ROI mask
    # -------------------------------------------------------------------------
    roi_mask = (final_segmentation > 0).astype(np.uint8) * 255

    # -------------------------------------------------------------------------
    # ROI overlay
    # -------------------------------------------------------------------------
    roi_boundaries = find_boundaries(final_segmentation > 0, mode="outer")

    overlay_rgb = raw_rgb.copy()

    # ROI boundaries in red
    overlay_rgb[roi_boundaries, 0] = 255
    overlay_rgb[roi_boundaries, 1] = 0
    overlay_rgb[roi_boundaries, 2] = 0

    # -------------------------------------------------------------------------
    # Draw tile boundaries
    # -------------------------------------------------------------------------
    raw_with_tiles = draw_tile_boundaries_on_rgb(
        raw_rgb,
        tile_records,
        color=(255, 255, 0),
        core_color=(0, 255, 255)
    )

    overlay_with_tiles = draw_tile_boundaries_on_rgb(
        overlay_rgb,
        tile_records,
        color=(255, 255, 0),
        core_color=(0, 255, 255)
    )

    # -------------------------------------------------------------------------
    # Coverage map
    # -------------------------------------------------------------------------
    coverage_rgb = np.stack(
        [coverage_map, coverage_map, coverage_map],
        axis=-1
    ).astype(np.uint8)

    coverage_with_tiles = draw_tile_boundaries_on_rgb(
        coverage_rgb,
        tile_records,
        color=(255, 255, 0),
        core_color=(0, 255, 255)
    )

    # -------------------------------------------------------------------------
    # Save files
    # -------------------------------------------------------------------------
    _save_png(
        os.path.join(debug_folder, "combined_01_raw_with_tile_boundaries.png"),
        raw_with_tiles
    )

    _save_png(
        os.path.join(debug_folder, "combined_02_roi_mask.png"),
        roi_mask
    )

    _save_png(
        os.path.join(debug_folder, "combined_03_roi_overlay_with_tile_boundaries.png"),
        overlay_with_tiles
    )

    _save_png(
        os.path.join(debug_folder, "combined_04_tile_core_coverage.png"),
        coverage_with_tiles
    )

    pd.DataFrame(tile_records).to_csv(
        filesystem_path(os.path.join(debug_folder, "combined_05_tile_summary.csv")),
        index=False
    )

    print(f"    Saved combined debug files to: {debug_folder}")

def segment_by_tiling(
    predictor,
    segmenter,
    image,
    tile_shape,
    halo,
    ndim,
    debug_folder=None,
    cellpose_model=None,
    stardist_model=None,
    microsam2_model=None,
    native_brightfield=None,
    channel_profile=None,
    acceleration=None,
    **generate_kwargs
):
    if ndim != 2:
        raise ValueError("Only 2D supported")

    image_shape = image.shape
    if native_brightfield is not None and native_brightfield.shape[:2] != image_shape:
        raise ValueError("Brightfield model input does not match the grayscale channel")
    final_segmentation = np.zeros(image_shape, dtype=np.uint32)

    # This shows which final tile-core regions were actually written/covered.
    coverage_map = np.zeros(image_shape, dtype=np.uint8)

    max_id = 0

    coords = make_tile_coordinates(
        image_shape=image_shape,
        tile_shape=tile_shape,
        halo=halo
    )
    ys, xs = (sorted(set(values)) for values in zip(*coords))
    next_y = dict(zip(ys, ys[1:]))
    next_x = dict(zip(xs, xs[1:]))
    bottom_edges = {}
    right_edge = None
    parents = {}
    group_tiles = {}

    def representative(label):
        while label in parents:
            if parents[label] in parents:
                parents[label] = parents[parents[label]]
            label = parents[label]
        return label

    # Empty-tile skipping is an optimisation for large, mostly-blank slide
    # scans. For a single-tile image (e.g. a 1024×1024 63× confocal field)
    # skipping the only tile would mean no prediction at all — so disable it.
    # Brightfield background is bright, so a fluorescence-style bright-pixel
    # check cannot identify empty tiles. Process every tile to avoid misses.
    # The absolute cutoffs have no calibrated scale on signed, floating-point,
    # or high-range images.
    do_skip_empty = (SKIP_EMPTY_TILES and len(coords) > 1
                     and image.dtype.kind == "u" and image.dtype.itemsize <= 2
                     and SLIDE_SIGNAL_TYPE != "brightfield")

    # The default signal thresholds assume 16-bit data. Scale them to the
    # image's actual intensity range so 8-bit (max 255) confocal tiles are not
    # judged "empty". Detect an approximate bit-depth ceiling from the data.
    _gmax = float(image.max()) if image.size else 0.0
    if _gmax <= 255:
        _full_range = 255.0
    elif _gmax <= 4095:
        _full_range = 4095.0
    else:
        _full_range = 65535.0
    _sig_scale = _full_range / 65535.0
    _min_raw_max  = MIN_TILE_RAW_MAX * _sig_scale
    _bright_thresh = BRIGHT_PIXEL_THRESHOLD * _sig_scale

    mode = MICROSAM2_PREPROCESS_MODE if microsam2_model is not None else PREPROCESS_MODE
    if channel_profile:
        mode = channel_profile["seg_microsam2_preprocess_mode" if microsam2_model is not None
                               else "seg_preprocess_mode"]
    native_input = mode == "native" and (microsam2_model is not None or cellpose_model is not None)
    preprocess = (preprocessing_name(SLIDE_SIGNAL_TYPE == "brightfield", mode)
                  if microsam2_model is not None else mode)
    print(f"    Preprocess mode: {preprocess}")
    print(f"    Tiles: {len(coords)} | skip-empty: {do_skip_empty} | "
          f"data max≈{_gmax:.0f} (signal thresh scaled ×{_sig_scale:.3f})")

    if should_save_debug_images():
        print(f"    Debug folder: {debug_folder}")
    else:
        print("    Tile PNG debug saving is OFF.")

    if cellpose_model is not None:
        profile = channel_profile or {}
        diameter = float(profile.get("seg_cellpose_diameter", CELLPOSE_DIAMETER))
        cellpose_options = {
            "diameter": diameter if diameter > 0 else None,
            "flow_threshold": float(profile.get("seg_cellpose_flow_threshold", CELLPOSE_FLOW_THRESHOLD)),
            "cellprob_threshold": float(profile.get("seg_cellpose_cellprob_threshold", CELLPOSE_CELLPROB_THRESHOLD)),
        }
        if CELLPOSE_VARIANT != "cpsam":
            cellpose_options["channels"] = [0, 0]

    def predict_tile(corner, models):
        y, x = corner
        tile = (slice(y, y + tile_shape[0]), slice(x, x + tile_shape[1]))
        tile_data = image[tile]
        tile_slices_global = tile
        if do_skip_empty and not tile_has_enough_signal(
                tile_data, min_raw_max=_min_raw_max, bright_thresh=_bright_thresh):
            return "skipped_empty", None, None
        predictor, segmenter, cellpose_model, stardist_model, microsam2_model = models
        processed_uint8 = None
        if not native_input:
            processed_uint8, tile_data_rgb = preprocess_tile_for_sam(
                tile_data, mode=mode)
        elif should_save_debug_images():
            processed_uint8 = robust_percentile_normalize_to_uint8(tile_data)

        if native_input:
            model_input = (native_brightfield[tile_slices_global]
                           if native_brightfield is not None else tile_data)
        else:
            model_input = processed_uint8

        if microsam2_model is not None:
            labeled_tile = microsam2_model.predict(model_input)
        elif stardist_model is not None:
            labeled_tile, _details = stardist_model.predict_instances(
                processed_uint8.astype(np.float32) / 255.0
            )
            labeled_tile = np.asarray(labeled_tile, dtype=np.uint32)
        elif cellpose_model is not None:
            # ── Cellpose backend ─────────────────────────────────────────────
            # Cellpose normalizes its input internally, including native channels.
            _cp_out = cellpose_model.eval(model_input, **cellpose_options)
            labeled_tile = np.asarray(_cp_out[0]).astype(np.uint32)
        else:
            # ── Micro-SAM backend ────────────────────────────────────────────
            predictor.set_image(tile_data_rgb)

            image_embeddings_dict = {
                "features": predictor.get_image_embedding(),
                "original_size": predictor.original_size,
                "input_size": predictor.input_size
            }

            segmenter.initialize(
                image=tile_data_rgb,
                image_embeddings=image_embeddings_dict
            )

            from micro_sam.instance_segmentation import AMGBase
            options = generate_kwargs
            if isinstance(segmenter, AMGBase):
                options = {"min_mask_region_area": generate_kwargs.get("min_size", 0)}
            segmentation_result = segmenter.generate(**options)

            # micro-sam ≥1.1: InstanceSegmentationWithDecoder.generate() returns a
            # numpy labeled array (output_mode='instance_segmentation' default).
            # Older API / AMGBase returns List[Dict] with "segmentation" keys.
            if isinstance(segmentation_result, np.ndarray):
                labeled_tile = segmentation_result.astype(np.uint32)
            elif isinstance(segmentation_result, list):
                if not segmentation_result:
                    return "no_sam_result", processed_uint8, None
                labeled_tile = np.zeros(tile_data_rgb.shape[:2], dtype=np.uint32)
                for i, mask_dict in enumerate(segmentation_result, 1):
                    labeled_tile[mask_dict["segmentation"]] = i
            else:
                raise ValueError(f"Unexpected segmentation result type: {type(segmentation_result)}")

        return "predicted", processed_uint8, labeled_tile

    primary = predictor, segmenter, cellpose_model, stardist_model, microsam2_model
    tile_results = (acceleration.map_ordered(predict_tile, coords)
                    if acceleration is not None and len(coords) > 1
                    else ((corner, predict_tile(corner, primary)) for corner in coords))

    debug_saved = 0
    skipped_empty_tiles = 0
    processed_tiles = 0
    no_result_tiles = 0
    filtered_empty_tiles = 0
    written_tiles = 0

    tile_records = []

    for tile_index, (corner_coord, (status, processed_uint8, labeled_tile)) in enumerate(
        tqdm(tile_results, total=len(coords), desc="    Tiling Progress", leave=False)
    ):
        y0, x0 = corner_coord
        above = bottom_edges.pop((y0, x0), None)
        left = right_edge if x0 != xs[0] else None
        right_edge = None

        y1 = min(y0 + tile_shape[0], image_shape[0])
        x1 = min(x0 + tile_shape[1], image_shape[1])

        tile_slices_global = (
            slice(y0, y1),
            slice(x0, x1)
        )

        tile_data = image[tile_slices_global]
        current_tile_shape = tile_data.shape

        rec = {
            "tile_index": tile_index,
            "tile_y0": y0,
            "tile_y1": y1,
            "tile_x0": x0,
            "tile_x1": x1,
            "core_y0": None,
            "core_y1": None,
            "core_x0": None,
            "core_x1": None,
            "status": "started",
            "raw_tile_max": float(tile_data.max()),
            "raw_tile_mean": float(tile_data.mean()),
            "n_raw_sam_masks": 0,
            "n_filtered_labels": 0,
            "max_label_after_write": int(max_id),
        }

        if status == "skipped_empty":
            skipped_empty_tiles += 1
            rec["status"] = status
            tile_records.append(rec)
            print(f"    [SKIP EMPTY] tile {tile_index}: y={y0}:{y1}, x={x0}:{x1}")
            continue

        processed_tiles += 1
        if labeled_tile is None or labeled_tile.max() == 0:
            no_result_tiles += 1
            rec["status"] = "no_sam_result"
            tile_records.append(rec)
            if (labeled_tile is None and should_save_debug_images()
                    and debug_folder is not None and debug_saved < MAX_DEBUG_TILES
                    and tile_index % DEBUG_TILE_EVERY_N == 0):
                save_debug_pngs(debug_folder, tile_index, corner_coord, tile_data, processed_uint8,
                                np.zeros(tile_data.shape, dtype=np.uint32), [])
                debug_saved += 1
            print(f"    [NO SAM RESULT] tile {tile_index}: y={y0}:{y1}, x={x0}:{x1}")
            continue

        rec["n_raw_sam_masks"] = int(labeled_tile.max())

        unfiltered_labeled_tile = labeled_tile.copy()

        labeled_tile = filter_labeled_tile_by_raw_mean_and_shape(
            labeled_tile,
            tile_data
        )

        filtered_labels = np.unique(labeled_tile)
        filtered_labels = filtered_labels[filtered_labels > 0]
        rec["n_filtered_labels"] = int(len(filtered_labels))

        if (
            should_save_debug_images()
            and debug_folder is not None
            and debug_saved < MAX_DEBUG_TILES
            and tile_index % DEBUG_TILE_EVERY_N == 0
        ):
            save_debug_pngs(debug_folder, tile_index, corner_coord,
                            tile_data, processed_uint8, labeled_tile, [])
            save_debug_pngs(debug_folder + "_UNFILTERED", tile_index, corner_coord,
                            tile_data, processed_uint8, unfiltered_labeled_tile, [])
            debug_saved += 1

        if labeled_tile.max() == 0:
            filtered_empty_tiles += 1
            rec["status"] = "filtered_empty"
            tile_records.append(rec)

            print(f"    [FILTERED EMPTY] tile {tile_index}: y={y0}:{y1}, x={x0}:{x1}")
            continue

        # ---------------------------------------------------------------------
        # EDGE-AWARE CORE REGION
        # ---------------------------------------------------------------------
        # At the image border, we do not discard the outer halo.
        # Inside the image, we discard halo regions so overlapping tiles do not
        # duplicate ROIs.
        # ---------------------------------------------------------------------

        local_y_start = 0 if y0 == 0 else halo[0]
        local_x_start = 0 if x0 == 0 else halo[1]

        local_y_end = current_tile_shape[0] if y1 == image_shape[0] else current_tile_shape[0] - halo[0]
        local_x_end = current_tile_shape[1] if x1 == image_shape[1] else current_tile_shape[1] - halo[1]

        if local_y_start >= local_y_end or local_x_start >= local_x_end:
            rec["status"] = "bad_core"
            tile_records.append(rec)

            print(f"    [BAD CORE] tile {tile_index}: y={y0}:{y1}, x={x0}:{x1}")
            continue

        global_y_start = y0 + local_y_start
        global_y_end = y0 + local_y_end
        global_x_start = x0 + local_x_start
        global_x_end = x0 + local_x_end

        rec["core_y0"] = global_y_start
        rec["core_y1"] = global_y_end
        rec["core_x0"] = global_x_start
        rec["core_x1"] = global_x_end

        core_slices_local = (
            slice(local_y_start, local_y_end),
            slice(local_x_start, local_x_end)
        )

        core_slices_global = (
            slice(global_y_start, global_y_end),
            slice(global_x_start, global_x_end)
        )

        tile_core_data = labeled_tile[core_slices_local]

        # Mark coverage even if no cells in the core.
        # This tells us whether the combined image has a true tiling hole.
        coverage_map[core_slices_global] = 255

        if tile_core_data.max() == 0:
            filtered_empty_tiles += 1
            rec["status"] = "empty_core"
            tile_records.append(rec)

            print(f"    [EMPTY CORE] tile {tile_index}: y={y0}:{y1}, x={x0}:{x1}")
            continue

        tile_core_data_renumbered = np.where(
            tile_core_data > 0,
            tile_core_data + max_id,
            0
        )

        current_core_data = final_segmentation[core_slices_global]

        mask_to_write = (
            (current_core_data == 0)
            & (tile_core_data_renumbered > 0)
        )

        written = tile_core_data_renumbered[mask_to_write]
        current_core_data[mask_to_write] = written
        if len(coords) > 1:
            # Keep only the strips needed by the next tile in each direction.
            # Halo-only labels have no owned pixels and cannot link objects.
            owned_labels = np.unique(tile_core_data[mask_to_write])

            def numbered_overlap(strip):
                return np.where(np.isin(strip, owned_labels), strip + max_id, 0)

            for neighbor, axis, seam in (
                (above, 0, local_y_start), (left, 1, local_x_start)
            ):
                if neighbor is None:
                    continue
                strip, neighbor_tile = neighbor
                height, width = strip.shape
                overlap = numbered_overlap(labeled_tile[:height, :width])
                # The final anchored tile can overlap the previous tile's core.
                previous_core_end = strip.shape[axis] - halo[axis]
                for previous_id, current_id in _tile_overlap_matches(
                        strip, overlap, axis, seam, previous_core_end):
                    a, b = representative(previous_id), representative(current_id)
                    a_tiles = group_tiles.get(a, {neighbor_tile})
                    b_tiles = group_tiles.get(b, {tile_index})
                    if a == b or a_tiles & b_tiles:
                        continue
                    keep, merge = sorted((a, b))
                    parents[merge] = keep
                    group_tiles[keep] = a_tiles | b_tiles
                    group_tiles.pop(merge, None)

            if next_y.get(y0, y1) < y1:
                bottom_edges[next_y[y0], x0] = (
                    numbered_overlap(labeled_tile[next_y[y0] - y0:, :]), tile_index)
            if next_x.get(x0, x1) < x1:
                right_edge = (
                    numbered_overlap(labeled_tile[:, next_x[x0] - x0:]), tile_index)

        if written.size:
            max_id = int(written.max())

        written_tiles += 1
        rec["status"] = "written"
        rec["max_label_after_write"] = int(max_id)
        tile_records.append(rec)

        print(
            f"    [WRITTEN] tile {tile_index}: "
            f"tile y={y0}:{y1}, x={x0}:{x1}; "
            f"core y={global_y_start}:{global_y_end}, x={global_x_start}:{global_x_end}; "
            f"raw_masks={rec['n_raw_sam_masks']}; "
            f"filtered_labels={rec['n_filtered_labels']}; "
            f"max_label={max_id}"
        )

    if parents:
        lookup = np.arange(max_id + 1, dtype=np.uint32)
        for label in parents:
            lookup[label] = representative(label)
        for start in range(0, image_shape[0], tile_shape[0]):
            rows = final_segmentation[start:start + tile_shape[0]]
            rows[:] = lookup[rows]
        print(f"    Rejoined {len(parents)} tile-edge label fragments")

    print(f"    Processed tiles with signal: {processed_tiles}")
    print(f"    Skipped empty/low-signal tiles: {skipped_empty_tiles}")
    print(f"    Tiles with no SAM result: {no_result_tiles}")
    print(f"    Tiles empty after filtering/core: {filtered_empty_tiles}")
    print(f"    Tiles written into final image: {written_tiles}")
    print(f"    Objects before global re-filter: {int(np.count_nonzero(np.unique(final_segmentation) > 0))}")

    # ── Global size re-filter ─────────────────────────────────────────────────
    # Per-tile filtering runs BEFORE the halo is cropped, so cells near tile
    # edges can leave fragments smaller than MIN_OBJECT_SIZE in the assembled
    # image.  Re-apply the size bounds on the full stitched result.
    if MIN_OBJECT_SIZE > 0 or MAX_OBJECT_SIZE > 0:
        final_segmentation = _refilter_final_segmentation(
            final_segmentation, MIN_OBJECT_SIZE, MAX_OBJECT_SIZE
        )

    n_final = int(np.count_nonzero(np.unique(final_segmentation) > 0))
    print(f"    Final objects after global re-filter: {n_final}")

    # Save full-image combined debug outputs.
    # This is controlled by TEST_RUN/SAVE_DEBUG_IMAGES, so it will not run in normal production.
    if should_save_debug_images() and debug_folder is not None:
        save_combined_debug_pngs(
            debug_folder=debug_folder,
            raw_image=image,
            final_segmentation=final_segmentation,
            coverage_map=coverage_map,
            tile_records=tile_records
        )

        save_combined_debug_pngs(
            debug_folder=debug_folder + "_UNFILTERED_SUMMARY",
            raw_image=image,
            final_segmentation=final_segmentation,
            coverage_map=coverage_map,
            tile_records=tile_records
        )

    return final_segmentation


# =============================================================================
# FILE HANDLING
# =============================================================================

def find_input_files(root_folder):
    exts = (".czi", ".lif", ".nd2", ".oib", ".oif", ".tif", ".tiff")

    print(f"Scanning for CZI, LIF, ND2, OIB/OIF and TIF files in: {root_folder}"
          + (" (root only, subfolders skipped)" if SKIP_SUBDIRS else " (+ one level of subfolders)"))

    if not os.path.isdir(filesystem_path(root_folder)):
        print(f"[ERROR] Folder not found: {root_folder}")
        return []

    input_paths = scan_image_files(root_folder, exts, skip_subdirs=SKIP_SUBDIRS)
    if input_paths:
        print(f"  Found {len(input_paths)} file(s) to process.")
    return input_paths


def _mip(arr):
    """Max-intensity-project all leading non-spatial axes until the array is 2D (Y, X)."""
    while arr.ndim > 2:
        arr = np.max(arr, axis=0)
    return arr


def _save_split_tiff(channel_data, ch_index, output_subfolder, base_name, split_tiff_paths,
                     *, source_dtype=None):
    """Write a measurement plane without narrowing its pixel values."""
    print(
        f"    Channel {ch_index}: shape={channel_data.shape}, "
        f"dtype={channel_data.dtype}, "
        f"min={channel_data.min()}, max={channel_data.max()}, "
        f"size_MB={channel_data.nbytes / 1024**2:.1f}"
    )
    tiff_path = filesystem_path(os.path.join(output_subfolder, f"{base_name}_split_ch{ch_index}.tif"))
    # ImageJ supports a limited set of dtypes. Use ordinary TIFF (or BigTIFF
    # for large planes) when needed to retain the original representation.
    imagej = channel_data.dtype.char in "BHhf" and channel_data.nbytes < 2**32 - 2**25
    imwrite(tiff_path, channel_data, photometric="minisblack", imagej=imagej,
            metadata={"axes": "YX", "source_dtype": np.dtype(
                channel_data.dtype if source_dtype is None else source_dtype).name})
    split_tiff_paths[ch_index] = tiff_path


def _split_array_by_channel(data, axes, output_subfolder, base_name,
                            split_tiff_paths, label="image"):
    """Split a labelled N-D array into one 2D TIFF per channel.

    `axes` is a string naming each array dimension (e.g. 'TCZYX').  Non-spatial,
    non-channel axes (T, P, M, S, …) are reduced by taking the first index;
    Z is collapsed by max-intensity projection; C is split into channels.
    """
    axes = list(axes.upper())
    print(f"    {label} axes: {''.join(axes)}, shape: {data.shape}")

    # Drop time / position / mosaic / sample axes (take first index), from the
    # end so the remaining axis indices stay valid.
    for i in range(len(axes) - 1, -1, -1):
        if axes[i] not in ("C", "Z", "Y", "X"):
            data = np.take(data, 0, axis=i)
            axes.pop(i)
    axes = "".join(axes)
    c_axis = axes.find("C")
    z_axis = axes.find("Z")

    if c_axis == -1:
        ch = np.squeeze(data)
        while ch.ndim > 2:
            ch = np.max(ch, axis=0)
        print(f"    No C axis — single channel after MIP: shape={ch.shape}")
        _save_split_tiff(ch, 0, output_subfolder, base_name, split_tiff_paths)
    else:
        num_channels = data.shape[c_axis]
        num_z = data.shape[z_axis] if z_axis != -1 else 1
        print(f"    Channels: {num_channels}, Z-slices: {num_z}")
        if num_z > 1:
            print("    Z-stack detected — applying max intensity projection per channel")
        for ch_index in range(num_channels):
            ch = np.take(data, ch_index, axis=c_axis)
            ch = np.squeeze(ch)
            while ch.ndim > 2:
                ch = np.max(ch, axis=0)
            _save_split_tiff(ch, ch_index, output_subfolder, base_name, split_tiff_paths)


def _pick_main_lif_image(lif):
    """A Leica .lif container may hold several images (overviews, snapshots,
    the real acquisition).  Pick the one with the largest XY area."""
    best, best_area = None, -1
    for img in lif.get_iter_image():
        area = int(img.dims.x) * int(img.dims.y)
        if area > best_area:
            best, best_area = img, area
    return best


def _sanitize_scene_name(name: str) -> str:
    """Make a LIF scene name safe to use inside a folder/file name."""
    import re as _re
    name = (name or "").strip()
    name = _re.sub(r'[\\/:\*\?"<>\|]+', "_", name)   # path-illegal chars
    name = _re.sub(r"\s+", " ", name).strip()
    return name


def _classify_lif_image_for_direct_read(img) -> str:
    """Classify one readlif LifImage as "confocal" or "slide_scanner".

    Duplicated (intentionally, not imported) from cellmatchr/lif_classify.py
    so this file — the one place CZI/LIF/TIF segmentation actually runs —
    keeps zero cellmatchr.* imports and can never break because of an
    unrelated module. Keep the two copies in sync if the logic changes.

    Leica writes both confocal and slide-scanner data as .lif, so the file
    extension alone can't distinguish them. Two signals, both confirmed
    against real files:
      - dims.m > 1     -> a raw, un-stitched tile-scan mosaic tile (slide
                          scans are acquired as tiles; confocal never is).
      - settings == {} -> a synthesized/stitched image (e.g. the "... Merged"
                          image LAS X writes after a tile scan). LAS X only
                          records the full scanner-hardware settings dict
                          (ScanMode, Zoom, ObjectiveName, Pinhole, StagePosX/Y,
                          ...) for a direct acquisition, never a derived one —
                          so this also catches the slide scanner's merged
                          image, which has dims.m == 1 just like a confocal
                          scene.
    Anything that fails both checks, or whose metadata can't be read,
    defaults to "confocal" so unusual-but-valid confocal files are never
    newly excluded by a metadata read hiccup.
    """
    try:
        if int(img.dims.m) > 1:
            return "slide_scanner"
    except Exception:
        pass
    try:
        settings = img.settings
        if isinstance(settings, dict) and len(settings) == 0:
            return "slide_scanner"
    except Exception:
        pass
    return "confocal"


def lif_scenes_to_process(path):
    """Decide which image(s) inside a .lif should each become a confocal
    sample for DIRECT-READ segmentation.

    Leica writes BOTH confocal and slide-scanner data as .lif. Slide-scanner
    images (raw mosaic tiles, and the single stitched "Merged" image) are
    classified out here and skipped — they belong in the Slide Scanner
    Converter pipeline (Step 2 -> Slide scanner), which crops full-resolution
    ROIs before segmentation instead of running MicroSAM on a whole slide.

    Returns a list of (scene_index, scene_name) for confocal scenes only —
    an empty list means this file has no confocal data at all.
    """
    from readlif.reader import LifFile
    lif = LifFile(path)
    imgs = list(lif.get_iter_image())

    confocal = [(i, im) for i, im in enumerate(imgs)
                if _classify_lif_image_for_direct_read(im) == "confocal"]
    slide_scanner_names = [im.name for im in imgs
                            if _classify_lif_image_for_direct_read(im) == "slide_scanner"]

    if not confocal:
        print(f"  [SKIP] '{os.path.basename(path)}' looks like slide-scanner data "
              f"(no confocal scan-settings found in any of its {len(imgs)} image(s)). "
              "Process it with the Slide Scanner Converter (Step 2 -> Slide scanner) "
              "instead of Confocal direct read.")
        return []

    if slide_scanner_names:
        print(f"  [INFO] '{os.path.basename(path)}' also contains "
              f"{len(slide_scanner_names)} slide-scanner image(s) {slide_scanner_names} "
              "— skipped here; use the Slide Scanner Converter for those.")

    if len(confocal) > 1:
        print(f"  LIF contains {len(confocal)} confocal image(s) to process as "
              f"separate samples: {[im.name for _, im in confocal]}")

    return [(i, im.name) for i, im in confocal]


def _plan_work_items(input_files, input_root, return_collisions=False):
    """Assign one safe sample folder to each direct-read acquisition.

    Keep the historical sample name when it is unique. If two input files (or
    two scenes) would use the same name, add a stable source/scene suffix so a
    later sample cannot replace the first sample's masks and split TIFFs.
    """
    from collections import Counter
    from hashlib import sha256

    proposed = []
    for file_path in input_files:
        base = os.path.splitext(os.path.basename(file_path))[0]
        if file_path.lower().endswith(".lif"):
            try:
                scenes = lif_scenes_to_process(file_path)
            except Exception as exc:
                raise RuntimeError(
                    f"Could not inspect Leica LIF scenes in '{file_path}': {exc}. "
                    "Segmentation has not started. Check the file and try again; "
                    "a slide scan must be opened in Slide scanner mode."
                ) from exc
            if not scenes:
                # This is a slide-scanner LIF, handled by the ROI converter.
                continue
            if len(scenes) == 1:
                proposed.append((file_path, scenes[0][0], base))
            else:
                for scene_index, scene_name in scenes:
                    safe = _sanitize_scene_name(scene_name)
                    proposed.append((
                        file_path, scene_index,
                        f"{base}__{safe}" if safe else base,
                    ))
        else:
            proposed.append((file_path, None, base))

    counts = Counter(name.casefold() for _, _, name in proposed)
    # Reserve all unique legacy names before creating suffixed names.
    used = {name.casefold() for _, _, name in proposed
            if counts[name.casefold()] == 1}
    planned = []
    for file_path, scene_index, name in proposed:
        if counts[name.casefold()] == 1:
            planned.append((file_path, scene_index, name))
            continue
        relative = os.path.relpath(file_path, input_root).replace(os.sep, "/")
        source_id = sha256(relative.encode("utf-8", "surrogateescape")).hexdigest()[:12]
        suffix = f"__source_{source_id}"
        if scene_index is not None:
            suffix += f"_scene{int(scene_index) + 1}"
        candidate_base = f"{name}{suffix}"
        candidate = candidate_base
        number = 2
        while candidate.casefold() in used:
            candidate = f"{candidate_base}_{number}"
            number += 1
        used.add(candidate.casefold())
        planned.append((file_path, scene_index, candidate))
        print(f"  [NAME] Duplicate sample name '{name}': "
              f"'{relative}' will be saved as '{candidate}'.")
    if return_collisions:
        return planned, any(count > 1 for count in counts.values())
    return planned


def _brightfield_pixels(data: np.ndarray, axes_meta: str = "") -> np.ndarray:
    """Read brightfield as YX grayscale or YXC RGB without changing pixel values."""
    if data.ndim == 2:
        return data
    if data.ndim != 3:
        raise ValueError("Brightfield slide-scanner input must be a 2D grayscale or RGB TIFF")
    axes = axes_meta.upper()
    if "C" in axes and data.shape[axes.index("C")] in (1, 3, 4):
        channel_axis = axes.index("C")
    elif "S" in axes and data.shape[axes.index("S")] in (1, 3, 4):
        channel_axis = axes.index("S")
    elif data.shape[0] in (1, 3, 4):
        channel_axis = 0
    elif data.shape[-1] in (1, 3, 4):
        channel_axis = 2
    else:
        raise ValueError("Brightfield slide-scanner input needs one gray or three RGB channels")
    channels = np.moveaxis(data, channel_axis, -1)
    if channels.shape[-1] == 1:
        return channels[..., 0]
    return channels[..., :3]


def _brightfield_gray(data: np.ndarray, axes_meta: str = "") -> np.ndarray:
    """Return native-brightness grayscale from a slide-scanner RGB or gray TIFF."""
    channels = _brightfield_pixels(data, axes_meta)
    if channels.ndim == 2:
        return channels
    # Limit temporary memory for full-resolution ROI exports. The original
    # color TIFF is retained; only this single-channel working copy is gray.
    opencv_dtype = channels.dtype.type in (np.uint8, np.uint16, np.float32)
    gray = np.empty(channels.shape[:2], dtype=channels.dtype if opencv_dtype else np.float64)
    for row in range(0, gray.shape[0], 1024):
        rgb = channels[row:row + 1024]
        if opencv_dtype:
            gray[row:row + 1024] = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY)
        else:
            gray[row:row + 1024] = rgb @ np.array([0.299, 0.587, 0.114])
    return gray


def _labelled_tiff_channels(data, axes):
    """Return C/S channels in TIFF order, projected along Z."""
    # Generic TIFF pages (Q/I) still use the historical shape heuristic.
    layout = tiff_axes_index(data.shape, axes)
    if layout is None:
        return None
    axes, index = layout
    data = data[index]
    if "Z" in axes:
        data = data.max(axis=axes.index("Z"))
        axes = axes.replace("Z", "")
    order = [i for i, axis in enumerate(axes) if axis in "CS"]
    order.extend((axes.index("Y"), axes.index("X")))
    data = data.transpose(order)
    return data.reshape((-1, *data.shape[-2:]))


def save_raw_split_tiffs(file_path, output_subfolder, base_name, lif_scene=None,
                         brightfield=False):
    """
    Split a multi-channel (and optionally multi-Z) microscopy file into
    one 2D TIFF per channel.  Z-stacks are collapsed via max intensity
    projection (MIP) before saving — CellMatchR does not do 3D analysis.

    For .lif files, `lif_scene` selects which image (scene) inside the
    container to read; if None, the largest-area image is used.
    """
    split_tiff_paths = {}

    if file_path.lower().endswith(".lif"):
        try:
            from readlif.reader import LifFile
        except ImportError:
            raise ImportError(
                "Reading Leica .lif files requires the 'readlif' package. "
                "Install it with:  pip install readlif"
            )

        lif = LifFile(file_path)
        if lif_scene is not None:
            img = lif.get_image(int(lif_scene))
        else:
            img = _pick_main_lif_image(lif)
        if img is None:
            raise ValueError(f"No images found in LIF file: {file_path}")

        num_channels = int(img.channels)
        num_z = max(int(img.nz), 1)
        print(f"    LIF image: '{img.name}', "
              f"X={int(img.dims.x)} Y={int(img.dims.y)} "
              f"Z={num_z} channels={num_channels}")
        if num_z > 1:
            print("    Z-stack detected — applying max intensity projection per channel")

        for ch_index in range(num_channels):
            frames = [np.asarray(img.get_frame(z=z, t=0, c=ch_index))
                      for z in range(num_z)]
            ch = frames[0] if num_z == 1 else np.max(np.stack(frames, axis=0), axis=0)
            ch = np.squeeze(ch)
            while ch.ndim > 2:
                ch = np.max(ch, axis=0)
            _save_split_tiff(ch, ch_index,
                             output_subfolder, base_name, split_tiff_paths)

    elif file_path.lower().endswith(".nd2"):
        try:
            import nd2
        except ImportError:
            raise ImportError(
                "Reading Nikon .nd2 files requires the 'nd2' package. "
                "Install it with:  pip install nd2"
            )
        with nd2.ND2File(file_path) as f:
            axes = "".join(f.sizes.keys())   # ordered dim labels, e.g. 'TCZYX'
            data = f.asarray()
        _split_array_by_channel(data, axes, output_subfolder, base_name,
                                split_tiff_paths, label="ND2")

    elif file_path.lower().endswith((".oib", ".oif")):
        try:
            from oiffile import OifFile
        except ImportError:
            raise ImportError(
                "Reading Olympus .oib/.oif files requires the 'oiffile' package. "
                "Install it with:  pip install oiffile"
            )
        with OifFile(file_path) as oif:
            data = oif.asarray()
            axes = oif.axes
        _split_array_by_channel(data, axes, output_subfolder, base_name,
                                split_tiff_paths, label="OIF/OIB")

    elif file_path.lower().endswith(".czi"):
        with CziFile(file_path) as czi:
            data = czi.asarray()
            axes = czi.axes
            c_axis = axes.find("C")
            z_axis = axes.find("Z")

        print(f"    CZI axes: {axes}, shape: {data.shape}")

        if c_axis == -1:
            # No explicit C axis — treat whole array as single channel after MIP
            ch = np.squeeze(data)
            while ch.ndim > 2:
                ch = np.max(ch, axis=0)
            print(f"    No C axis — single channel after MIP: shape={ch.shape}")
            _save_split_tiff(ch, 0, output_subfolder, base_name, split_tiff_paths)
        else:
            num_channels = data.shape[c_axis]
            num_z = data.shape[z_axis] if z_axis != -1 else 1
            print(f"    Channels: {num_channels}, Z-slices: {num_z}")
            if num_z > 1:
                print(f"    Z-stack detected — applying max intensity projection per channel")
            for ch_index in range(num_channels):
                ch = np.take(data, ch_index, axis=c_axis)
                ch = np.squeeze(ch)
                while ch.ndim > 2:      # MIP over Z and any remaining singleton dims
                    ch = np.max(ch, axis=0)
                _save_split_tiff(ch, ch_index, output_subfolder, base_name, split_tiff_paths)

    elif file_path.lower().endswith((".tif", ".tiff")):
        with tifffile.TiffFile(filesystem_path(file_path)) as tif:
            data = tif.asarray()
            axes_meta = (tif.series[0].axes if tif.series else "").upper()

        print(f"    TIFF shape: {data.shape}, axes metadata: '{axes_meta or 'none'}'")

        if brightfield:
            native_gray = _brightfield_gray(data, axes_meta)
            print("    Brightfield: combining native RGB into one visible gray channel; "
                  "model inversion happens only during prediction")
            _save_split_tiff(native_gray, 0, output_subfolder, base_name, split_tiff_paths,
                             source_dtype=data.dtype)
            return split_tiff_paths

        if "T" in axes_meta and len(axes_meta) == data.ndim:
            time_axis = axes_meta.index("T")
            data = np.take(data, 0, axis=time_axis)
            axes_meta = axes_meta.replace("T", "", 1)
            print("    Using the first TIFF timepoint")
        labelled_channels = _labelled_tiff_channels(data, axes_meta)
        if labelled_channels is not None:
            for ch_index, channel in enumerate(labelled_channels):
                _save_split_tiff(channel, ch_index, output_subfolder,
                                 base_name, split_tiff_paths)

        elif data.ndim == 2:
            # (Y, X) — single channel, no Z
            _save_split_tiff(data, 0, output_subfolder, base_name, split_tiff_paths)

        elif data.ndim == 3:
            has_z = "Z" in axes_meta
            has_c = "C" in axes_meta

            if has_z and not has_c:
                # (Z, Y, X) — single-channel Z-stack → MIP
                print(f"    Single-channel Z-stack ({data.shape[0]} slices) — applying MIP")
                _save_split_tiff(np.max(data, axis=0), 0,
                                 output_subfolder, base_name, split_tiff_paths)

            elif has_c:
                # Metadata tells us where C is
                c_pos = axes_meta.find("C")
                num_channels = data.shape[c_pos]
                print(f"    Multi-channel TIFF ({num_channels} channels, axis {c_pos})")
                for ch_index in range(num_channels):
                    cd = np.take(data, ch_index, axis=c_pos)
                    _save_split_tiff(cd, ch_index, output_subfolder, base_name, split_tiff_paths)

            elif data.shape[0] <= 10:
                # No metadata: small first dim → treat as channels (C, Y, X)
                print(f"    Interpreting as channel-first: C={data.shape[0]}, Y, X")
                for ch_index in range(data.shape[0]):
                    _save_split_tiff(data[ch_index], ch_index,
                                     output_subfolder, base_name, split_tiff_paths)

            elif data.shape[-1] <= 10:
                # No metadata: small last dim → treat as channels (Y, X, C)
                print(f"    Interpreting as channel-last: Y, X, C={data.shape[-1]}")
                for ch_index in range(data.shape[-1]):
                    _save_split_tiff(data[..., ch_index], ch_index,
                                     output_subfolder, base_name, split_tiff_paths)

            else:
                # Large first dim, no metadata → assume Z-stack, single channel
                print(f"    Large first dim ({data.shape[0]}) — treating as Z-stack, applying MIP")
                _save_split_tiff(np.max(data, axis=0), 0,
                                 output_subfolder, base_name, split_tiff_paths)

        elif data.ndim == 4:
            # Multi-channel Z-stack: determine C and Z positions
            if "C" in axes_meta and "Z" in axes_meta:
                c_pos = axes_meta.find("C")
                z_pos = axes_meta.find("Z")
            else:
                # Heuristic: smaller of first two dims = C, larger = Z
                c_pos, z_pos = (0, 1) if data.shape[0] <= data.shape[1] else (1, 0)

            num_channels = data.shape[c_pos]
            num_z        = data.shape[z_pos]
            print(f"    4D TIFF — {num_channels} channels, {num_z} Z-slices — applying MIP per channel")

            for ch_index in range(num_channels):
                ch = np.take(data, ch_index, axis=c_pos)   # (Z, Y, X) or similar
                channel_data = _mip(ch)
                _save_split_tiff(channel_data, ch_index, output_subfolder, base_name, split_tiff_paths)

        else:
            raise ValueError(
                f"Unsupported image shape: {data.shape} (ndim={data.ndim}). "
                "Expected 2D, 3D, or 4D array."
            )

    return split_tiff_paths


def prepare_prediction_channels(file_path, output_subfolder, base_name, lif_scene,
                                brightfield, use_microsam2=False, *, native_color=False,
                                channel_mapping=None):
    """Keep original stain colors available to the model and save gray for measurement."""
    if channel_mapping:
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(dir=filesystem_path(output_subfolder)) as staging:
            source = save_raw_split_tiffs(file_path, staging, base_name, lif_scene=lif_scene)
            channels = {index: source[channel_mapping.get(str(index), index)] for index in source}
            for index, path in channels.items():
                target = filesystem_path(os.path.join(output_subfolder, f"{base_name}_split_ch{index}.tif"))
                os.replace(path, target)
                channels[index] = target
            return channels, None
    if not (brightfield and (use_microsam2 or native_color)):
        return save_raw_split_tiffs(file_path, output_subfolder, base_name,
                                   lif_scene=lif_scene, brightfield=brightfield), None
    with tifffile.TiffFile(filesystem_path(file_path)) as tif:
        native = _brightfield_pixels(tif.asarray(), tif.series[0].axes)
    gray = _brightfield_gray(native, "YXS")
    paths = {}
    _save_split_tiff(gray, 0, output_subfolder, base_name, paths, source_dtype=native.dtype)
    return paths, native


def save_segmentation_tiff(output_path, result):
    """Publish a complete prediction TIFF, using ImageJ format when possible."""
    output_path = filesystem_path(output_path)
    max_label = int(result.max())
    print(f"    Max label in result: {max_label}")
    imagej = max_label <= 65535
    if not imagej:
        print("    [WARNING] More than 65535 objects. Saving as uint32 TIFF.")
    temporary = filesystem_path(os.path.join(
        os.path.dirname(output_path), f".prediction-{uuid4().hex}.tif"))
    try:
        imwrite(temporary, result.astype(np.uint16 if imagej else np.uint32),
                photometric="minisblack", imagej=imagej)
        verify_written_prediction(temporary, result.shape)
        os.replace(temporary, output_path)
    finally:
        try:
            os.unlink(temporary)
        except OSError:
            pass




# =============================================================================
# FINAL QC PNG OUTPUT
# =============================================================================

def make_final_qc_overlay(raw_image, label_image, output_png_path, downsample=4):
    """
    Save a full-image PNG showing the raw channel image with predicted ROI boundaries.
    This runs independently of TEST_RUN/debug mode.
    """
    print(f"    Creating final QC overlay PNG: {output_png_path}")

    if downsample < 1:
        downsample = 1

    raw_small = raw_image[::downsample, ::downsample]
    label_small = label_image[::downsample, ::downsample]

    raw_u8 = robust_percentile_normalize_to_uint8(
        raw_small,
        p_low=0.5,
        p_high=99.8
    )

    rgb = np.stack([raw_u8, raw_u8, raw_u8], axis=-1)

    boundaries = find_boundaries(label_small > 0, mode="outer")

    # Red ROI boundaries
    rgb[boundaries, 0] = 255
    rgb[boundaries, 1] = 0
    rgb[boundaries, 2] = 0

    _save_png(output_png_path, rgb)
    print(f"    Saved final QC overlay PNG: {output_png_path}")


def make_final_qc_mask_png(label_image, output_png_path, downsample=4):
    """
    Save a simple binary ROI mask PNG.
    This is useful because Fiji/ImageJ can display label TIFFs poorly when there are many objects.
    """
    print(f"    Creating final binary ROI mask PNG: {output_png_path}")

    if downsample < 1:
        downsample = 1

    label_small = label_image[::downsample, ::downsample]
    mask_png = ((label_small > 0) * 255).astype(np.uint8)

    _save_png(output_png_path, mask_png)
    print(f"    Saved final binary ROI mask PNG: {output_png_path}")


# =============================================================================
# MODEL CACHE RECOVERY
# =============================================================================

def _restore_cached_microsam_decoder(model_type: str) -> None:
    """Restore an older CellMatchR backup only if it matches Micro-SAM's registry."""
    from pathlib import Path
    import shutil
    from tempfile import TemporaryDirectory

    from micro_sam import util
    from pooch.hashes import hash_matches

    registry = util.models()
    name = f"{model_type}_decoder"
    expected = registry.registry.get(name)
    if expected is None:
        return
    decoder = Path(filesystem_path(registry.abspath / name))
    backup = decoder.with_name(f"{name}.bak")
    if not backup.is_file() or (decoder.is_file() and hash_matches(decoder, expected)):
        return

    # The old key-renaming step changed the bytes in the download cache.
    # Micro-SAM selects the appropriate decoder architecture during loading.
    with TemporaryDirectory(dir=decoder.parent, prefix=f".{name}-") as staging:
        pending = Path(staging) / name
        shutil.copyfile(backup, pending)
        if hash_matches(pending, expected):
            pending.replace(decoder)
            print(f"[INFO] Restored the original cached decoder for '{model_type}'.")


def load_microsam_model(model_type, device, checkpoint=None):
    """Prepare the selected Micro-SAM model for prediction or filter calibration."""
    if checkpoint:
        from cellmatchr.retraining import microsam_architecture
        model_type = microsam_architecture(checkpoint)
    else:
        from cellmatchr.model_download import (enable_mobile_sam, fetch_microsam_weight,
                                                microsam_weights)
        enable_mobile_sam(model_type)
        _restore_cached_microsam_decoder(model_type)
        registry, names = microsam_weights(model_type)
        print(f"[MODEL] Checking Micro-SAM weights for {model_type}. "
              "Missing files download on first use.", flush=True)
        for name in names:
            fetch_microsam_weight(registry, name)

    try:
        predictor, segmenter = micro_sam.automatic_segmentation.get_predictor_and_segmenter(
            model_type=model_type, device=device, checkpoint=checkpoint or None)
    except (KeyError, RuntimeError) as exc:
        if checkpoint or "decoder.samplers." not in str(exc):
            raise
        raise RuntimeError(f"Micro-SAM could not load the {model_type} decoder. "
                           "Update the cellmatchr environment using environment.yml.") from exc
    print("[MODEL] Micro-SAM weights ready. Generating predictions…", flush=True)
    return predictor, segmenter


# =============================================================================
# RUN PROGRESS  (lets the GUI offer "Continue a previous run")
# =============================================================================

RUN_PROGRESS_FILENAME = "_run_progress.json"
CHANNEL_MODEL_GROUP = None
CHANNEL_MODEL_PROFILES = {}
INTERACTIVE_CHANNEL_CHECK = False
PROJECT_CHANNEL_NAMES = ()
CONFIRM_LEGACY_SETTINGS = False


def _channel_answer(request):
    print(PROMPT_PREFIX + json.dumps(request, ensure_ascii=True), flush=True)
    answer = json.loads(sys.stdin.readline() or "null")
    if answer is None:
        raise RuntimeError("Channel check cancelled before segmentation.")
    return answer


def _prepare_channel_report(work_items, channels):
    report = inspect_channels(
        work_items, channels, PROJECT_CHANNEL_NAMES,
        brightfield=INPUT_TYPE == "vsi" and SLIDE_SIGNAL_TYPE == "brightfield",
    )
    previous = read_channel_report(MAIN_OUTPUT_FOLDER) if RESUME else {}
    options = report["reference_options"]
    reference = previous.get("reference")
    if reference and reference[0] is not None and previous["channels"] == report["channels"]:
        classify_channels(report, reference)
    elif len(options) > 1:
        if not INTERACTIVE_CHANNEL_CHECK:
            raise ValueError("Channel layouts are tied. Open Step 3 to choose the reference layout.")
        choice = _channel_answer({"kind": "reference", "options": options})
        if not isinstance(choice, int) or not 0 <= choice < len(options):
            raise ValueError("Choose a reference channel layout before segmenting.")
        classify_channels(report, options[choice])

    old_items = {item["sample"]: item for item in previous.get("samples", [])}
    review = []
    for item in report["samples"]:
        prior = old_items.get(item["sample"], {})
        same_layout = (prior and prior["count"] == item["count"] and prior["names"] == item["names"]
                       and prior["mapping"] == item["mapping"] and previous["reference"] == report["reference"])
        if prior and not same_layout and not (prior["error"] or item["error"]):
            raise ValueError("The channel layout differs from the saved run. Start a new run to keep existing masks.")
        if same_layout and "include" in prior:
            item["include"] = prior["include"]
        if item["missing"] or item["error"]:
            item["skip"] = True
        elif item["different_identity"]:
            if same_layout and prior.get("confirmed"):
                item["confirmed"] = True
            else:
                review.append(item)

    if review:
        confirmed = (_channel_answer({"kind": "mapping", "report": report, "items": review})
                     if INTERACTIVE_CHANNEL_CHECK else [])
        for item in review:
            item["confirmed"] = item["sample"] in confirmed
            item["skip"] = not item["confirmed"]

    # Older masks have no channel-mapping record. Leave them where they are
    # and require a new run rather than attaching different raw data to them.
    if RESUME:
        for item in report["samples"]:
            prior = old_items.get(item["sample"], {})
            folder = os.path.join(MAIN_OUTPUT_FOLDER, item["sample"])
            if item["mapping"] and not prior.get("confirmed") and os.path.isdir(filesystem_path(folder)):
                if any("_predict_original_ch" in name for name in os.listdir(filesystem_path(folder))):
                    item["skip"] = True
                    item["reason"] = "Start a new run to apply this mapping to existing masks"

    write_channel_report(MAIN_OUTPUT_FOLDER, report)
    print(f"[CHANNELS] {channel_summary(report)}. {ACQUISITION_NOTE}", flush=True)
    for item in report["samples"]:
        if item.get("skip"):
            reason = item.get("reason") or item["error"] or (
                "missing prediction channels " + ", ".join(map(str, item["missing"]))
                if item["missing"] else "channel mapping was not confirmed")
            print(f"  [SKIP] {sample_label(item)}: {reason}", flush=True)
        elif item["different_count"] and "include" not in item:
            print(f"  [WARNING] {sample_label(item)}: confirm before Review or Analysis.", flush=True)
    return report


def _run_progress_path(out_dir: str) -> str:
    return filesystem_path(os.path.join(out_dir, RUN_PROGRESS_FILENAME))


def _group_progress_filename(index):
    return f"_run_progress_model_group_{index}.json"


def _read_progress(path):
    try:
        with open(path, encoding="utf-8") as source:
            return json.load(source)
    except FileNotFoundError:
        return {}


def _prediction_preprocess(backend, brightfield, profile):
    if backend == "microsam2":
        mode = profile.get("seg_microsam2_preprocess_mode", MICROSAM2_PREPROCESS_MODE)
        return preprocessing_name(brightfield, mode)
    return profile.get("seg_preprocess_mode", PREPROCESS_MODE)


def _run_identity() -> dict:
    """Settings that must stay fixed when continuing one segmentation run."""
    identity = {
        "backend": SEG_BACKEND,
        "model": (MICROSAM2_MODEL if SEG_BACKEND == "microsam2" else
                  MODEL_TYPE if SEG_BACKEND == "microsam" else
                  CELLPOSE_VARIANT if SEG_BACKEND == "cellpose" else "2D_versatile_fluo"),
        "preprocess": (preprocessing_name(SLIDE_SIGNAL_TYPE == "brightfield", MICROSAM2_PREPROCESS_MODE)
                       if SEG_BACKEND == "microsam2" else PREPROCESS_MODE),
        "channels": list(CHANNELS_TO_PREDICT),
    }
    if CHANNEL_MODEL_PROFILES:
        identity["channel_models"] = recorded_channel_models(CHANNEL_MODEL_PROFILES)
    if SLIDE_SIGNAL_TYPE == "brightfield":
        identity["slide_signal_type"] = "brightfield"
    chosen = {"microsam": CUSTOM_MODEL_PATH,
              "microsam2": MICROSAM2_MODEL_PATH,
              "cellpose": CELLPOSE_MODEL_PATH,
              "stardist": STARDIST_MODEL_PATH}.get(SEG_BACKEND)
    if chosen:
        identity["custom_model"] = os.path.abspath(chosen)
    return identity


def _current_prediction_settings(grouped_profiles=None):
    # Snapshot the effective values, including defaults when running the
    # script directly, before per-channel filters modify the worker globals.
    settings = {
        "input_type": INPUT_TYPE,
        "slide_signal_type": SLIDE_SIGNAL_TYPE,
        "seg_channels": ",".join(map(str, CHANNELS_TO_PREDICT)),
        "seg_backend": SEG_BACKEND,
        "seg_model_type": MODEL_TYPE,
        "seg_microsam2_model": MICROSAM2_MODEL,
        "seg_microsam2_model_path": MICROSAM2_MODEL_PATH,
        "seg_preprocess_mode": PREPROCESS_MODE,
        "seg_microsam2_preprocess_mode": MICROSAM2_PREPROCESS_MODE,
        "seg_custom_model_path": CUSTOM_MODEL_PATH,
        "seg_cellpose_variant": CELLPOSE_VARIANT,
        "seg_cellpose_model_path": CELLPOSE_MODEL_PATH,
        "seg_stardist_model_path": STARDIST_MODEL_PATH,
        "seg_cellpose_diameter": CELLPOSE_DIAMETER,
        "seg_cellpose_flow_threshold": CELLPOSE_FLOW_THRESHOLD,
        "seg_cellpose_cellprob_threshold": CELLPOSE_CELLPROB_THRESHOLD,
        "seg_per_channel_models": CHANNEL_MODEL_PROFILES,
        "seg_min_object_size": MIN_OBJECT_SIZE,
        "seg_max_object_size": MAX_OBJECT_SIZE,
        "seg_max_ratio": MAX_MAJOR_MINOR_RATIO,
        "seg_raw_mean_min": RAW_MEAN_MIN,
        "seg_raw_mean_max": RAW_MEAN_MAX,
        "seg_per_channel_filters_enabled": PER_CHANNEL_FILTERS_ENABLED,
        "seg_per_channel_filters": PER_CHANNEL_FILTERS if PER_CHANNEL_FILTERS_ENABLED else {},
        "seg_tile_h": TILE_SHAPE_2D[0],
        "seg_tile_w": TILE_SHAPE_2D[1],
        "seg_halo_h": HALO_2D[0],
        "seg_halo_w": HALO_2D[1],
        "seg_test_run": TEST_RUN,
        "seg_skip_subdirs": SKIP_SUBDIRS,
    }
    if grouped_profiles is not None:
        settings["seg_per_channel_models_enabled"] = True
        settings["seg_per_channel_models"] = grouped_profiles
    return prediction_settings(settings)


def _check_resume_identity(out_dir: str) -> None:
    """Prevent a new method from silently adding masks to an existing run."""
    if not RESUME or saved_run_settings(out_dir, CHANNEL_MODEL_GROUP) is not None:
        return
    progress_path = _run_progress_path(out_dir)
    if not os.path.isfile(progress_path):
        print("[WARNING] This earlier run has no method record. Continue only "
              "with its original settings; otherwise start a new run.")
        return  # Older projects did not record method settings.
    import json as _json
    with open(progress_path) as f:
        previous = _json.load(f)
    identity = previous.get("run_identity")
    if identity is None:
        print("[WARNING] This earlier run has no method record. Continue only "
              "with its original settings; otherwise start a new run.")
    if identity is not None and identity != _run_identity():
        raise ValueError(
            "This segmentation folder was created with different method or "
            "channel settings. Select that run's original settings, or start "
            "a new segmentation run."
        )


def _input_source_record(input_root: str, input_files, work_items,
                         project_root: str | None = None,
                         input_type: str = "czi") -> dict:
    """Record file/scene identity without hashing multi-gigabyte images."""
    def relative(path):
        return os.path.relpath(path, input_root).replace(os.sep, "/")

    # An external converter export cannot be paired to an in-project ROI
    # folder automatically, so retain 'unknown' rather than call it direct.
    converter_run = None if input_type == "vsi" else ""
    if project_root:
        # Resolve symlinks before pairing an export with this project's ROI
        # masks. An exports link pointing elsewhere is an unknown source.
        try:
            relative_root = os.path.relpath(
                os.path.realpath(input_root), os.path.realpath(project_root))
        except ValueError:  # Different drives on Windows.
            relative_root = ".."
        parts = relative_root.replace(os.sep, "/").split("/")
        if ((parts[0] == "VSI_Converted_TIFF"
             or parts[0].startswith("VSI_Converted_TIFF_"))
                and (len(parts) == 1 or parts[1:] == ["exports"])):
            converter_run = parts[0]

    # Direct-read segmentation skips slide-scanner LIFs. Changes to those
    # unrelated files must not prevent continuing a confocal run.
    used_files = {path for path, _scene, _name in work_items}
    return {
        "converter_run": converter_run,
        "files": sorted(
            ({"path": relative(path), "size_bytes": os.stat(path).st_size}
             for path in input_files if path in used_files),
            key=lambda entry: entry["path"],
        ),
        "samples": sorted(
            ({"path": relative(path), "scene_index": scene,
              "sample_name": name}
             for path, scene, name in work_items),
            key=lambda entry: (entry["path"],
                               -1 if entry["scene_index"] is None
                               else entry["scene_index"]),
        ),
    }


def _check_resume_sources(out_dir: str, sources: dict,
                          has_name_collisions: bool = False) -> None:
    """A continued run must use the same inputs and assigned sample names."""
    if not RESUME:
        return
    progress_path = _run_progress_path(out_dir)
    if not os.path.isfile(progress_path):
        if has_name_collisions:
            raise ValueError(
                "This older run has no input-source record, and current input "
                "files would share a sample name. Start a new run to keep "
                "their masks separate."
            )
        print("[WARNING] This earlier run has no input-source record. Continue "
              "only with its original input files; otherwise start a new run.")
        return
    import json as _json
    with open(progress_path) as source:
        previous = _json.load(source)
    recorded = previous.get("input_sources")
    if recorded is None:
        if has_name_collisions:
            raise ValueError(
                "This older run has no input-source record, and current input "
                "files would share a sample name. Start a new run to keep "
                "their masks separate."
            )
        print("[WARNING] This earlier run has no input-source record. Continue "
              "only with its original input files; otherwise start a new run.")
        return
    if recorded != sources and isinstance(recorded, dict):
        # Older runs recorded these metadata files as skipped inputs. Only
        # drop those entries so real source and scene checks still apply.
        skipped = set(previous.get("skipped", ()))
        sidecars = {item["path"] for item in recorded.get("samples", ())
                    if item["sample_name"] in skipped and is_appledouble_sidecar(item["path"])}
        if sidecars:
            recorded = {**recorded, **{
                key: [item for item in recorded[key] if item["path"] not in sidecars]
                for key in ("files", "samples")
            }}
    if recorded != sources:
        raise ValueError(
            "The input files or Leica scenes differ from the previous run. "
            "Return to the original input folder, or start a new segmentation "
            "run so existing masks stay associated with their source images."
        )


def _check_new_run_output(out_dir: str, channels=None) -> None:
    """Keep a new run from overwriting masks and their validation in place."""
    if RESUME or not os.path.isdir(out_dir):
        return
    with os.scandir(out_dir) as samples:
        for sample in samples:
            if not sample.is_dir() or sample.name.startswith((".", "DEBUG")):
                continue
            with os.scandir(sample.path) as items:
                for item in items:
                    if (item.is_file() and "_predict_original_ch" in item.name
                            and item.name.lower().endswith((".tif", ".tiff"))
                            and (channels is None or prediction_channel(item.name) in channels)):
                        raise RuntimeError(
                            "This segmentation folder already contains prediction "
                            "masks. Start a new run in a different folder, or use "
                            "Continue a previous run with its original settings."
                        )


def _write_run_progress(out_dir, total, completed, finished, channels=None,
                        input_sources=None, skipped=(), *, completed_channels=None):
    """Save channel checkpoints and the image totals used by the launcher."""
    import datetime as _dt
    try:
        os.makedirs(filesystem_path(out_dir), exist_ok=True)
        data = {
            "total": int(total),
            "completed": sorted(completed),
            "n_completed": len(completed),
            "finished": bool(finished),
            "channels": channels if channels is not None else [],
            "run_identity": _run_identity(),
            "input_sources": input_sources,
            "updated_at": _dt.datetime.now().isoformat(timespec="seconds"),
        }
        if skipped:
            data.update(skipped=sorted(skipped), n_skipped=len(skipped))
        if completed_channels is not None:
            data["completed_channels"] = completed_channels
        write_json_atomically(_run_progress_path(out_dir), data)
    except Exception as exc:
        if completed_channels is not None:
            raise RuntimeError(f"Could not save the segmentation channel checkpoint: {exc}") from exc
        print(f"  [WARNING] Could not write run progress: {exc}")


def _run_channel_model_groups(config, groups):
    """Process the whole image folder with one model profile at a time."""
    from datetime import datetime
    import json
    from pathlib import Path
    import subprocess
    from tempfile import TemporaryDirectory
    from time import sleep

    from cellmatchr.config import channel_model_passes, channel_model_run_identity
    from cellmatchr.legacy_cellpose import segmentation_command

    out = config["output_root_folder"]
    target = _run_progress_path(out)
    identity = channel_model_run_identity(config, groups)
    settings = _current_prediction_settings(identity["channel_models"])
    passes = channel_model_passes(groups)
    dry = DRY_RUN and not TEST_RUN

    history = [filesystem_path(os.path.join(out, _group_progress_filename(index)))
               for index in range(1, len(passes) + 1)]
    last = None
    eligible = set()
    verified_passes = set()
    brightfield = INPUT_TYPE == "vsi" and SLIDE_SIGNAL_TYPE == "brightfield"

    def update_progress():
        nonlocal last
        records = [_read_progress(path) for path in history]
        completed = set.intersection(*(set(item.get("completed", [])) for item in records))
        data = {"total": max(item.get("total", 0) for item in records),
                "completed": sorted(completed), "n_completed": len(completed),
                "finished": len(verified_passes) == len(passes) and all(item.get("finished") for item in records),
                "channels": identity["channels"], "run_identity": identity,
                "input_sources": next((item["input_sources"] for item in records if item.get("input_sources")), None)}
        skipped = set.union(*(set(item.get("skipped", [])) for item in records))
        if skipped:
            data.update(skipped=sorted(skipped), n_skipped=len(skipped))
        if data != last:
            write_json_atomically(target, {**data, "updated_at": datetime.now().isoformat(timespec="seconds")})
            last = data

    if not dry:
        _check_new_run_output(out)
        record = saved_run_settings(out)
        check_run_settings(out, settings, resume=RESUME, allow_legacy=CONFIRM_LEGACY_SETTINGS)
        os.makedirs(filesystem_path(out), exist_ok=True)
        previous = _read_progress(target) if RESUME else {}
        if (RESUME and record is None and previous.get("run_identity") is not None
                and previous["run_identity"] != identity):
            raise ValueError("The per-channel model assignments differ from the unfinished run. "
                             "Restore its settings before continuing.")
        files = find_input_files(ROOT_INPUT_FOLDER)
        work, collisions = _plan_work_items(files, ROOT_INPUT_FOLDER, return_collisions=True)
        if RESUME and previous.get("input_sources"):
            sources = _input_source_record(ROOT_INPUT_FOLDER, files, work,
                                           project_root=os.path.dirname(os.path.abspath(out)), input_type=INPUT_TYPE)
            _check_resume_sources(out, sources, has_name_collisions=collisions)
        report = _prepare_channel_report(work[:1] if TEST_RUN else work, identity["channels"])
        eligible = {item["sample"] for item in report["samples"] if not item.get("skip")}
        save_run_settings(out, settings, ROOT_INPUT_FOLDER, PROJECT_OUTPUT_FOLDER, resume=RESUME)
        update_progress()

    failed = False
    with TemporaryDirectory(prefix="cellmatchr-model-groups-") as scratch:
        for index, profiles in enumerate(passes, 1):
            prior = _read_progress(history[index - 1]) if RESUME and not dry else {}
            channel_list = ",".join(map(str, profiles))
            receipts = prior.get("completed_channels", {})
            if prior.get("finished") and eligible and all(
                prediction_is_current(
                    prediction_mask_path(out, sample, ch,
                                         _prediction_preprocess(profile["seg_backend"], brightfield, profile)),
                    receipts.get(sample, {}).get(str(ch)),
                )
                for sample in eligible for ch, profile in profiles.items()
            ):
                print(f"[RESUME] Model group {index} already finished (channels {channel_list}).", flush=True)
                verified_passes.add(index)
                update_progress()
                continue
            profile = next(iter(profiles.values()))
            job = {**config, **profile, "seg_channels": channel_list,
                   "seg_per_channel_models_enabled": False, "seg_per_channel_models": profiles,
                   "seg_resume": bool(prior or (RESUME and saved_run_settings(out, index)))}
            path = str(Path(scratch) / f"group-{index}.json")
            write_json_atomically(path, job)
            print(f"\n[MODEL] Group {index} of {len(passes)} · {profile['seg_backend']} · "
                  f"channels {channel_list} · processing the full image folder", flush=True)
            cmd, env = segmentation_command(__file__, path, job)
            flags = ["--channel-model-group", str(index)]
            if not dry and (CONFIRM_LEGACY_SETTINGS or (record and record.get("legacy_confirmed"))):
                flags.append("--confirm-legacy-settings")
            with subprocess.Popen(cmd + flags,
                                  env=dict(env, PYTHONUNBUFFERED="1")) as process:
                try:
                    while process.poll() is None:
                        if not dry:
                            update_progress()
                        sleep(0.5)
                except BaseException:
                    process.terminate()
                    raise
            if process.returncode:
                failed = True
            else:
                verified_passes.add(index)
            if not dry:
                update_progress()
    return int(failed or (not dry and not last["finished"]))


# =============================================================================
# MAIN
# =============================================================================

def _plan_pending_predictions(work_items, channel_preprocessing, skipped):
    """Adopt valid legacy masks and plan only channels needing prediction."""
    previous = _read_progress(_run_progress_path(MAIN_OUTPUT_FOLDER)) if RESUME else {}
    saved = previous.get("completed_channels", {})
    legacy = RESUME and "completed_channels" not in previous
    receipts, pending, failures = {}, {}, set()
    for _, _, sample in work_items:
        if sample in skipped:
            continue
        remaining = []
        for channel, preprocess in channel_preprocessing.items():
            receipt = None
            if RESUME:
                path = prediction_mask_path(MAIN_OUTPUT_FOLDER, sample, channel, preprocess)
                raw_path = os.path.join(MAIN_OUTPUT_FOLDER, sample, f"{sample}_split_ch{channel}.tif")
                try:
                    receipt = recover_prediction(
                        path, raw_path, channel, saved.get(sample, {}).get(str(channel)), legacy=legacy)
                except (OSError, ValueError, RuntimeError) as exc:
                    if legacy and isinstance(exc, PermissionError):
                        raise
                    failures.add(sample)
                    print(f"  [ERROR] {sample} · channel {channel}: {exc}")
                    continue
            if receipt:
                receipts.setdefault(sample, {})[str(channel)] = receipt
            else:
                remaining.append(channel)
        if remaining and sample not in failures:
            pending[sample] = remaining
    return receipts, pending, failures


def main():
    with ExitStack() as resources:
        if not (DRY_RUN and not TEST_RUN):
            resources.enter_context(segmentation_run_lock(MAIN_OUTPUT_FOLDER, CHANNEL_MODEL_GROUP))
        return _run(resources)


def _prediction_models(resources, device):
    predictor = segmenter = cellpose_model = stardist_model = microsam2_model = None

    if SEG_BACKEND == "microsam2":
        microsam2_model = resources.enter_context(MicroSam2(MICROSAM2_MODEL_PATH or MICROSAM2_MODEL, device))
    elif SEG_BACKEND == "cellpose":
        print(f"Segmentation backend: Cellpose {CELLPOSE_VARIANT}")
        try:
            from cellpose import models as _cp_models
        except ImportError:
            print("[ERROR] The Cellpose-SAM backend requires the 'cellpose' package.\n"
                  "        Install it with:  pip install \"cellpose==4.1.1\"")
            sys.exit(1)
        if CELLPOSE_VARIANT == "cpsam":
            chosen_model = CELLPOSE_MODEL_PATH or "cpsam"
            if not CELLPOSE_MODEL_PATH:
                print("[MODEL] Preparing Cellpose-SAM weights. First use downloads them.",
                      flush=True)
        else:
            if CELLPOSE_MODEL_PATH:
                raise ValueError("Legacy Cellpose choices cannot use a Cellpose-SAM "
                                 "custom checkpoint; choose one model in Step 3.")
            chosen_model = os.environ.get("CELLMATCHR_LEGACY_CELLPOSE_MODEL_PATH", "")
            if not os.path.isfile(chosen_model):
                raise RuntimeError("The legacy Cellpose model is not prepared. "
                                   "Start the run from the CellMatchR app.")
        cellpose_model = _cp_models.CellposeModel(
            gpu=(device != "cpu"),
            pretrained_model=chosen_model)
        print("[MODEL] Cellpose weights ready. Generating predictions…", flush=True)
        if not CHANNEL_MODEL_PROFILES:
            print(f"  diameter={CELLPOSE_DIAMETER or 'auto'}  "
                  f"flow_threshold={CELLPOSE_FLOW_THRESHOLD}  "
                  f"cellprob_threshold={CELLPOSE_CELLPROB_THRESHOLD}")
    elif SEG_BACKEND == "stardist":
        from cellmatchr.stardist_runtime import StarDistRuntime
        stardist_model = resources.enter_context(StarDistRuntime(
            STARDIST_MODEL_PATH, check_device=ACCELERATION_LIMITS is not None))
        print("[MODEL] StarDist weights ready. Generating predictions…", flush=True)
        print("Segmentation backend: StarDist 2D")
    else:
        print(f"Segmentation backend: Micro-SAM (model {MODEL_TYPE})")
        predictor, segmenter = load_microsam_model(MODEL_TYPE, device, CUSTOM_MODEL_PATH)

    return predictor, segmenter, cellpose_model, stardist_model, microsam2_model


def _run(resources):
    global MIN_OBJECT_SIZE, MAX_OBJECT_SIZE, MAX_MAJOR_MINOR_RATIO, RAW_MEAN_MIN, RAW_MEAN_MAX
    is_dry_run = DRY_RUN and not TEST_RUN

    if not is_dry_run:
        group_channels = CHANNELS_TO_PREDICT if CHANNEL_MODEL_GROUP is not None else None
        _check_new_run_output(MAIN_OUTPUT_FOLDER, group_channels)
        settings = _current_prediction_settings()
        check_run_settings(MAIN_OUTPUT_FOLDER, settings, resume=RESUME,
                           allow_legacy=CONFIRM_LEGACY_SETTINGS, group=CHANNEL_MODEL_GROUP)
        _check_resume_identity(MAIN_OUTPUT_FOLDER)

    all_files = find_input_files(ROOT_INPUT_FOLDER)

    if not all_files:
        print("[ERROR] No input files found. Check that input_root_folder is set correctly.")
        sys.exit(1)

    # Expand LIF scenes and resolve duplicate sample names before any model or
    # output file is created. Pixel reading and processing remain unchanged.
    work_items, has_name_collisions = _plan_work_items(
        all_files, ROOT_INPUT_FOLDER, return_collisions=True)

    if not work_items:
        print("[ERROR] No confocal samples to segment. Slide-scanner LIF files "
              "belong in Step 2 -> Slide scanner; check the selected input folder.")
        sys.exit(1)

    input_sources = _input_source_record(
        ROOT_INPUT_FOLDER, all_files, work_items,
        project_root=os.path.dirname(os.path.abspath(MAIN_OUTPUT_FOLDER)),
        input_type=INPUT_TYPE)
    if not is_dry_run:
        _check_resume_sources(MAIN_OUTPUT_FOLDER, input_sources,
                              has_name_collisions=has_name_collisions)

    if TEST_RUN and work_items:
        work_items = work_items[:1]

    print(f"Found {len(all_files)} file(s) → {len(work_items)} sample(s) to process.")
    if is_dry_run:
        for file_path, lif_scene, base_name in work_items:
            scene = f" (LIF scene {lif_scene})" if lif_scene is not None else ""
            print(f"  [PLAN] {base_name}: {file_path}{scene}")
        print(f"  [PLAN] Requested channels: {CHANNELS_TO_PREDICT}")
        return 0

    report = (read_channel_report(MAIN_OUTPUT_FOLDER) if CHANNEL_MODEL_GROUP is not None
              else _prepare_channel_report(work_items, CHANNELS_TO_PREDICT))
    checks = {item["sample"]: item for item in report["samples"]}
    skipped = {name for _, _, name in work_items if checks[name].get("skip")}
    brightfield = INPUT_TYPE == "vsi" and SLIDE_SIGNAL_TYPE == "brightfield"
    channel_preprocessing = {
        channel: _prediction_preprocess(SEG_BACKEND, brightfield,
                                        CHANNEL_MODEL_PROFILES.get(str(channel), {}))
        for channel in CHANNELS_TO_PREDICT
    }
    if not channel_preprocessing:
        raise ValueError("Choose at least one prediction channel.")
    receipts, pending, failures = _plan_pending_predictions(work_items, channel_preprocessing, skipped)
    failures.update(item["sample"] for item in report["samples"] if item["error"])
    completed = {sample for sample, channels in receipts.items()
                 if len(channels) == len(channel_preprocessing) and sample not in failures}
    total = len(work_items)
    run_settings = save_run_settings(MAIN_OUTPUT_FOLDER, settings, ROOT_INPUT_FOLDER, PROJECT_OUTPUT_FOLDER,
                                     resume=RESUME, group=CHANNEL_MODEL_GROUP)
    use_channel_minimum = run_settings.get("microsam_per_channel_min_size", False)
    if (SEG_BACKEND == "microsam" and not use_channel_minimum and PER_CHANNEL_FILTERS_ENABLED
            and any(int(PER_CHANNEL_FILTERS.get(ch, {}).get("min_size", MIN_OBJECT_SIZE)) != MIN_OBJECT_SIZE
                    for ch in channel_preprocessing)):
        print("[WARNING] Resuming an older Micro-SAM run with its original shared generation minimum. "
              "Start a new run to apply each channel's minimum during generation.")

    def save_progress(finished=False):
        _write_run_progress(MAIN_OUTPUT_FOLDER, total, completed, finished,
                            CHANNELS_TO_PREDICT, input_sources, skipped,
                            completed_channels=receipts)

    if not pending:
        finished = not failures and bool(completed) and len(completed | skipped) == total
        save_progress(finished)
        if finished:
            print(f"[RESUME] Verified all channels for {len(completed)} image(s).")
        elif failures:
            print(f"[ERROR] Could not verify or segment {len(failures)} of {total} images.")
        else:
            print("[ERROR] No images are eligible for segmentation after checking channels.")
        return int(not finished)

    # Persist the migrated legacy records before replacing any masks. A retry
    # after this point only reuses channels with a receipt or saved review work.
    save_progress()

    device = torch_device(torch)
    print(f"Using device: {device}")

    monitor = baseline = acceleration = None
    metal_workers = []

    def metal_usage():
        usage = [worker.metal_memory for worker in metal_workers]
        return None if None in usage else sum(usage)

    def load_models(stack):
        models = _prediction_models(stack, device)
        if ACCELERATION_LIMITS is not None and device == "mps" and models[-1] is not None:
            worker = models[-1]
            metal_workers.append(worker)
            stack.callback(metal_workers.remove, worker)
        return models

    if ACCELERATION_LIMITS is not None:
        try:
            monitor = ResourceMonitor(
                ACCELERATION_LIMITS, "cpu" if SEG_BACKEND == "stardist" else device, torch,
                metal_usage=metal_usage if SEG_BACKEND == "microsam2" else None,
            )
            baseline = monitor.sample()
        except (ImportError, AttributeError, OSError, RuntimeError, ValueError) as exc:
            print(f"[ACCELERATION] Using one worker. Resource measurements unavailable: {exc}",
                  flush=True)

    models = load_models(resources)
    predictor, segmenter, cellpose_model, stardist_model, microsam2_model = models
    if baseline is not None and stardist_model is not None and stardist_model.cpu_only is not True:
        print("[ACCELERATION] Using one worker. StarDist's GPU memory cannot be tracked reliably.",
              flush=True)
        baseline = None
    if baseline is not None:
        acceleration = resources.enter_context(AdaptiveTileWorkers(
            monitor, baseline, models, load_models, _free_memory,
        ))

    model_generation_options = {}
    if SEG_BACKEND == "microsam" and CUSTOM_MODEL_PATH:
        from cellmatchr.retraining import registered_microsam_foreground_threshold
        tested_threshold = registered_microsam_foreground_threshold(
            CUSTOM_MODEL_PATH, PROJECT_OUTPUT_FOLDER)
        if tested_threshold is not None:
            model_generation_options["foreground_threshold"] = tested_threshold
            print(f"Micro-SAM tested foreground threshold: {tested_threshold:g}")

    for file_path, lif_scene, base_name in work_items:
        if base_name not in pending:
            continue
        remaining = pending[base_name]
        print(f"\n--- Planning for: {base_name} ---")
        print(f"Input file: {file_path}"
              + (f"  [LIF scene {lif_scene}]" if lif_scene is not None else ""))

        output_subfolder = os.path.join(MAIN_OUTPUT_FOLDER, base_name)

        _saved_filters = (MIN_OBJECT_SIZE, MAX_OBJECT_SIZE,
                          MAX_MAJOR_MINOR_RATIO, RAW_MEAN_MIN, RAW_MEAN_MAX)
        try:
            os.makedirs(filesystem_path(output_subfolder), exist_ok=True)

            split_tiff_paths, native_brightfield = prepare_prediction_channels(
                file_path,
                output_subfolder,
                base_name,
                lif_scene=lif_scene,
                brightfield=brightfield,
                native_color=((microsam2_model is not None and MICROSAM2_PREPROCESS_MODE == "native")
                              or (cellpose_model is not None and PREPROCESS_MODE == "native")),
                channel_mapping=checks[base_name]["mapping"],
            )

            missing = set(remaining) - set(split_tiff_paths)
            if missing:
                raise ValueError(f"Decoded image is missing prediction channels {sorted(missing)}.")
            for ch_to_predict in remaining:

                # Apply per-channel filter overrides if configured
                if PER_CHANNEL_FILTERS_ENABLED and ch_to_predict in PER_CHANNEL_FILTERS:
                    pcf = PER_CHANNEL_FILTERS[ch_to_predict]
                    MIN_OBJECT_SIZE      = int(pcf.get("min_size",     MIN_OBJECT_SIZE))
                    MAX_OBJECT_SIZE      = int(pcf.get("max_size",     MAX_OBJECT_SIZE))
                    MAX_MAJOR_MINOR_RATIO = float(pcf.get("max_ratio", MAX_MAJOR_MINOR_RATIO))
                    RAW_MEAN_MIN         = float(pcf.get("min_intensity", RAW_MEAN_MIN))
                    RAW_MEAN_MAX         = float(pcf.get("max_intensity", RAW_MEAN_MAX))
                    print(f"  Per-channel filters ch{ch_to_predict}: "
                          f"min={MIN_OBJECT_SIZE}, max={MAX_OBJECT_SIZE}, "
                          f"ratio={MAX_MAJOR_MINOR_RATIO}, "
                          f"intensity={RAW_MEAN_MIN}–{RAW_MEAN_MAX or 'unlimited'}")

                print(f"\n  - Predicting on Channel {ch_to_predict}...")

                preprocess = channel_preprocessing[ch_to_predict]
                tiff_path = split_tiff_paths[ch_to_predict]
                image_data = read_tiff(tiff_path)

                print(
                    f"    Loaded split TIFF: shape={image_data.shape}, "
                    f"dtype={image_data.dtype}, "
                    f"min={image_data.min()}, max={image_data.max()}"
                )

                _backend_tag = {"cellpose": "cellpose", "stardist": "stardist",
                                "microsam": "microSAM", "microsam2": MICROSAM2_DISPLAY}[SEG_BACKEND]
                debug_folder = os.path.join(
                    output_subfolder,
                    f"DEBUG_{_backend_tag}_ch{ch_to_predict}_{preprocess}_tile2048"
                )

                print(f"    Running custom tiled {_backend_tag} prediction.")
                print("    Full-image prediction is disabled.")
                print(f"    Debug folder: {debug_folder}")

                # Resolve the minimum after applying this channel's overrides.
                # Resumed older runs retain their shared generation minimum.
                generation_minimum = MIN_OBJECT_SIZE if use_channel_minimum else _saved_filters[0]
                result = segment_by_tiling(
                    predictor,
                    segmenter,
                    image_data,
                    TILE_SHAPE_2D,
                    HALO_2D,
                    NDIM,
                    debug_folder=debug_folder,
                    cellpose_model=cellpose_model,
                    stardist_model=stardist_model,
                    microsam2_model=microsam2_model,
                    native_brightfield=native_brightfield,
                    channel_profile=CHANNEL_MODEL_PROFILES.get(str(ch_to_predict)),
                    min_size=generation_minimum,
                    acceleration=acceleration,
                    **model_generation_options
                )

                output_path = prediction_mask_path(MAIN_OUTPUT_FOLDER, base_name, ch_to_predict, preprocess)

                if result.shape != image_data.shape:
                    raise ValueError(f"Prediction shape {result.shape} differs from input {image_data.shape}.")
                save_segmentation_tiff(output_path, result)

                print(f"    Saved prediction to: {output_path}")

                # Always save PNG QC outputs so segmentation can be checked immediately,
                # even during full batch runs.
                if SAVE_FINAL_QC_OVERLAY:
                    qc_overlay_path = os.path.join(
                        output_subfolder,
                        f"{base_name}_QC_overlay_ch{ch_to_predict}_{preprocess}_tile2048.png"
                    )

                    qc_mask_path = os.path.join(
                        output_subfolder,
                        f"{base_name}_QC_binary_mask_ch{ch_to_predict}_{preprocess}_tile2048.png"
                    )

                    make_final_qc_overlay(
                        raw_image=image_data,
                        label_image=result,
                        output_png_path=qc_overlay_path,
                        downsample=FINAL_QC_DOWNSAMPLE
                    )

                    make_final_qc_mask_png(
                        label_image=result,
                        output_png_path=qc_mask_path,
                        downsample=FINAL_QC_DOWNSAMPLE
                    )

                channel_key = str(ch_to_predict)
                sample_receipts = receipts.setdefault(base_name, {})
                sample_receipts[channel_key] = record_prediction(output_path, image_data.shape)
                if ch_to_predict == remaining[-1]:
                    completed.add(base_name)
                try:
                    save_progress()
                except Exception:
                    sample_receipts.pop(channel_key)
                    completed.discard(base_name)
                    raise

                # Restore global filter values for the next channel
                (MIN_OBJECT_SIZE, MAX_OBJECT_SIZE,
                 MAX_MAJOR_MINOR_RATIO, RAW_MEAN_MIN, RAW_MEAN_MAX) = _saved_filters

        except Exception as e:
            failures.add(base_name)
            print(f"  [ERROR] Failed: {e}")
            import traceback
            traceback.print_exc()
            continue
        finally:
            native_brightfield = None
            (MIN_OBJECT_SIZE, MAX_OBJECT_SIZE,
             MAX_MAJOR_MINOR_RATIO, RAW_MEAN_MIN, RAW_MEAN_MAX) = _saved_filters
            _free_memory()

        print(f"--- Finished: {base_name} ---\n")

    # Deliberate skips are terminal, but never count as completed images.
    save_progress(not failures and bool(completed) and len(completed | skipped) == total)
    if failures:
        print(f"[ERROR] Segmentation failed for {len(failures)} of {total} samples.")
    return int(bool(failures))


def _apply_config(config_path: str) -> None:
    """Override module-level settings from a CellMatchr config file."""
    import json
    global ROOT_INPUT_FOLDER, MAIN_OUTPUT_FOLDER, CHANNELS_TO_PREDICT, PROJECT_OUTPUT_FOLDER
    global INPUT_TYPE, SLIDE_SIGNAL_TYPE
    global MODEL_TYPE, MICROSAM2_MODEL, MICROSAM2_PREPROCESS_MODE, PREPROCESS_MODE
    global MIN_OBJECT_SIZE, MAX_OBJECT_SIZE, MAX_MAJOR_MINOR_RATIO, RAW_MEAN_MIN, RAW_MEAN_MAX
    global TILE_SHAPE_2D, HALO_2D, FINAL_QC_DOWNSAMPLE
    global DRY_RUN, TEST_RUN, SKIP_SUBDIRS, ACCELERATION_LIMITS
    global PER_CHANNEL_FILTERS_ENABLED, PER_CHANNEL_FILTERS
    global SEG_BACKEND, CELLPOSE_DIAMETER, CELLPOSE_FLOW_THRESHOLD, CELLPOSE_CELLPROB_THRESHOLD
    global CUSTOM_MODEL_PATH, MICROSAM2_MODEL_PATH, CELLPOSE_MODEL_PATH, CELLPOSE_VARIANT, STARDIST_MODEL_PATH
    global PROJECT_CHANNEL_NAMES

    with open(config_path) as f:
        cfg = json.load(f)
    ACCELERATION_LIMITS = AccelerationLimits.from_config(cfg)

    PROJECT_OUTPUT_FOLDER = str(cfg.get("project_output_folder") or "")
    PROJECT_CHANNEL_NAMES = str(cfg.get("val_channel_names") or "").split(",")

    if cfg.get("input_type") in ("czi", "vsi"):
        INPUT_TYPE = cfg["input_type"]
    SLIDE_SIGNAL_TYPE = (
        "brightfield" if INPUT_TYPE == "vsi"
        and cfg.get("slide_signal_type") == "brightfield" else "fluorescence")

    if cfg.get("input_root_folder"):
        ROOT_INPUT_FOLDER = cfg["input_root_folder"]
    if cfg.get("output_root_folder"):
        MAIN_OUTPUT_FOLDER = cfg["output_root_folder"]

    # Segmentation backend + Cellpose params
    if str(cfg.get("seg_backend", "")).strip().lower() in ("microsam", "microsam2", "cellpose", "stardist"):
        SEG_BACKEND = str(cfg["seg_backend"]).strip().lower()
    MICROSAM2_MODEL = str(cfg.get("seg_microsam2_model") or MICROSAM2_DEFAULT_MODEL)
    MICROSAM2_MODEL_PATH = str(cfg.get("seg_microsam2_model_path") or "").strip()
    MICROSAM2_PREPROCESS_MODE = str(cfg.get("seg_microsam2_preprocess_mode") or "native")
    CUSTOM_MODEL_PATH = str(cfg.get("seg_custom_model_path") or "").strip()
    CELLPOSE_MODEL_PATH = str(cfg.get("seg_cellpose_model_path") or "").strip()
    CELLPOSE_VARIANT = str(cfg.get("seg_cellpose_variant") or "cpsam").strip().lower()
    if CELLPOSE_VARIANT not in ("cpsam", "cyto2", "rat_nissl_v2"):
        raise ValueError(f"Unknown Cellpose model: {CELLPOSE_VARIANT}")
    STARDIST_MODEL_PATH = str(cfg.get("seg_stardist_model_path") or "").strip()
    if cfg.get("seg_cellpose_diameter") is not None:
        try: CELLPOSE_DIAMETER = float(cfg["seg_cellpose_diameter"])
        except (ValueError, TypeError): pass
    if cfg.get("seg_cellpose_flow_threshold") is not None:
        try: CELLPOSE_FLOW_THRESHOLD = float(cfg["seg_cellpose_flow_threshold"])
        except (ValueError, TypeError): pass
    if cfg.get("seg_cellpose_cellprob_threshold") is not None:
        try: CELLPOSE_CELLPROB_THRESHOLD = float(cfg["seg_cellpose_cellprob_threshold"])
        except (ValueError, TypeError): pass

    raw_ch = cfg.get("seg_channels", "")
    if INPUT_TYPE == "vsi" and SLIDE_SIGNAL_TYPE == "brightfield":
        CHANNELS_TO_PREDICT = [0]
    elif raw_ch:
        CHANNELS_TO_PREDICT = [
            int(x.strip()) for x in str(raw_ch).split(",") if x.strip()
        ]

    if cfg.get("seg_model_type"):
        MODEL_TYPE = cfg["seg_model_type"]
    if cfg.get("seg_preprocess_mode"):
        PREPROCESS_MODE = cfg["seg_preprocess_mode"]

    for src, dst in [
        ("seg_min_object_size", "MIN_OBJECT_SIZE"),
        ("seg_max_object_size", "MAX_OBJECT_SIZE"),
        ("seg_qc_downsample",   "FINAL_QC_DOWNSAMPLE"),
    ]:
        if cfg.get(src) is not None:
            globals()[dst] = int(cfg[src])

    for src, dst in [
        ("seg_max_ratio",    "MAX_MAJOR_MINOR_RATIO"),
        ("seg_raw_mean_min", "RAW_MEAN_MIN"),
        ("seg_raw_mean_max", "RAW_MEAN_MAX"),
    ]:
        if cfg.get(src) is not None:
            globals()[dst] = float(cfg[src])

    TILE_SHAPE_2D, HALO_2D = project_tile_geometry(cfg)

    if cfg.get("seg_dry_run") is not None:
        DRY_RUN = bool(cfg["seg_dry_run"])
    if cfg.get("seg_test_run") is not None:
        TEST_RUN = bool(cfg["seg_test_run"])
    if cfg.get("seg_skip_subdirs") is not None:
        SKIP_SUBDIRS = bool(cfg["seg_skip_subdirs"])
    if cfg.get("seg_resume") is not None:
        globals()["RESUME"] = bool(cfg["seg_resume"])

    PER_CHANNEL_FILTERS_ENABLED = bool(cfg.get("seg_per_channel_filters_enabled", False))
    PER_CHANNEL_FILTERS = {}
    raw_pcf = cfg.get("seg_per_channel_filters", "{}")
    if PER_CHANNEL_FILTERS_ENABLED and raw_pcf:
        try:
            parsed = json.loads(raw_pcf)
            PER_CHANNEL_FILTERS = {int(k): v for k, v in parsed.items()}
        except Exception:
            PER_CHANNEL_FILTERS = {}


if __name__ == "__main__":
    import argparse
    import json
    import signal
    from cellmatchr.config import channel_model_groups
    _parser = argparse.ArgumentParser(description="CellMatchr Segmentation")
    _parser.add_argument(
        "--config",
        default=os.path.expanduser("~/.cellmatchr/config.json"),
        help="Path to CellMatchr config JSON",
    )
    _parser.add_argument("--channel-model-group", type=int, help=argparse.SUPPRESS)
    _parser.add_argument("--interactive-channel-check", action="store_true", help=argparse.SUPPRESS)
    _parser.add_argument("--confirm-legacy-settings", action="store_true",
                         help="Resume an older run after checking settings that were never saved")
    _args, _ = _parser.parse_known_args()
    INTERACTIVE_CHANNEL_CHECK = _args.interactive_channel_check
    CONFIRM_LEGACY_SETTINGS = _args.confirm_legacy_settings
    CHANNEL_MODEL_GROUP = _args.channel_model_group
    if CHANNEL_MODEL_GROUP is not None:
        RUN_PROGRESS_FILENAME = _group_progress_filename(CHANNEL_MODEL_GROUP)
    if os.path.exists(_args.config):
        _apply_config(_args.config)
        with open(_args.config, encoding="utf-8") as _source:
            _config = json.load(_source)
        if CHANNEL_MODEL_GROUP is not None:
            CHANNEL_MODEL_PROFILES = _config["seg_per_channel_models"]
        _groups = channel_model_groups(_config) if CHANNEL_MODEL_GROUP is None else []
        if _groups:
            def _terminate_groups(_signum, _frame):
                raise SystemExit(1)

            signal.signal(signal.SIGTERM, _terminate_groups)
            with ExitStack() as _resources:
                if not (DRY_RUN and not TEST_RUN):
                    _resources.enter_context(segmentation_run_lock(MAIN_OUTPUT_FOLDER))
                raise SystemExit(_run_channel_model_groups(_config, _groups))
    raise SystemExit(main())
