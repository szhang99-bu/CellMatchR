import os
import json
import traceback
import numpy as np
import pandas as pd
import tifffile
import cv2
from tqdm import tqdm
from skimage.measure import regionprops_table
from skimage.segmentation import find_boundaries
from skimage.draw import polygon as sk_polygon

if __package__:
    from .channel_checks import blocked_samples
    from .slide_signal import read_run_progress, run_is_brightfield
    from .roi_mask_matching import (chosen_roi_path, normalize_name_for_matching, roi_choice_context,
                                    roi_mask_files, roi_mask_plane, roi_match_candidates,
                                    saved_roi_alignment)
    from .file_paths import filesystem_path, matching_paths, prediction_channel, read_tiff
    from .validation_state import get_change_state, get_validation_tsv_path
else:
    from channel_checks import blocked_samples
    from slide_signal import read_run_progress, run_is_brightfield
    from roi_mask_matching import (chosen_roi_path, normalize_name_for_matching, roi_choice_context,
                                   roi_mask_files, roi_mask_plane, roi_match_candidates,
                                   saved_roi_alignment)
    from file_paths import filesystem_path, matching_paths, prediction_channel, read_tiff
    from validation_state import get_change_state, get_validation_tsv_path


# =============================================================================
# USER SETTINGS
# =============================================================================

MICROSAM_OUTPUT_ROOT = ""   # input: segmentation folder containing project sub-dirs
ANALYSIS_OUTPUT_ROOT  = ""   # output: where combined CSV/Excel are written

# Optional ROI masks from the scanner converter or imported files.
# Leave empty ("") to skip ROI analysis entirely.
ROI_MASK_FOLDER = ""
ROI_MASK_CHOICES = {}

# Channel indices (0-based), matching segmentation output
COI_CHANNEL = 1   # Cell of Interest channel
COLOCALIZE = True
PM_CHANNEL  = 3   # Protein Marker channel

IOU_THRESHOLD = 0.35
NO_IOU_FOUND = "No IoU found"

# "centroid" = object inside ROI if centroid is inside
# "any_pixel" = object inside ROI if any pixel touches ROI
ROI_CELL_RULE = "centroid"

# When True, validation filtering is applied even if only some (not all) images
# for a channel have been reviewed.  Default False — a channel is filtered only
# when EVERY image in the run has been validated for it, so a partially-reviewed
# channel does not mix validated and unvalidated images (which would bias the
# dataset).  Enable this to opt into partial filtering.
APPLY_PARTIAL_VALIDATION = False

# Populated in main(): {channel:int -> bool} — True only when every image in the
# run carries the completion marker for that channel.  Gates auto-filtering so
# we never filter a channel that is only partially validated across images.
CHANNEL_FULLY_VALIDATED = {}

ANALYSIS_SUBFOLDER_NAME = "colocalization_analysis"

SAVE_QC_PNG = True
ROI_BORDER_THICKNESS_PX     = 6
OBJECT_BORDER_THICKNESS_PX  = 6
MATCHED_BORDER_THICKNESS_PX = 6

SPLIT_TIFF_PATTERN = "*_split_ch{ch}.tif"
PRED_TIFF_PATTERN  = "*_predict_original_ch{ch}*.tif"

EXCLUDE_FROM_LABEL_SEARCH = [
    "coverage", "combined", "DEBUG", "debug", "UNFILTERED",
]


# =============================================================================
# BASIC HELPERS
# =============================================================================

def ensure_dir(path):
    os.makedirs(filesystem_path(path), exist_ok=True)


def safe_percent(numerator, denominator):
    """Return a fraction in [0, 1] (e.g. 0.3221), not a 0-100 integer.

    Stored as a real fraction so Excel can display it with a percent number
    format (shows 32.21%, copies as 0.3221) and the CSV holds the raw 0.3221.
    """
    if numerator is None or denominator is None or denominator == 0:
        return np.nan
    return numerator / denominator


def robust_uint8(image, p_low=0.5, p_high=99.8):
    image = image.astype(np.float32)
    low, high = np.percentile(image, [p_low, p_high])
    if high <= low:
        return np.zeros_like(image, dtype=np.uint8)
    image = np.clip(image, low, high)
    image = (image - low) / (high - low)
    return (image * 255).astype(np.uint8)


def find_one_file(folder, pattern, required=True):
    paths = _matching_files(folder, pattern)
    if len(paths) == 0:
        if required:
            raise FileNotFoundError(f"No file found for pattern: {pattern} in {folder}")
        return None
    if len(paths) > 1:
        print(f"  [WARNING] Multiple files found for pattern: {pattern}")
        for p in paths:
            print(f"    {os.path.basename(p)}")
        print(f"  Using: {os.path.basename(paths[-1])}")
    return paths[-1]


def _matching_files(folder, pattern):
    """Find the same usable files that find_one_file accepts."""
    channel = prediction_channel(pattern)
    return [
        p for p in sorted(matching_paths(folder, pattern))
        if (channel is None or prediction_channel(p) == channel)
        and not any(excl in os.path.basename(p) for excl in EXCLUDE_FROM_LABEL_SEARCH)
    ]


def _analysis_channels():
    return (COI_CHANNEL, PM_CHANNEL) if COLOCALIZE and COI_CHANNEL != PM_CHANNEL else (COI_CHANNEL,)


def _missing_channel_inputs(project_folder):
    """Return {channel: [missing input descriptions]} for analysis inputs."""
    missing = {}
    for channel in _analysis_channels():
        absent = []
        if not _matching_files(project_folder, PRED_TIFF_PATTERN.format(ch=channel)):
            absent.append("prediction mask")
        if not _matching_files(project_folder, SPLIT_TIFF_PATTERN.format(ch=channel)):
            absent.append("raw channel image")
        if absent:
            missing[channel] = absent
    return missing


def _incomplete_summary_row(project_name, status, missing_channels="", error=""):
    """Keep the established Excel metric columns even if every sample is skipped."""
    row = {
        "project_name": project_name,
        "cell_of_interest_channel": COI_CHANNEL,
        "roi_cell_counting_rule": ROI_CELL_RULE,
        "roi_area_pixels": None,
        "roi_mask_file": "",
    }
    channels = _analysis_channels()
    metrics = ["total_count", "average_area_pixels", "average_intensity",
               "roi_count", "roi_average_area_pixels", "roi_average_intensity"]
    if len(channels) == 2:
        row.update(protein_marker_channel=PM_CHANNEL, iou_threshold=IOU_THRESHOLD,
                   iou_result="Not evaluated")
        metrics.extend(("colocalized_whole_image", "colocalized_in_roi",
                        "percent_colocalized_whole_image", "percent_colocalized_in_roi"))
    for channel in channels:
        ch = f"channel_{channel}"
        row.update({f"{ch}_{metric}": None for metric in metrics})
        row[f"{ch}_label_file"] = ""
        row[f"{ch}_validation_status"] = None
        row[f"{ch}_artifacts_removed"] = None
        for decision in ("yes", "no", "maybe"):
            row[f"{ch}_validation_{decision}_whole_image"] = None
            row[f"{ch}_validation_{decision}_in_roi"] = None
    row["analysis_status"] = status
    row["missing_channels"] = missing_channels
    row["error"] = error
    return row


def get_project_folders(root):
    blocked = blocked_samples(root)
    folders = []
    for name in sorted(os.listdir(filesystem_path(root))):
        path = os.path.join(root, name)
        if not os.path.isdir(filesystem_path(path)):
            continue
        if name in blocked or name.startswith(("DEBUG", ".")):
            continue
        folders.append(path)
    return folders


# =============================================================================
# ROI MASK HANDLING
# =============================================================================

def find_roi_mask_for_project(project_name, roi_mask_folder):
    if not roi_mask_folder:
        return None
    choice = ROI_MASK_CHOICES.get(project_name)
    if choice == "":
        return None
    selected = chosen_roi_path(choice)
    if selected:
        return selected
    match, candidates = roi_match_candidates(project_name, roi_mask_files(roi_mask_folder))
    if match:
        return match
    for candidate in candidates:
        if os.path.basename(candidate) == choice:
            return candidate
    if candidates and choice != "":
        print(f"  [WARNING] ROI mask for {project_name} needs confirmation "
              "in Step 5. ROI counts will be blank.")
    elif not candidates:
        print(f"  [WARNING] No matching ROI mask for {project_name}. "
              "ROI counts will be blank.")
    return None


def crop_and_resize_overview_roi_mask_to_image(overview_mask, target_shape):
    """
    1. Find the bounding box of the ROI in overview space.
    2. Crop the overview mask to that bounding box.
    3. Resize that cropped ROI mask to the full-resolution cropped TIFF shape.
    """
    mask = overview_mask > 0
    ys, xs = np.where(mask)
    if len(ys) == 0:
        raise ValueError("ROI overview mask is empty.")

    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    cropped = mask[y0:y1, x0:x1].astype(np.uint8)

    target_h, target_w = target_shape
    resized = cv2.resize(
        cropped,
        dsize=(target_w, target_h),
        interpolation=cv2.INTER_NEAREST,
    )
    resized = resized > 0

    return resized, {
        "overview_bounding_box_y_min": int(y0),
        "overview_bounding_box_y_max": int(y1),
        "overview_bounding_box_x_min": int(x0),
        "overview_bounding_box_x_max": int(x1),
        "overview_mask_height_pixels": int(overview_mask.shape[0]),
        "overview_mask_width_pixels":  int(overview_mask.shape[1]),
        "target_image_height_pixels":  int(target_shape[0]),
        "target_image_width_pixels":   int(target_shape[1]),
    }


def load_roi_mask_from_file(path, target_shape, *, alignment=None):
    """
    Load a binary ROI mask from a .tif or .roi (Fiji/ImageJ) file.

    Both formats are expected to be in full-image pixel coordinates
    (same dimensions as the segmentation output).

    - .tif : used directly when pixel dimensions match. A different size
             requires an explicit alignment from the preview.
    - .roi : Fiji/ImageJ binary ROI — polygon rasterized to target_shape.
             Requires the `roifile` package (pip install roifile).

    Returns (mask_bool_array, roi_info_dict).
    """
    ext = os.path.splitext(path)[1].lower()

    if ext in (".tif", ".tiff"):
        with tifffile.TiffFile(filesystem_path(path)) as source:
            series = source.series[0]
            raw = series.asarray()[roi_mask_plane(series.shape, series.axes)]
        roi_info = {
            "target_image_height_pixels": int(target_shape[0]),
            "target_image_width_pixels": int(target_shape[1]),
        }
        if raw.shape == tuple(target_shape):
            return raw > 0, roi_info
        if alignment == "overview":
            return crop_and_resize_overview_roi_mask_to_image(raw, target_shape)
        if alignment == "fit_image":
            target_h, target_w = target_shape
            resized = cv2.resize((raw > 0).astype(np.uint8), (target_w, target_h),
                                 interpolation=cv2.INTER_NEAREST)
            return resized > 0, roi_info
        raise ValueError(f"ROI mask dimensions {raw.shape} differ from image {tuple(target_shape)}. "
                         "Review the alignment in Step 5.")

    if ext == ".roi":
        try:
            import roifile
        except ImportError:
            raise ImportError(
                "roifile is required to read .roi files. "
                "Install with: pip install roifile"
            )
        roi = roifile.ImagejRoi.fromfile(path)
        coords = roi.coordinates()  # (N, 2) array of [x, y] in image pixels
        if coords is None or len(coords) < 3:
            raise ValueError(f"ROI file has no usable polygon coordinates: {path}")
        # roifile returns (x, y) — convert to (row, col) = (y, x) for skimage
        rows_f = coords[:, 1]
        cols_f = coords[:, 0]
        rr, cc = sk_polygon(rows_f, cols_f, shape=target_shape)
        mask = np.zeros(target_shape, dtype=bool)
        mask[rr, cc] = True
        roi_info = {
            "target_image_height_pixels": int(target_shape[0]),
            "target_image_width_pixels":  int(target_shape[1]),
        }
        return mask, roi_info

    raise ValueError(f"Unsupported ROI mask format: {ext}")


# =============================================================================
# LABEL OBJECT TABLES
# =============================================================================

def get_label_props(label_img, raw_img=None, roi_mask=None, channel_name=""):
    """
    Return per-object table with area, centroid, mean intensity, and ROI membership.
    """
    label_img = label_img.astype(np.int64)
    labels = np.unique(label_img)
    labels = labels[labels > 0]

    if len(labels) == 0:
        return pd.DataFrame(columns=[
            "label", "area", "centroid_y", "centroid_x",
            "mean_intensity", "inside_roi", "channel",
        ])

    if raw_img is not None:
        props = regionprops_table(
            label_img,
            intensity_image=raw_img,
            properties=("label", "area", "centroid", "mean_intensity"),
        )
    else:
        props = regionprops_table(label_img, properties=("label", "area", "centroid"))

    df = pd.DataFrame(props).rename(
        columns={"centroid-0": "centroid_y", "centroid-1": "centroid_x"}
    )
    if "mean_intensity" not in df.columns:
        df["mean_intensity"] = np.nan

    if roi_mask is not None:
        inside = []
        if ROI_CELL_RULE == "centroid":
            for _, row in df.iterrows():
                y = min(max(int(round(row["centroid_y"])), 0), roi_mask.shape[0] - 1)
                x = min(max(int(round(row["centroid_x"])), 0), roi_mask.shape[1] - 1)
                inside.append(bool(roi_mask[y, x]))
        elif ROI_CELL_RULE == "any_pixel":
            for label in df["label"].values:
                inside.append(bool(np.any((label_img == label) & roi_mask)))
        else:
            raise ValueError("ROI_CELL_RULE must be 'centroid' or 'any_pixel'.")
        df["inside_roi"] = inside
    else:
        df["inside_roi"] = False

    df["channel"] = channel_name
    return df


# =============================================================================
# VALIDATION TSV
# =============================================================================

def read_validation_tsv(project_folder, channel, *, tsv_path=None):
    """
    Read per-cell validation decisions for a specific channel.

    Looks for (in order):
        ROI Validation Results/roi_verification_results_ch{channel}.tsv  (new)
        ROI Validation Results/roi_verification_results.tsv              (legacy)

    Returns a dict with artifact_labels/yes_labels/no_labels/maybe_labels
    (all sets of int label IDs), or None if no TSV is found.
    """
    if tsv_path is None:
        tsv_path = get_validation_tsv_path(project_folder, channel)
    if tsv_path is None:
        return None
    try:
        df = pd.read_csv(tsv_path, sep="\t")
        df.columns = [c.strip() for c in df.columns]
        df = df.rename(columns={c: c.lower() for c in df.columns})
        if "decision" not in df.columns or "roi_id" not in df.columns:
            print(f"  [WARNING] Validation TSV missing expected columns: {list(df.columns)}")
            return None
        decisions = df["decision"].astype(str).str.upper().str.strip()
        labels    = df["roi_id"].astype(int)
        return {
            "label_decisions": dict(zip(labels, decisions)),
            "artifact_labels": set(labels[decisions == "ARTIFACT"]),
            "yes_labels":      set(labels[decisions == "YES"]),
            "no_labels":       set(labels[decisions == "NO"]),
            "maybe_labels":    set(labels[decisions == "MAYBE"]),
        }
    except Exception as exc:
        print(f"  [WARNING] Could not read validation TSV: {exc}")
        return None


def is_validation_complete(project_folder, channel):
    """True when the _validation_complete_ch{N} marker has been written."""
    masks = _matching_files(project_folder, PRED_TIFF_PATTERN.format(ch=channel))
    selected_mask = masks[-1] if masks else ""
    if get_change_state(project_folder, channel, selected_mask)["status"] in (
            "pending", "unknown"):
        return False
    val_dir = os.path.join(project_folder, "ROI Validation Results")
    if os.path.exists(os.path.join(val_dir, f"_validation_complete_ch{channel}")):
        return True
    # Legacy: single _validation_complete marker written by old validator versions
    if os.path.exists(os.path.join(val_dir, "_validation_complete")):
        return True
    return False


# =============================================================================
# IOU MATCHING
# =============================================================================

def compute_iou_pairs(source_labels, target_labels,
                      source_name="coi", target_name="pm"):
    """
    Compute candidate IoU pairs between two label images.
    Only evaluates pairs that actually overlap.
    """
    source = source_labels.astype(np.int64)
    target = target_labels.astype(np.int64)
    source_flat = source.ravel()
    target_flat = target.ravel()
    valid = (source_flat > 0) & (target_flat > 0)

    if not np.any(valid):
        return pd.DataFrame(columns=[
            f"{source_name}_label", f"{target_name}_label",
            "intersection",
            f"{source_name}_area", f"{target_name}_area",
            "union", "iou",
        ])

    pair_df = pd.DataFrame({
        f"{source_name}_label": source_flat[valid],
        f"{target_name}_label": target_flat[valid],
    })
    intersections = (
        pair_df
        .groupby([f"{source_name}_label", f"{target_name}_label"])
        .size()
        .reset_index(name="intersection")
    )
    source_areas = pd.Series(source_flat[source_flat > 0]).value_counts().to_dict()
    target_areas = pd.Series(target_flat[target_flat > 0]).value_counts().to_dict()
    intersections[f"{source_name}_area"] = intersections[f"{source_name}_label"].map(source_areas)
    intersections[f"{target_name}_area"] = intersections[f"{target_name}_label"].map(target_areas)
    intersections["union"] = (
        intersections[f"{source_name}_area"]
        + intersections[f"{target_name}_area"]
        - intersections["intersection"]
    )
    intersections["iou"] = intersections["intersection"] / intersections["union"]
    return intersections


def greedy_one_to_one_iou_matching(iou_df, source_col, target_col, iou_threshold):
    """
    Greedy one-to-one matching sorted by IoU descending.
    Each source and target label can be matched at most once.
    """
    columns = [*iou_df.columns, "match_rank"]
    if iou_df.empty:
        return pd.DataFrame(columns=columns)

    candidates = iou_df[iou_df["iou"] >= iou_threshold].copy()
    candidates = candidates.sort_values("iou", ascending=False)

    used_source = set()
    used_target = set()
    rows = []
    rank = 1
    for _, row in candidates.iterrows():
        s = int(row[source_col])
        t = int(row[target_col])
        if s in used_source or t in used_target:
            continue
        used_source.add(s)
        used_target.add(t)
        out = row.to_dict()
        out["match_rank"] = rank
        rows.append(out)
        rank += 1

    return pd.DataFrame(rows, columns=columns)


def run_directional_matching(coi_labels, pm_labels, coi_name="coi", pm_name="pm"):
    """
    Returns:
    - coi_to_pm_matches, pm_to_coi_matches
    - coi_to_pm_iou, pm_to_coi_iou
    """
    coi_to_pm_iou = compute_iou_pairs(coi_labels, pm_labels, coi_name, pm_name)
    coi_to_pm_matches = greedy_one_to_one_iou_matching(
        coi_to_pm_iou, f"{coi_name}_label", f"{pm_name}_label", IOU_THRESHOLD
    )

    pm_to_coi_iou = compute_iou_pairs(pm_labels, coi_labels, pm_name, coi_name)
    pm_to_coi_matches = greedy_one_to_one_iou_matching(
        pm_to_coi_iou, f"{pm_name}_label", f"{coi_name}_label", IOU_THRESHOLD
    )

    return coi_to_pm_matches, pm_to_coi_matches, coi_to_pm_iou, pm_to_coi_iou


# =============================================================================
# QC IMAGE OUTPUT
# =============================================================================

def thicken_boundary(binary_boundary, thickness_px=3):
    if thickness_px <= 1:
        return binary_boundary
    kernel = np.ones((thickness_px, thickness_px), dtype=np.uint8)
    thick = cv2.dilate(binary_boundary.astype(np.uint8), kernel, iterations=1)
    return thick > 0


def _save_qc_png_with_legend(rgb, png_path, coi_ch=None, pm_ch=None,
                             has_roi=False):
    """Save the QC overlay as a PNG with a colour legend using matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")   # non-interactive backend — safe for subprocess
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches

        coi_label = f"Channel {coi_ch}" if coi_ch is not None else "COI channel"
        pm_label  = f"Channel {pm_ch}"  if pm_ch  is not None else "PM channel"

        fig, ax = plt.subplots(figsize=(14, 10))
        ax.imshow(rgb)
        ax.axis("off")

        patches = [
            mpatches.Patch(color=(1.0, 0.0, 0.0),
                           label=f"Red — {coi_label} (cell of interest)"),
            mpatches.Patch(color=(0.0, 1.0, 1.0),
                           label=f"Cyan — {pm_label} (protein marker)"),
            mpatches.Patch(color=(0.0, 1.0, 0.0),
                           label=f"Green — colocalized {coi_label} & {pm_label}"),
        ]
        if has_roi:
            patches.append(mpatches.Patch(color=(1.0, 1.0, 0.0),
                                          label="Yellow — ROI boundary"))

        legend = ax.legend(
            handles=patches,
            loc="lower right",
            fontsize=9,
            framealpha=0.75,
            facecolor="#111111",
            labelcolor="white",
            edgecolor="none",
        )
        fig.tight_layout(pad=0.2)
        fig.savefig(filesystem_path(png_path), dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"  QC PNG saved: {os.path.basename(png_path)}")
    except Exception as exc:
        print(f"  [WARNING] Could not save QC PNG with legend: {exc}")


def make_qc_overlay(raw_coi, raw_pm, coi_labels, pm_labels,
                    roi_mask, matched_coi_labels, matched_pm_labels,
                    output_path, coi_ch=None, pm_ch=None):
    """
    RGB QC overlay:
    - grayscale base = max-projection blend of COI / PM raw images
    - COI object boundaries = red
    - PM object boundaries = cyan
    - matched COI/PM object boundaries = green
    - ROI boundary = thick yellow

    Saves as both TIFF (lossless) and PNG (with colour legend).
    """
    coi_u8 = robust_uint8(raw_coi)
    pm_u8  = robust_uint8(raw_pm)
    base   = np.maximum(coi_u8, pm_u8)
    rgb    = np.stack([base, base, base], axis=-1)

    coi_boundary = thicken_boundary(find_boundaries(coi_labels > 0, mode="outer"),
                                    OBJECT_BORDER_THICKNESS_PX)
    rgb[coi_boundary, 0] = 255
    rgb[coi_boundary, 1] = 0
    rgb[coi_boundary, 2] = 0

    pm_boundary = thicken_boundary(find_boundaries(pm_labels > 0, mode="outer"),
                                   OBJECT_BORDER_THICKNESS_PX)
    rgb[pm_boundary, 0] = 0
    rgb[pm_boundary, 1] = 255
    rgb[pm_boundary, 2] = 255

    matched_mask = (
        np.isin(coi_labels, list(matched_coi_labels)) |
        np.isin(pm_labels,  list(matched_pm_labels))
    )
    matched_boundary = thicken_boundary(find_boundaries(matched_mask, mode="outer"),
                                        MATCHED_BORDER_THICKNESS_PX)
    rgb[matched_boundary, 0] = 0
    rgb[matched_boundary, 1] = 255
    rgb[matched_boundary, 2] = 0

    if roi_mask is not None:
        roi_boundary = thicken_boundary(find_boundaries(roi_mask, mode="outer"),
                                        ROI_BORDER_THICKNESS_PX)
        rgb[roi_boundary, 0] = 255
        rgb[roi_boundary, 1] = 255
        rgb[roi_boundary, 2] = 0

    # Save lossless TIFF
    tifffile.imwrite(output_path, rgb)

    # Save PNG with colour legend
    png_path = os.path.splitext(output_path)[0] + ".png"
    _save_qc_png_with_legend(rgb, png_path, coi_ch=coi_ch, pm_ch=pm_ch,
                             has_roi=(roi_mask is not None))


def make_roi_mask_preview(raw_img, roi_mask, output_path):
    img_u8 = robust_uint8(raw_img)
    rgb = np.stack([img_u8, img_u8, img_u8], axis=-1)
    if roi_mask is not None:
        b = thicken_boundary(find_boundaries(roi_mask, mode="outer"),
                             ROI_BORDER_THICKNESS_PX)
        rgb[b, 0] = 255
        rgb[b, 1] = 255
        rgb[b, 2] = 0
    tifffile.imwrite(output_path, rgb)


def roi_overlay_preview(image_path, shape, mask=None, *, reference=None):
    """Draw the proposed ROI on a display-sized image."""
    from PIL import Image

    if reference is None:
        try:
            raw = tifffile.memmap(filesystem_path(image_path), mode="r")
        except ValueError:
            raw = read_tiff(image_path)
        if raw.shape != tuple(shape):
            raise ValueError("The reference image and segmentation have different pixel dimensions.")
        height, width = shape
        factor = min(720 / width, 430 / height)
        step = max(1, int(1 / factor))
        size = (max(1, round(width * factor)), max(1, round(height * factor)))
        return Image.fromarray(robust_uint8(raw[::step, ::step])).resize(size).convert("RGB")

    region = cv2.resize(mask.astype(np.uint8) * 255, reference.size,
                        interpolation=cv2.INTER_AREA) > 0
    outline = find_boundaries(region, mode="inner")
    rgb = np.array(reference)
    color = np.array((55, 230, 205))
    rgb[region] = rgb[region] * 0.75 + color * 0.25
    rgb[outline] = color
    return Image.fromarray(rgb)


# =============================================================================
# PROJECT ANALYSIS
# =============================================================================

def analyze_project_folder(project_folder, *, use_saved_reviews=False):
    project_name = os.path.basename(project_folder)
    print(f"\n--- Analyzing: {project_name} ---")

    analysis_folder = os.path.join(project_folder, ANALYSIS_SUBFOLDER_NAME)
    ensure_dir(analysis_folder)

    # ── Find segmentation label files ───────────────────────────────────────
    coi_label_path = find_one_file(
        project_folder, PRED_TIFF_PATTERN.format(ch=COI_CHANNEL), required=True
    )
    coi_raw_path = find_one_file(
        project_folder, SPLIT_TIFF_PATTERN.format(ch=COI_CHANNEL), required=True
    )
    print(f"  COI labels: {os.path.basename(coi_label_path)}")
    coi_labels = read_tiff(coi_label_path)
    coi_raw = read_tiff(coi_raw_path)

    # ── ROI mask (optional) ─────────────────────────────────────────────────
    roi_mask = None
    roi_info = {}
    roi_mask_path = find_roi_mask_for_project(project_name, ROI_MASK_FOLDER)
    if roi_mask_path is not None:
        choice = ROI_MASK_CHOICES.get(project_name)
        alignment = saved_roi_alignment(choice, roi_mask_path, coi_raw_path, coi_labels.shape)
        try:
            if isinstance(choice, dict) and alignment is None:
                raise ValueError("The mask or image has changed since alignment review. Review it in Step 5.")
            roi_mask, roi_info = load_roi_mask_from_file(
                roi_mask_path, coi_labels.shape, alignment=alignment)
            grid = ("reviewed alignment" if alignment in ("fit_image", "overview") else
                    "image pixel coordinates" if roi_mask_path.lower().endswith(".roi") else
                    "pixel dimensions match")
            print(f"  ROI mask:   {os.path.basename(roi_mask_path)} ({grid})")
        except (OSError, ValueError, ImportError, IndexError) as error:
            print(f"  [WARNING] ROI mask for {project_name}: {error} Analyzing the whole image.")
            roi_mask_path = None
    else:
        print("  ROI mask:   whole image only (ROI counts will be empty)")

    # ── Channel name tokens (used throughout) ────────────────────────────────
    coi_ch = f"channel_{COI_CHANNEL}"
    pm_ch  = f"channel_{PM_CHANNEL}"

    # ── Validation — per-channel artifact filtering ───────────────────────────
    # The app uses saved decisions per image. Existing CLI calls keep the
    # run-wide completion policy unless they opt in to partial filtering.
    def _apply_val(label_img, channel, ch_token, mask_path):
        change_state = get_change_state(project_folder, channel, mask_path)
        if change_state["status"] == "unknown":
            reason = change_state["reason"] or "validation needs review"
            print(f"  {ch_token}: {reason} — validation filtering skipped")
            return label_img, None, "validation_review_required"

        tsv_path = get_validation_tsv_path(project_folder, channel)
        val_data = read_validation_tsv(project_folder, channel, tsv_path=tsv_path) if tsv_path else None
        if val_data is None:
            print(f"  {ch_token}: no validation TSV — all detected cells included")
            return label_img, None, "none"

        if change_state["status"] == "pending":
            pending = set(change_state["pending_ids"])
            val_data = {
                key: ({label: decision for label, decision in value.items()
                       if label not in pending} if isinstance(value, dict)
                      else value - pending)
                for key, value in val_data.items()
            }
            print(f"  {ch_token}: {len(pending)} changed cell(s) need review")

        complete = is_validation_complete(project_folder, channel)
        if use_saved_reviews:
            if not val_data["label_decisions"] and not complete:
                status = "validation_review_required" if change_state["status"] == "pending" else "none"
                return label_img, None, status
            if not complete and os.path.basename(tsv_path) == "roi_verification_results.tsv":
                predictions = _matching_files(project_folder, PRED_TIFF_PATTERN.format(ch="*"))
                if len({prediction_channel(path) for path in predictions}) > 1:
                    print(f"  {ch_token}: legacy decisions have no channel assignment — review required")
                    return label_img, None, "validation_review_required"
        channel_done = CHANNEL_FULLY_VALIDATED.get(channel, False)
        if (not channel_done or change_state["status"] == "pending") \
                and not (use_saved_reviews or APPLY_PARTIAL_VALIDATION):
            n_reviewed = len(val_data["label_decisions"])
            print(f"  {ch_token}: [PARTIAL — channel not fully validated across all "
                  f"images; {n_reviewed} reviewed here] filter NOT applied — "
                  "enable 'apply_partial_validation' to override")
            return label_img, val_data, "partial_skipped"

        artifacts = val_data["artifact_labels"]
        if artifacts:
            label_img = label_img.copy()
            label_img[np.isin(label_img, list(artifacts))] = 0

        status = "complete" if complete else "partial_applied"
        tag = "[COMPLETE ✓]" if complete else "[PARTIAL ~ applied]"
        print(f"  {ch_token}: {tag} "
              f"{len(val_data['yes_labels'])} YES  "
              f"{len(val_data['no_labels'])} NO  "
              f"{len(val_data['maybe_labels'])} MAYBE  "
              f"{len(artifacts)} ARTIFACT removed")
        return label_img, val_data, status

    have_roi = roi_mask is not None

    def _add_val_columns(summary, ch_token, val_status, val_data, props):
        summary[f"{ch_token}_validation_status"] = val_status
        if val_status in ("complete", "partial_applied") and val_data is not None:
            summary[f"{ch_token}_artifacts_removed"] = len(val_data["artifact_labels"])
            label_to_roi = dict(
                zip(props["label"].astype(int), props["inside_roi"].astype(bool))
            ) if "inside_roi" in props.columns else {}

            def _val_count(label_set, in_roi=None):
                n = 0
                for lbl in label_set:
                    if lbl in label_to_roi:
                        if in_roi is None or label_to_roi[lbl] == in_roi:
                            n += 1
                return n

            summary[f"{ch_token}_validation_yes_whole_image"]   = _val_count(val_data["yes_labels"])
            summary[f"{ch_token}_validation_no_whole_image"]     = _val_count(val_data["no_labels"])
            summary[f"{ch_token}_validation_maybe_whole_image"]  = _val_count(val_data["maybe_labels"])
            summary[f"{ch_token}_validation_yes_in_roi"]         = _val_count(val_data["yes_labels"],   in_roi=True) if have_roi else None
            summary[f"{ch_token}_validation_no_in_roi"]          = _val_count(val_data["no_labels"],    in_roi=True) if have_roi else None
            summary[f"{ch_token}_validation_maybe_in_roi"]       = _val_count(val_data["maybe_labels"], in_roi=True) if have_roi else None
        else:
            summary[f"{ch_token}_artifacts_removed"]             = 0
            summary[f"{ch_token}_validation_yes_whole_image"]    = None
            summary[f"{ch_token}_validation_no_whole_image"]     = None
            summary[f"{ch_token}_validation_maybe_whole_image"]  = None
            summary[f"{ch_token}_validation_yes_in_roi"]         = None
            summary[f"{ch_token}_validation_no_in_roi"]          = None
            summary[f"{ch_token}_validation_maybe_in_roi"]       = None

    coi_labels, coi_val_data, coi_val_status = _apply_val(
        coi_labels, COI_CHANNEL, coi_ch, coi_label_path)
    if len(_analysis_channels()) == 1:
        props = get_label_props(coi_labels, raw_img=coi_raw, roi_mask=roi_mask,
                                channel_name=f"cell_of_interest_CH{COI_CHANNEL}")
        inside = props.loc[props["inside_roi"].astype(bool)] if have_roi else props.iloc[:0]
        summary = _incomplete_summary_row(project_name, "analyzed")
        summary.update({
            f"{coi_ch}_label_file": os.path.basename(coi_label_path),
            f"{coi_ch}_total_count": len(props),
            f"{coi_ch}_average_area_pixels": round(props["area"].mean(), 1),
            f"{coi_ch}_average_intensity": round(props["mean_intensity"].mean(), 2),
            f"{coi_ch}_roi_count": len(inside) if have_roi else None,
            f"{coi_ch}_roi_average_area_pixels": round(inside["area"].mean(), 1),
            f"{coi_ch}_roi_average_intensity": round(inside["mean_intensity"].mean(), 2),
            "roi_area_pixels": int(roi_mask.sum()) if have_roi else None,
            "roi_mask_file": os.path.basename(roi_mask_path) if roi_mask_path else "",
            **roi_info,
        })
        _add_val_columns(summary, coi_ch, coi_val_status, coi_val_data, props)
        summary_df = pd.DataFrame([summary])
        prefix = os.path.join(analysis_folder, project_name)
        summary_df.to_csv(filesystem_path(f"{prefix}_summary.csv"), index=False)
        props.to_csv(filesystem_path(f"{prefix}_{coi_ch}_object_table.csv"), index=False)
        if have_roi:
            tifffile.imwrite(filesystem_path(f"{prefix}_roi_mask_resized.tif"),
                             roi_mask.astype(np.uint8) * 255)
        if SAVE_QC_PNG:
            gray = robust_uint8(coi_raw)
            preview = np.repeat(gray[..., None], 3, axis=-1)
            if have_roi:
                preview[thicken_boundary(find_boundaries(roi_mask), ROI_BORDER_THICKNESS_PX)] = (0, 220, 255)
                make_roi_mask_preview(coi_raw, roi_mask,
                                      filesystem_path(f"{prefix}_QC_roi_preview.tif"))
            preview[find_boundaries(coi_labels, mode="inner")] = (255, 210, 70)
            tifffile.imwrite(filesystem_path(f"{prefix}_QC_overlay.tif"), preview, photometric="rgb")
        print(f"  Channel {COI_CHANNEL}: {len(props)} cells"
              + (f", {len(inside)} inside the ROI" if have_roi else ""))
        return summary_df

    pm_label_path = find_one_file(
        project_folder, PRED_TIFF_PATTERN.format(ch=PM_CHANNEL), required=True
    )
    pm_raw_path = find_one_file(
        project_folder, SPLIT_TIFF_PATTERN.format(ch=PM_CHANNEL), required=True
    )
    print(f"  PM  labels: {os.path.basename(pm_label_path)}")
    pm_labels = read_tiff(pm_label_path)
    pm_raw = read_tiff(pm_raw_path)
    if coi_labels.shape != pm_labels.shape:
        raise ValueError(
            f"COI/PM label shapes do not match: {coi_labels.shape} vs {pm_labels.shape}"
        )
    pm_labels,  pm_val_data,  pm_val_status  = _apply_val(
        pm_labels, PM_CHANNEL, pm_ch, pm_label_path)

    # ── Per-object tables ────────────────────────────────────────────────────
    coi_props = get_label_props(
        coi_labels, raw_img=coi_raw, roi_mask=roi_mask,
        channel_name=f"cell_of_interest_CH{COI_CHANNEL}"
    )
    pm_props = get_label_props(
        pm_labels, raw_img=pm_raw, roi_mask=roi_mask,
        channel_name=f"protein_marker_CH{PM_CHANNEL}"
    )

    coi_to_pm_matches, pm_to_coi_matches, coi_to_pm_iou, pm_to_coi_iou = (
        run_directional_matching(coi_labels, pm_labels, coi_ch, pm_ch)
    )

    # Tag matches with ROI membership
    coi_roi_map = dict(zip(coi_props["label"].astype(int), coi_props["inside_roi"].astype(bool)))
    pm_roi_map  = dict(zip(pm_props["label"].astype(int),  pm_props["inside_roi"].astype(bool)))

    for df, coi_col, pm_col in [
        (coi_to_pm_matches, f"{coi_ch}_label", f"{pm_ch}_label"),
        (pm_to_coi_matches, f"{coi_ch}_label", f"{pm_ch}_label"),
    ]:
        if not df.empty:
            df[f"{coi_ch}_inside_roi"] = df[coi_col].astype(int).map(coi_roi_map)
            df[f"{pm_ch}_inside_roi"]  = df[pm_col].astype(int).map(pm_roi_map)
        else:
            df[f"{coi_ch}_inside_roi"] = []
            df[f"{pm_ch}_inside_roi"]  = []

    # ── Counts ───────────────────────────────────────────────────────────────
    total_coi = int(len(coi_props))
    total_pm  = int(len(pm_props))

    # Average stats (all objects)
    coi_avg_area  = float(coi_props["area"].mean())            if total_coi else np.nan
    pm_avg_area   = float(pm_props["area"].mean())             if total_pm  else np.nan
    coi_avg_inten = float(coi_props["mean_intensity"].mean())  if total_coi else np.nan
    pm_avg_inten  = float(pm_props["mean_intensity"].mean())   if total_pm  else np.nan

    # Average stats (inside ROI only)
    coi_in_roi_df = coi_props.loc[coi_props["inside_roi"].astype(bool)] if have_roi else coi_props.iloc[:0]
    pm_in_roi_df = pm_props.loc[pm_props["inside_roi"].astype(bool)] if have_roi else pm_props.iloc[:0]
    roi_coi = len(coi_in_roi_df) if have_roi else None
    roi_pm = len(pm_in_roi_df) if have_roi else None
    coi_roi_avg_area  = float(coi_in_roi_df["area"].mean())           if len(coi_in_roi_df) else np.nan
    pm_roi_avg_area   = float(pm_in_roi_df["area"].mean())            if len(pm_in_roi_df)  else np.nan
    coi_roi_avg_inten = float(coi_in_roi_df["mean_intensity"].mean()) if len(coi_in_roi_df) else np.nan
    pm_roi_avg_inten  = float(pm_in_roi_df["mean_intensity"].mean())  if len(pm_in_roi_df)  else np.nan

    # Colocalization counts
    coi_pm_coloc_all = int(len(coi_to_pm_matches))
    pm_coi_coloc_all = int(len(pm_to_coi_matches))
    iou_result = "Matches found" if coi_pm_coloc_all or pm_coi_coloc_all else NO_IOU_FOUND
    coi_pm_coloc_roi = (
        int(coi_to_pm_matches[f"{coi_ch}_inside_roi"].sum())
        if have_roi else None
    )
    pm_coi_coloc_roi = (
        int(pm_to_coi_matches[f"{pm_ch}_inside_roi"].sum())
        if have_roi else None
    )

    # ── Summary row ─────────────────────────────────────────────────────────
    # Area of the ROI itself, in pixels (number of pixels inside the ROI mask).
    # None when no ROI mask was matched for this image.
    roi_area_px = int(np.count_nonzero(roi_mask)) if roi_mask is not None else None

    summary = {
        "project_name":                                 project_name,
        "cell_of_interest_channel":                     COI_CHANNEL,
        "protein_marker_channel":                       PM_CHANNEL,
        "iou_threshold":                                IOU_THRESHOLD,
        "iou_result":                                   iou_result,
        "roi_cell_counting_rule":                       ROI_CELL_RULE,
        "roi_area_pixels":                              roi_area_px,
        # All-image counts
        f"{coi_ch}_total_count":                        total_coi,
        f"{pm_ch}_total_count":                         total_pm,
        f"{coi_ch}_average_area_pixels":                round(coi_avg_area, 1),
        f"{pm_ch}_average_area_pixels":                 round(pm_avg_area, 1),
        f"{coi_ch}_average_intensity":                  round(coi_avg_inten, 2),
        f"{pm_ch}_average_intensity":                   round(pm_avg_inten, 2),
        # ROI counts (None when no ROI mask)
        f"{coi_ch}_roi_count":                          roi_coi,
        f"{pm_ch}_roi_count":                           roi_pm,
        f"{coi_ch}_roi_average_area_pixels":            round(coi_roi_avg_area, 1),
        f"{pm_ch}_roi_average_area_pixels":             round(pm_roi_avg_area, 1),
        f"{coi_ch}_roi_average_intensity":              round(coi_roi_avg_inten, 2),
        f"{pm_ch}_roi_average_intensity":               round(pm_roi_avg_inten, 2),
        # Colocalization
        f"{coi_ch}_colocalized_whole_image":            coi_pm_coloc_all,
        f"{pm_ch}_colocalized_whole_image":             pm_coi_coloc_all,
        f"{coi_ch}_colocalized_in_roi":                 coi_pm_coloc_roi,
        f"{pm_ch}_colocalized_in_roi":                  pm_coi_coloc_roi,
        f"{coi_ch}_percent_colocalized_whole_image":    round(safe_percent(coi_pm_coloc_all, total_coi), 4),
        f"{pm_ch}_percent_colocalized_whole_image":     round(safe_percent(pm_coi_coloc_all, total_pm), 4),
        f"{coi_ch}_percent_colocalized_in_roi":         round(safe_percent(coi_pm_coloc_roi, roi_coi), 4),
        f"{pm_ch}_percent_colocalized_in_roi":          round(safe_percent(pm_coi_coloc_roi, roi_pm), 4),
        # File references
        f"{coi_ch}_label_file":                         os.path.basename(coi_label_path),
        f"{pm_ch}_label_file":                          os.path.basename(pm_label_path),
        "roi_mask_file":                                os.path.basename(roi_mask_path) if roi_mask_path else "",
    }

    _add_val_columns(summary, coi_ch, coi_val_status, coi_val_data, coi_props)
    _add_val_columns(summary, pm_ch,  pm_val_status,  pm_val_data,  pm_props)

    if roi_info:
        summary.update(roi_info)

    summary_df = pd.DataFrame([summary])

    # ── Save per-project CSVs ────────────────────────────────────────────────
    def artifact(suffix):
        return filesystem_path(os.path.join(analysis_folder, f"{project_name}_{suffix}"))

    summary_df.to_csv(artifact("summary.csv"), index=False)
    coi_props.to_csv(artifact(f"{coi_ch}_object_table.csv"), index=False)
    pm_props.to_csv(artifact(f"{pm_ch}_object_table.csv"), index=False)
    coi_to_pm_matches.to_csv(
        artifact(f"{coi_ch}_to_{pm_ch}_matches.csv"), index=False)
    pm_to_coi_matches.to_csv(
        artifact(f"{pm_ch}_to_{coi_ch}_matches.csv"), index=False)
    coi_to_pm_iou.to_csv(
        artifact(f"{coi_ch}_to_{pm_ch}_iou_candidates.csv"), index=False)
    pm_to_coi_iou.to_csv(
        artifact(f"{pm_ch}_to_{coi_ch}_iou_candidates.csv"), index=False)

    if roi_mask is not None:
        tifffile.imwrite(
            artifact("roi_mask_resized.tif"),
            roi_mask.astype(np.uint8) * 255,
        )

    # Build matched label sets for QC overlay
    matched_coi_set: set = set()
    matched_pm_set:  set = set()
    if not coi_to_pm_matches.empty:
        matched_coi_set = set(coi_to_pm_matches[f"{coi_ch}_label"].astype(int).tolist())
        matched_pm_set  = set(coi_to_pm_matches[f"{pm_ch}_label"].astype(int).tolist())

    if SAVE_QC_PNG:
        make_qc_overlay(
            raw_coi=coi_raw, raw_pm=pm_raw,
            coi_labels=coi_labels, pm_labels=pm_labels,
            roi_mask=roi_mask,
            matched_coi_labels=matched_coi_set,
            matched_pm_labels=matched_pm_set,
            output_path=artifact("QC_overlay.tif"),
            coi_ch=COI_CHANNEL, pm_ch=PM_CHANNEL,
        )
        if roi_mask is not None:
            make_roi_mask_preview(
                raw_img=coi_raw, roi_mask=roi_mask,
                output_path=artifact("QC_roi_preview.tif"),
            )

    print(f"  COI total: {total_coi}  |  PM total: {total_pm}")
    print(f"  COI↔PM coloc all: {coi_pm_coloc_all}/{total_coi}  |  PM↔COI: {pm_coi_coloc_all}/{total_pm}")
    if iou_result == NO_IOU_FOUND:
        print(f"  {NO_IOU_FOUND} at the selected threshold ({IOU_THRESHOLD:g}).")
    if roi_mask is not None:
        print(f"  COI in ROI: {roi_coi}  |  PM in ROI: {roi_pm}")
        print(f"  COI↔PM coloc ROI: {coi_pm_coloc_roi}/{roi_coi}  |  PM↔COI ROI: {pm_coi_coloc_roi}/{roi_pm}")

    return summary_df


# =============================================================================
# MAIN
# =============================================================================

def _write_run_report(out_dir, total, analyzed, skipped, failures,
                      workbook_written, output_error, output_error_traceback,
                      *, no_iou_samples=()):
    """Write a readable log and a small status file for the launcher."""
    report_path = os.path.abspath(os.path.join(out_dir, "analysis_errors.log"))
    summary_path = os.path.join(out_dir, "analysis_run_summary.json")
    with open(filesystem_path(report_path), "w", encoding="utf-8") as report:
        report.write(f"Segmentation input: {MICROSAM_OUTPUT_ROOT}\n")
        report.write(f"Analysis output: {out_dir}\n")
        report.write(
            f"Samples: {total} total, {analyzed} analyzed, "
            f"{len(skipped)} skipped (missing channel), "
            f"{len(failures)} {'error' if len(failures) == 1 else 'errors'}\n\n"
        )
        if not skipped and not failures and not output_error:
            report.write("No skipped samples or errors.\n")
        if ROI_MASK_FOLDER:
            report.write("\nA zero ROI count means the region was evaluated and no cells or matches were found. "
                         "Unavailable ROI measurements are blank. "
                         "Mean cell area and intensity require cells, and percentages require a nonzero denominator.\n")
        if no_iou_samples:
            report.write(f"\n{NO_IOU_FOUND} at the selected threshold ({IOU_THRESHOLD:g}) for:\n")
            report.writelines(f"  {sample}\n" for sample in no_iou_samples)
            report.write("\n")
        for item in skipped:
            report.write(
                f"[SKIPPED_MISSING_CHANNEL] {item['sample']}\n"
                f"  Folder: {item['path']}\n"
                f"  Missing: {item['reason']}\n\n"
            )
        for item in failures:
            report.write(
                f"[ERROR] {item['sample']}\n"
                f"  Folder: {item['path']}\n"
                f"  {item['type']}: {item['message']}\n"
                f"{item['traceback']}\n"
            )
        if output_error:
            report.write(f"[OUTPUT ERROR] {output_error}\n")
            report.write(f"{output_error_traceback}\n")

    data = {
        "status": "complete_with_warnings"
                  if skipped or failures or output_error else "complete",
        "segmentation_input": os.path.abspath(MICROSAM_OUTPUT_ROOT),
        "segmentation_run": os.path.basename(os.path.normpath(MICROSAM_OUTPUT_ROOT)),
        "total_samples": total,
        "analyzed": analyzed,
        "skipped_missing_channel": len(skipped),
        "errors": len(failures),
        "skipped_samples": skipped,
        "error_samples": [
            {"sample": item["sample"], "path": item["path"],
             "type": item["type"], "message": item["message"]}
            for item in failures
        ],
        "iou_no_match_samples": list(no_iou_samples),
        "workbook_written": workbook_written,
        "output_error": output_error,
        "report_path": report_path,
    }
    with open(filesystem_path(summary_path), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    return report_path


def main(*, use_saved_reviews=False):
    project_folders = get_project_folders(MICROSAM_OUTPUT_ROOT)
    if not project_folders:
        message = f"No project folders found in: {MICROSAM_OUTPUT_ROOT}"
        print(f"[ERROR] {message}")
        out_dir = ANALYSIS_OUTPUT_ROOT or MICROSAM_OUTPUT_ROOT
        ensure_dir(out_dir)
        report_path = _write_run_report(
            out_dir, 0, 0, [], [], False, message, "",
        )
        print(
            f"\nComplete — 0 analyzed, 0 skipped (missing channel), "
            f"0 errors; report: {report_path}"
        )
        return

    print(f"Found {len(project_folders)} project folder(s).")
    if len(_analysis_channels()) == 1:
        print(f"Single-channel analysis on channel {COI_CHANNEL}.")

    missing_inputs = {
        pf: _missing_channel_inputs(pf) for pf in project_folders
    }

    # A channel is auto-filtered only when EVERY image in the run is validated
    # for it; otherwise filtering is skipped (unless APPLY_PARTIAL_VALIDATION).
    global CHANNEL_FULLY_VALIDATED
    CHANNEL_FULLY_VALIDATED = {}
    for ch in _analysis_channels():
        CHANNEL_FULLY_VALIDATED[ch] = bool(project_folders) and all(
            is_validation_complete(pf, ch) for pf in project_folders
        )
        if CHANNEL_FULLY_VALIDATED[ch]:
            print(f"  Channel {ch}: fully validated across all images "
                  "— validation filter will be applied.")
        elif use_saved_reviews:
            print(f"  Channel {ch}: using any saved decisions per image.")
        elif APPLY_PARTIAL_VALIDATION:
            print(f"  Channel {ch}: not fully validated — partial filtering "
                  "ENABLED (per-image).")
        else:
            print(f"  Channel {ch}: not fully validated — filter NOT applied "
                  "(enable partial validation to override).")

    all_summaries = []
    skipped = []
    failures = []
    analyzed = 0

    for project_folder in tqdm(project_folders, desc="Analyzing projects"):
        project_name = os.path.basename(project_folder)
        missing = missing_inputs[project_folder]
        if missing:
            channels = ", ".join(f"ch{ch}" for ch in missing)
            reason = "; ".join(
                f"ch{ch}: {', '.join(parts)}" for ch, parts in missing.items()
            )
            print(f"\n[SKIP] {project_name}: missing required channel input — {reason}")
            skipped.append({
                "sample": project_name, "path": project_folder,
                "missing_channels": channels, "reason": reason,
            })
            all_summaries.append(pd.DataFrame([_incomplete_summary_row(
                project_name, "skipped_missing_channel", channels, reason
            )]))
            continue
        try:
            summary_df = analyze_project_folder(project_folder, use_saved_reviews=use_saved_reviews)
            summary_df["analysis_status"] = "analyzed"
            summary_df["missing_channels"] = ""
            summary_df["error"] = ""
            all_summaries.append(summary_df)
            analyzed += 1
        except Exception as exc:
            print(f"\n[ERROR] Failed project: {project_name}\n{exc}")
            failures.append({
                "sample": project_name, "path": project_folder,
                "type": type(exc).__name__, "message": str(exc),
                "traceback": traceback.format_exc(),
            })
            all_summaries.append(pd.DataFrame([_incomplete_summary_row(
                project_name, "error", error=f"{type(exc).__name__}: {exc}"
            )]))

    combined = pd.concat(all_summaries, ignore_index=True)
    no_iou_samples = (
        combined.loc[combined["iou_result"] == NO_IOU_FOUND, "project_name"].tolist()
        if "iou_result" in combined else []
    )

    # Combined outputs go to ANALYSIS_OUTPUT_ROOT (the Analysis folder),
    # not MICROSAM_OUTPUT_ROOT (the Segmentation folder).
    out_dir = ANALYSIS_OUTPUT_ROOT or MICROSAM_OUTPUT_ROOT
    ensure_dir(out_dir)

    workbook_written = False
    output_error = ""
    output_error_traceback = ""
    try:
        excel_path = os.path.join(out_dir, "combined_analysis_summary.xlsx")
        with pd.ExcelWriter(filesystem_path(excel_path), engine="openpyxl") as writer:
            combined.to_excel(writer, sheet_name="Summary", index=False)

            # Format the colocalization-percentage columns as real Excel
            # percentages: stored as fractions (0.3221) so they show as 32.21%
            # and copy/paste as 0.3221 rather than a bare 32.21 integer.
            ws = writer.sheets["Summary"]
            if "iou_result" in combined:
                result_column = ws.cell(row=1, column=combined.columns.get_loc("iou_result") + 1)
                ws.column_dimensions[result_column.column_letter].width = 20
            pct_cols = [
                i + 1
                for i, col in enumerate(combined.columns)
                if "_percent_colocalized_" in str(col)
            ]
            for col_idx in pct_cols:
                letter = ws.cell(row=1, column=col_idx).column_letter
                for row_idx in range(2, ws.max_row + 1):
                    ws[f"{letter}{row_idx}"].number_format = "0.00%"
        print(f"\nExcel summary: {excel_path}")
        workbook_written = True
    except ImportError as exc:
        output_error = f"Excel output skipped: {exc}. Install openpyxl."
        output_error_traceback = traceback.format_exc()
        print(f"[WARNING] {output_error}")
    except Exception as exc:
        output_error = f"Could not save Excel: {type(exc).__name__}: {exc}"
        output_error_traceback = traceback.format_exc()
        print(f"[WARNING] {output_error}")

    report_path = _write_run_report(
        out_dir, len(project_folders), analyzed, skipped, failures,
        workbook_written, output_error, output_error_traceback,
        no_iou_samples=no_iou_samples,
    )
    print(
        f"\nComplete — {analyzed} analyzed, "
        f"{len(skipped)} skipped (missing channel), "
        f"{len(failures)} {'error' if len(failures) == 1 else 'errors'}; "
        f"report: {report_path}"
    )
    if output_error:
        print(f"[WARNING] {output_error}")


def _apply_config(config_path: str) -> None:
    """Override module-level settings from a CellMatchr config file."""
    import json
    global MICROSAM_OUTPUT_ROOT, ANALYSIS_OUTPUT_ROOT, ROI_MASK_FOLDER, ROI_MASK_CHOICES
    global COI_CHANNEL, PM_CHANNEL, IOU_THRESHOLD, COLOCALIZE
    global ROI_CELL_RULE, ANALYSIS_SUBFOLDER_NAME, SAVE_QC_PNG

    with open(filesystem_path(config_path)) as f:
        cfg = json.load(f)

    # MICROSAM_OUTPUT_ROOT = segmentation folder (project sub-dirs live here)
    seg_root = cfg.get("ana_microsam_output_root", "").strip()
    if seg_root:
        MICROSAM_OUTPUT_ROOT = seg_root

    # ANALYSIS_OUTPUT_ROOT = Analysis folder (combined CSV/Excel go here)
    ana_root = cfg.get("output_root_folder", "").strip()
    if ana_root:
        ANALYSIS_OUTPUT_ROOT = ana_root
    elif not seg_root:
        # fallback: old configs that only set output_root_folder
        fallback = cfg.get("output_root_folder", "").strip()
        if fallback:
            MICROSAM_OUTPUT_ROOT = fallback

    roi_folder = cfg.get("ana_roi_mask_folder", "").strip()
    ROI_MASK_FOLDER = roi_folder  # may be empty — that's OK, ROI analysis will be skipped

    ROI_MASK_CHOICES = {}
    saved = cfg.get("ana_roi_mask_choices")
    if (roi_folder and isinstance(saved, dict)
            and saved.get("context") == roi_choice_context(MICROSAM_OUTPUT_ROOT, roi_folder)
            and isinstance(saved.get("samples"), dict)):
        ROI_MASK_CHOICES = saved["samples"]

    try:
        COI_CHANNEL = int(cfg.get("ana_red_channel", COI_CHANNEL))
    except (ValueError, TypeError):
        pass
    try:
        PM_CHANNEL = int(cfg.get("ana_pv_channel", PM_CHANNEL))
    except (ValueError, TypeError):
        pass
    try:
        IOU_THRESHOLD = float(cfg.get("ana_iou_threshold", IOU_THRESHOLD))
    except (ValueError, TypeError):
        pass

    brightfield = run_is_brightfield(MICROSAM_OUTPUT_ROOT, cfg)
    COLOCALIZE = bool(cfg.get("ana_coloc_enabled", True)) and not brightfield
    if brightfield:
        COI_CHANNEL = 0
    else:
        planned = read_run_progress(MICROSAM_OUTPUT_ROOT).get("channels")
        if isinstance(planned, list) and len(planned) == 1 and type(planned[0]) is int:
            COI_CHANNEL = planned[0]
            COLOCALIZE = False

    if cfg.get("ana_roi_cell_rule") in ("centroid", "any_pixel"):
        ROI_CELL_RULE = cfg["ana_roi_cell_rule"]
    if cfg.get("ana_subfolder_name", "").strip():
        ANALYSIS_SUBFOLDER_NAME = cfg["ana_subfolder_name"].strip()
    if cfg.get("ana_save_qc") is not None:
        SAVE_QC_PNG = bool(cfg["ana_save_qc"])

    global APPLY_PARTIAL_VALIDATION
    if cfg.get("apply_partial_validation") is not None:
        APPLY_PARTIAL_VALIDATION = bool(cfg["apply_partial_validation"])


if __name__ == "__main__":
    import argparse
    _parser = argparse.ArgumentParser(description="CellMatchr Analysis")
    _parser.add_argument(
        "--config",
        default=os.path.expanduser("~/.cellmatchr/config.json"),
        help="Path to CellMatchr config JSON",
    )
    _parser.add_argument(
        "--use-saved-reviews", action="store_true",
        help="Use saved individual decisions per image, including incomplete reviews",
    )
    _args, _ = _parser.parse_known_args()
    if os.path.exists(_args.config):
        _apply_config(_args.config)
    main(use_saved_reviews=_args.use_saved_reviews)
