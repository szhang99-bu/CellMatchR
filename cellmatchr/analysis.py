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
    from .decision_profiles import active_decisions
    from .analysis_inputs import (DRAWN_MASK_MISSING, DRAWN_MASK_NAME,
                                  analysis_samples, fully_reviewed, image_channels, imported_tissue_mask, saved_label_names,
                                  sample_output_subfolder)
    from .analysis_measurements import (METRICS, SLIDE_AXES, add_slide_coordinates, cell_counts, combine_rois,
                                        consolidate_groups, default_measurements, filter_labels, label_title, label_token,
                                        iou_input_channels, load_iou_reports, load_measurements, measure_regions, roi_title)
    from .analysis_report import add_output_hyperlinks, composite_preview, relative_output_link, write_counts_sheet, write_project_report
    from .slide_signal import read_run_progress, run_is_brightfield
    from .roi_review import roi_review_complete
    from .slide_roi_preview import (IMPORTED_CROP, is_drawn_slide_crop, slide_crop_mask,
                                    slide_crop_xywh, slide_roi_for_sample, slide_vector_for_sample)
    from .roi_mask_matching import (SLIDE_MASK_SUFFIXES, chosen_roi_path, normalize_name_for_matching, roi_choice_context,
                                    roi_mask_files, roi_mask_plane, roi_match_candidates, saved_roi_alignment)
    from .file_paths import filesystem_path, matching_paths, prediction_channel, read_tiff
    from .validation_state import get_change_state, get_validation_tsv_path
else:
    from channel_checks import blocked_samples
    from decision_profiles import active_decisions
    from analysis_inputs import (DRAWN_MASK_MISSING, DRAWN_MASK_NAME,
                                 analysis_samples, fully_reviewed, image_channels, imported_tissue_mask, saved_label_names,
                                 sample_output_subfolder)
    from analysis_measurements import (METRICS, SLIDE_AXES, add_slide_coordinates, cell_counts, combine_rois,
                                       consolidate_groups, default_measurements, filter_labels, label_title, label_token,
                                       iou_input_channels, load_iou_reports, load_measurements, measure_regions, roi_title)
    from analysis_report import add_output_hyperlinks, composite_preview, relative_output_link, write_counts_sheet, write_project_report
    from slide_signal import read_run_progress, run_is_brightfield
    from roi_review import roi_review_complete
    from slide_roi_preview import (IMPORTED_CROP, is_drawn_slide_crop, slide_crop_mask,
                                   slide_crop_xywh, slide_roi_for_sample, slide_vector_for_sample)
    from roi_mask_matching import (SLIDE_MASK_SUFFIXES, chosen_roi_path, normalize_name_for_matching, roi_choice_context,
                                   roi_mask_files, roi_mask_plane, roi_match_candidates, saved_roi_alignment)
    from file_paths import filesystem_path, matching_paths, prediction_channel, read_tiff
    from validation_state import get_change_state, get_validation_tsv_path


# =============================================================================
# USER SETTINGS
# =============================================================================

MICROSAM_OUTPUT_ROOT = ""   # input: segmentation folder containing project sub-dirs
ANALYSIS_OUTPUT_ROOT  = ""   # output: where combined CSV/Excel are written

# Optional ROI masks from the scanner converter or imported files.
# The whole-image setting also bypasses regions saved by the converter.
ROI_MASK_FOLDER = ""
ROI_MASK_CHOICES = {}
REGION_MODE = "auto"
REGION_MODES = {"auto": "Auto", "roi": "Use ROI", "whole": "Use whole image"}

# Channel indices (0-based), matching segmentation output
COI_CHANNEL = 1   # Cell of Interest channel
COLOCALIZE = True
PM_CHANNEL  = 3   # Protein Marker channel

IOU_THRESHOLD = 0.35
NO_IOU_FOUND = "No IoU found"

# "centroid" = object inside ROI if centroid is inside
# "any_pixel" = object inside ROI if any pixel touches ROI
ROI_CELL_RULE = "centroid"

# Legacy CLI only, when --use-saved-reviews is omitted. The measurement
# workflow always uses the current saved decisions for each image.
APPLY_PARTIAL_VALIDATION = False

# Populated in main(): {channel:int -> bool} — True only when every image in the
# run carries the completion marker for that channel.
CHANNEL_FULLY_VALIDATED = {}
MEASUREMENT_PLAN = None
MEASUREMENT_OUTPUT_DEFAULT = False
ANALYSIS_PROJECT = ""
IMPORTED_INPUTS = []
REVIEWED_ONLY = False
IOU_REPORT = None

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


def _missing_measurement_channels(project_folder, predictions, intensity):
    missing = {}
    for channel in sorted(predictions | intensity):
        absent = []
        if channel in predictions and not _matching_files(project_folder, PRED_TIFF_PATTERN.format(ch=channel)):
            absent.append("prediction mask")
        if channel in intensity and not _matching_files(project_folder, SPLIT_TIFF_PATTERN.format(ch=channel)):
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
        # Keep custom decisions such as "NA" and "001" intact.
        df = pd.read_csv(tsv_path, sep="\t", keep_default_na=False, dtype=str)
        df.columns = [c.strip() for c in df.columns]
        df = df.rename(columns={c: c.lower() for c in df.columns})
        if "decision" not in df.columns or "roi_id" not in df.columns:
            print(f"  [WARNING] Validation TSV missing expected columns: {list(df.columns)}")
            return None
        df["roi_id"] = pd.to_numeric(df["roi_id"]).astype(int)
        df = df.drop_duplicates(subset="roi_id", keep="last")
        decisions = df["decision"].astype(str).str.upper().str.strip()
        labels = df["roi_id"]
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


def is_validation_complete(project_folder, channel, *, within_roi=False):
    """Accept a completed ROI review only for measurements clipped to that ROI."""
    masks = _matching_files(project_folder, PRED_TIFF_PATTERN.format(ch=channel))
    selected_mask = masks[-1] if masks else ""
    status = get_change_state(project_folder, channel, selected_mask)["status"]
    if status == "unknown":
        return False
    if within_roi and roi_review_complete(project_folder, channel, selected_mask):
        return True
    if status == "pending":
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
    candidates = candidates.sort_values(["iou", source_col, target_col], ascending=[False, True, True])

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

def apply_saved_review(project_folder, label_img, channel, ch_token, mask_path, *, use_saved_reviews,
                       within_roi=False):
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

    complete = is_validation_complete(project_folder, channel, within_roi=within_roi)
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
    if (not channel_done or (change_state["status"] == "pending" and not complete)) \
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
    print(f"  {ch_token}: {tag} saved labels before ROI selection · "
          f"{len(val_data['yes_labels'])} YES  "
          f"{len(val_data['no_labels'])} NO  "
          f"{len(val_data['maybe_labels'])} MAYBE  "
          f"{len(artifacts)} ARTIFACT")
    return label_img, val_data, status

def _object_decisions(ids, decisions):
    """Display missing reviews explicitly, including blank decisions in older TSVs."""
    return ids.map(decisions).fillna("Unlabeled").replace("", "Unlabeled")


def _combined_decisions(regions, sources, decisions):
    """A new connected component can contain several differently labeled objects."""
    from scipy.ndimage import find_objects

    result = {}
    for region_id, bounds in enumerate(find_objects(regions), start=1):
        if bounds is None:
            continue
        component = regions[bounds] == region_id
        contributors = []
        for channel, source in sources.items():
            for roi_id in np.unique(source[bounds][component]):
                if roi_id:
                    word = decisions[channel].get(roi_id) or "Unlabeled"
                    contributors.append(f"Ch {channel} #{roi_id} {word}")
        result[region_id] = " | ".join(contributors)
    return result


def analyze_project_folder(project_folder, *, use_saved_reviews=False, label_names=None):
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

    have_roi = roi_mask is not None

    def _add_val_columns(summary, ch_token, val_status, val_data, props):
        summary[f"{ch_token}_validation_status"] = val_status
        applied = val_status in ("complete", "partial_applied") and val_data is not None
        decisions = val_data["label_decisions"] if applied else {}
        summary[f"{ch_token}_artifacts_removed"] = len(val_data["artifact_labels"]) if applied else 0
        props.insert(1, "decision", _object_decisions(props["label"], decisions))
        if val_status == "partial_skipped":
            # The legacy CLI can explicitly ignore partial reviews.
            props["decision"] = "Review not applied"
            return
        whole = props["decision"].value_counts()
        inside = props.loc[props["inside_roi"].astype(bool), "decision"].value_counts() if have_roi else None
        names = {"YES": "validation_yes", "NO": "validation_no", "MAYBE": "validation_maybe"}
        for word in sorted(set(label_names or {}) | set(decisions.values())):
            if word and word != "ARTIFACT":
                names.setdefault(word, f"custom_{label_token(word)}")
        names["Unlabeled"] = "unlabeled"
        for word, suffix in names.items():
            summary[f"{ch_token}_{suffix}_whole_image"] = whole.get(word, 0)
            summary[f"{ch_token}_{suffix}_in_roi"] = inside.get(word, 0) if have_roi else None

    coi_labels, coi_val_data, coi_val_status = apply_saved_review(
        project_folder, coi_labels, COI_CHANNEL, coi_ch, coi_label_path, use_saved_reviews=use_saved_reviews)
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
        add_slide_coordinates(props, _slide_origin(project_folder, coi_labels.shape, True, summary))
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
    pm_labels,  pm_val_data,  pm_val_status  = apply_saved_review(
        project_folder, pm_labels, PM_CHANNEL, pm_ch, pm_label_path, use_saved_reviews=use_saved_reviews)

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
    origin = _slide_origin(project_folder, coi_labels.shape, True, summary)
    add_slide_coordinates(coi_props, origin)
    add_slide_coordinates(pm_props, origin)

    for token, props in ((coi_ch, coi_props), (pm_ch, pm_props)):
        by_id = props.set_index("label")["decision"]
        for pairs in (coi_to_pm_matches, pm_to_coi_matches, coi_to_pm_iou, pm_to_coi_iou):
            pairs[f"{token}_decision"] = pairs[f"{token}_label"].map(by_id)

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

def _measurement_summary(project_name, plan):
    row = {"project_name": project_name, "roi_cell_counting_rule": ROI_CELL_RULE,
           "roi_mask_file": "", "roi_area_pixels": None}
    for spec in plan:
        row[f"{spec.key}_count"] = None
        row[f"{spec.key}_in_roi_count"] = None
        for metric in spec.metrics:
            for column in METRICS[metric][1]:
                row[f"{spec.key}_average_{column}"] = None
                row[f"{spec.key}_in_roi_average_{column}"] = None
    return row


def _iou_output(project_folder, predictions, decisions, report, prefix, summary, original, slide_origin=None):
    first, second = report.channels
    left, right = f"ch{first}", f"ch{second}"
    masks = predictions[first], predictions[second]
    if masks[0].shape != masks[1].shape:
        raise ValueError("The masks for the IoU report have different dimensions.")
    candidates = compute_iou_pairs(*masks, left, right)
    pairs = greedy_one_to_one_iou_matching(candidates, f"{left}_label", f"{right}_label", report.threshold)
    summary[f"{report.key}_threshold"] = report.threshold
    summary[f"{report.key}_matched_pair_count"] = len(pairs)
    summary[f"{report.key}_result"] = NO_IOU_FOUND if pairs.empty else "Matches found"
    for channel, mask, token in zip(report.channels, masks, (left, right)):
        summary[f"{report.key}_{token}_roi_count"] = int(np.count_nonzero(np.unique(mask)))
        summary[f"{report.key}_{token}_matched_roi_count"] = len(pairs)
        label_col = f"{token}_label"
        pairs[f"{token}_decision"] = _object_decisions(pairs[label_col], decisions[channel])
        specs = list(report.measurements_for(channel))
        if not specs:
            continue
        keep = np.where(np.isin(mask, pairs[label_col].to_numpy()), mask, 0) if not pairs.empty else None
        for spec in specs:
            columns = report.matched_columns(channel, spec, slide=slide_origin is not None)
            raw_channel = spec.intensity_channel
            for column in columns.values():
                pairs[column] = np.nan
            if keep is not None and (raw_channel is None or raw_channel in original):
                raw = (read_tiff(find_one_file(project_folder, SPLIT_TIFF_PATTERN.format(ch=raw_channel)))
                       if raw_channel is not None else None)
                values = measure_regions(keep, raw, None, ROI_CELL_RULE, spec,
                                         slide_origin=slide_origin).set_index("roi_id")
                for source, column in columns.items():
                    pairs[column] = pairs[label_col].map(values[source])
            for column in columns.values():
                summary[f"{report.key}_{column}"] = pd.to_numeric(pairs[column], errors="coerce").mean()
    pairs.to_csv(filesystem_path(f"{prefix}_{report.key}_matches.csv"), index=False)
    print(f"  IoU threshold {report.threshold:g} for Channels {first} and {second}: "
          f"{NO_IOU_FOUND if pairs.empty else f'{len(pairs)} matched pairs'}.")
    return pairs


def _import_source(project_folder):
    key = os.path.basename(os.path.dirname(os.path.dirname(project_folder)))
    return next((item.get("source_run") for item in IMPORTED_INPUTS
                 if isinstance(item, dict) and item.get("folder") == key), None)


def _primary_slide_mask(name):
    saved = slide_roi_for_sample(name, run=MICROSAM_OUTPUT_ROOT)
    if not saved and is_drawn_slide_crop(name) and ROI_MASK_FOLDER:
        # Large batches can point directly to an external converter folder.
        candidate = find_roi_mask_for_project(name, ROI_MASK_FOLDER)
        if (candidate and os.path.basename(os.path.dirname(candidate)) == "DONOTDELETE-MASK_FOR_VSI"
                and candidate.lower().endswith(SLIDE_MASK_SUFFIXES)):
            saved = candidate
    return saved


def _slide_origin(project_folder, shape, primary, summary):
    """Resolve the original scene even when 'Use whole image' bypasses ROI clipping."""
    name = os.path.basename(project_folder)
    if not is_drawn_slide_crop(name):
        return None
    if primary:
        path = slide_vector_for_sample(name, MICROSAM_OUTPUT_ROOT) or _primary_slide_mask(name)
    else:
        path = os.path.join(project_folder, IMPORTED_CROP)
        if not os.path.isfile(filesystem_path(path)):
            path = slide_vector_for_sample(name, _import_source(project_folder))
    crop = slide_crop_xywh(path, shape)
    if crop is None:
        summary["slide_coordinate_status"] = "Unavailable (missing or inconsistent crop metadata)"
        print(f"  [WARNING] {name}: cannot verify the slide origin. Whole-slice coordinates left blank.")
        return None, None
    x, y, _, _ = crop
    summary.update(slide_coordinate_status="Full-resolution slice pixels", slide_origin_x=x, slide_origin_y=y)
    return x, y


def _drawn_analysis_region(project_folder, name, shape, primary):
    if not primary:
        saved = os.path.join(project_folder, DRAWN_MASK_NAME)
        if os.path.isfile(filesystem_path(saved)):
            mask = read_tiff(saved) > 0
            if mask.shape != shape or not mask.any():
                raise ValueError("The imported drawn slide ROI does not match this crop.")
            return saved, mask, "imported drawn ROI"
        requires_roi = os.path.isfile(filesystem_path(os.path.join(project_folder, DRAWN_MASK_MISSING)))
        if is_drawn_slide_crop(name) and not requires_roi:
            source = _import_source(project_folder)
            if source:
                requires_roi = True
                known = slide_roi_for_sample(name, run=source)
                if known:
                    mask, alignment = slide_crop_mask(known, shape)
                    if not mask.any():
                        raise ValueError("The drawn slide ROI has no pixels inside this crop.")
                    return known, mask, alignment
    else:
        saved = _primary_slide_mask(name)
        if saved:
            mask, alignment = slide_crop_mask(saved, shape)
            if not mask.any():
                raise ValueError("The drawn slide ROI has no pixels inside this crop.")
            return saved, mask, alignment
        requires_roi = is_drawn_slide_crop(name)
    if requires_roi:
        raise ValueError("Drawn slide ROI missing or ambiguous. Restore the converter ROI mask for this crop.")
    return None, None, ""


def _measurement_regions(project_folder, name, shape, primary_input, summary):
    """Resolve the hard pixel boundary and optional additional statistics mask."""
    summary["analysis_region"] = "whole image"
    if REGION_MODE == "whole":
        summary["roi_cell_counting_rule"] = ""
        return None, None
    drawn_path, boundary, alignment = _drawn_analysis_region(project_folder, name, shape, primary_input)
    if boundary is not None:
        summary.update(analysis_region="drawn slide ROI", drawn_roi_alignment=alignment,
                       roi_mask_file=os.path.basename(drawn_path))
    mask_path = (find_roi_mask_for_project(name, ROI_MASK_FOLDER) if primary_input
                 else imported_tissue_mask(project_folder))
    tissue_mask = None
    if mask_path and (not drawn_path or os.path.realpath(mask_path) != os.path.realpath(drawn_path)):
        choice = ROI_MASK_CHOICES.get(name) if primary_input else None
        try:
            alignment = None
            if isinstance(choice, dict):
                # Use the same original channel the preview was approved against.
                channels, raw = image_channels(project_folder)
                common = channels & raw
                if common:
                    ch = COI_CHANNEL if COI_CHANNEL in common else min(common)
                    reference = find_one_file(project_folder, SPLIT_TIFF_PATTERN.format(ch=ch))
                    alignment = saved_roi_alignment(choice, mask_path, reference, shape)
                if alignment is None:
                    raise ValueError("The mask or image has changed since alignment review. Review it in Step 5.")
            tissue_mask, mask_info = load_roi_mask_from_file(mask_path, shape, alignment=alignment)
            summary.update(tissue_mask_file=os.path.basename(mask_path), **mask_info)
            if boundary is None:
                summary["roi_mask_file"] = os.path.basename(mask_path)
        except (OSError, ValueError, ImportError, IndexError) as error:
            if REGION_MODE == "roi":
                raise ValueError(f"Use ROI requires a valid tissue mask. {error}") from error
            print(f"  [WARNING] ROI mask for {name}: {error}. Using the available image area.")
    if REGION_MODE == "roi":
        if tissue_mask is not None:
            if boundary is None:
                boundary = tissue_mask
                summary["analysis_region"] = "tissue ROI"
            else:
                boundary = boundary & tissue_mask
                summary["analysis_region"] = "drawn slide ROI intersected with tissue ROI"
            tissue_mask = None
        if boundary is None or not boundary.any():
            raise ValueError("Use ROI requires a matching, nonempty region. Check the ROI masks in Step 5.")
        summary["roi_cell_counting_rule"] = "clip to ROI pixels"
    region = boundary if boundary is not None else tissue_mask
    if region is not None:
        summary["roi_area_pixels"] = int(region.sum())
    return boundary, tissue_mask


def analyze_measurements(project_folder, plan, *, use_saved_reviews=True, iou=(), primary_input=True,
                         report_preview=None, count_rows=None, label_names=None):
    name = os.path.basename(project_folder)
    print(f"\n--- Analyzing: {name} ---")
    output = _measurement_output_folder(project_folder, primary_input)
    ensure_dir(output)
    prefix = os.path.join(output, name)
    summary = _measurement_summary(name, plan)
    predictions, decisions = {}, {}
    source_counts = []
    needed = {ch for spec in plan for ch in spec.channels}
    needed.update(ch for report in iou for ch in report.channels)
    use_saved_reviews = use_saved_reviews or any(spec.labels for spec in plan)
    for channel in sorted(needed):
        path = find_one_file(project_folder, PRED_TIFF_PATTERN.format(ch=channel))
        source = read_tiff(path)
        if not predictions:
            shape = source.shape
            boundary, tissue_mask = _measurement_regions(project_folder, name, shape, primary_input, summary)
        if boundary is not None:
            if source.shape != shape:
                raise ValueError("Predicted channels do not share the ROI dimensions.")
            source = np.where(boundary, source, 0)
        labels, review, status = apply_saved_review(
            project_folder, source, channel, f"channel_{channel}", path,
            use_saved_reviews=use_saved_reviews, within_roi=REGION_MODE != "whole")
        predictions[channel] = labels
        decisions[channel] = (review["label_decisions"] if review and status in ("partial_applied", "complete")
                              else {})
        summary[f"channel_{channel}_validation_status"] = status
        # Count source IDs before artifact removal and before any overlapping output groups.
        for index, counts in enumerate(cell_counts(source, decisions[channel], tissue_mask, ROI_CELL_RULE, label_names)):
            scope = summary["analysis_region"]
            token = f"channel_{channel}"
            if index:
                scope += " · inside tissue ROI"
                token += "_in_roi"
            source_counts.append({"Image": name, "Channel": channel, "Region": scope,
                                  **{title: value for _, title, value in counts}})
            for suffix, _, value in counts:
                summary[f"{token}_{suffix}"] = value
        del source

    positions = any(col in SLIDE_AXES for spec in (*plan, *iou)
                    for key in spec.metrics for col in METRICS[key][1])
    slide_origin = None
    if positions:
        # A common offset is safe only when every requested mask is on the same grid.
        crop_shape = shape if all(mask.shape == shape for mask in predictions.values()) else ()
        slide_origin = _slide_origin(project_folder, crop_shape, primary_input, summary)
    if boundary is not None:
        print(f"  Analysis restricted to the {summary['analysis_region']}.")
    region = boundary if boundary is not None else tissue_mask
    if region is not None:
        tifffile.imwrite(filesystem_path(f"{prefix}_roi_mask_resized.tif"),
                         region.astype(np.uint8) * 255)

    tables = []
    grouped = {}
    for spec in plan:
        # Single-channel groups share object IDs. Unions and intersections must
        # be recomputed per group because filtering can split a connected region.
        group = () if spec.operation == "channel" else spec.labels
        grouped.setdefault((spec.source, group), []).append(spec)
    raw_channel = None
    raw = None
    for ((operation, channels), selected), specs in grouped.items():
        if operation == "channel" and all(spec.labels for spec in specs):
            selected = {word for spec in specs for word in spec.labels}
        sources = {ch: filter_labels(predictions[ch], decisions[ch], selected) for ch in channels}
        labels = combine_rois(list(sources.values()), operation)
        object_labels = (decisions[channels[0]] if operation == "channel"
                         else _combined_decisions(labels, sources, decisions))
        del sources
        preview = None
        measured = {}
        for spec in specs:
            channel = spec.intensity_channel
            if channel is not None and channel != raw_channel:
                raw = read_tiff(find_one_file(project_folder, SPLIT_TIFF_PATTERN.format(ch=channel)))
                raw_channel = channel
            intensity = raw if channel is not None else None
            cache_key = (channel, spec.metrics)
            if cache_key not in measured:
                base = measure_regions(labels, intensity, tissue_mask, ROI_CELL_RULE, spec,
                                       slide_origin=slide_origin)
                if boundary is not None and tissue_mask is None:
                    base["inside_roi"] = True
                base.insert(base.columns.get_loc("roi_id") + 1, "decision",
                            _object_decisions(base["roi_id"], object_labels))
                measured[cache_key] = base
            table = measured[cache_key]
            if operation == "channel" and spec.labels:
                table = table.loc[table["decision"].isin(spec.labels)].copy()
            table["measurement"] = spec.key
            table["cell_labels"] = label_title(spec.labels)
            tables.append(table)
            summary[f"{spec.key}_count"] = len(table)
            inside = None
            if tissue_mask is not None:
                inside = table.loc[table["inside_roi"].eq(True)]
                summary[f"{spec.key}_in_roi_count"] = len(inside)
            elif boundary is not None:
                inside = table
                summary[f"{spec.key}_in_roi_count"] = len(table)
            for column in spec.columns(slide=slide_origin is not None):
                summary[f"{spec.key}_average_{column}"] = pd.to_numeric(table[column]).mean()
                if inside is not None:
                    summary[f"{spec.key}_in_roi_average_{column}"] = pd.to_numeric(inside[column]).mean()
            print(f"  {roi_title(*spec.source)} · {label_title(spec.labels)}: {len(table)} regions"
                  + (f", measured on Channel {channel}" if channel is not None else ""))
            if SAVE_QC_PNG and preview is None and intensity is not None:
                preview = robust_uint8(intensity)

        if SAVE_QC_PNG:
            if preview is None:
                path = find_one_file(project_folder, SPLIT_TIFF_PATTERN.format(ch=channels[0]), required=False)
                preview = robust_uint8(read_tiff(path)) if path is not None else np.zeros(labels.shape, dtype=np.uint8)
            rgb = np.repeat(preview[..., None], 3, axis=-1)
            if region is not None:
                rgb[thicken_boundary(find_boundaries(region), ROI_BORDER_THICKNESS_PX)] = (0, 220, 255)
            rgb[find_boundaries(labels, mode="inner", background=0)] = (255, 210, 70)
            overlay = specs[0].source_key if operation == "channel" else specs[0].overlay_key
            tifffile.imwrite(filesystem_path(f"{prefix}_{overlay}_QC_overlay.tif"),
                             rgb, photometric="rgb")

    if tables:
        pd.concat(tables, ignore_index=True).to_csv(filesystem_path(f"{prefix}_measurements.csv"), index=False)
    matches = []
    original = image_channels(project_folder)[1] if iou or report_preview is not None else set()
    for report in iou:
        pairs = _iou_output(project_folder, predictions, decisions, report, prefix, summary, original, slide_origin)
        if report_preview is not None:
            matches.append((report.channels, pairs))
    if report_preview is not None:
        def read_original(channel):
            path = find_one_file(project_folder, SPLIT_TIFF_PATTERN.format(ch=channel), required=False)
            return read_tiff(path) if path is not None else None

        try:
            label = summary["analysis_region"]
            image, legend, channels = composite_preview(predictions, original, read_original, matches,
                                                       boundary, region_label=label[0].upper() + label[1:])
            report_preview.update(image=image, legend=legend, channels=channels)
        except (OSError, ValueError) as exc:
            print(f"  [WARNING] First-image composite unavailable: {exc}")
    table = pd.DataFrame([summary])
    table.to_csv(filesystem_path(f"{prefix}_summary.csv"), index=False)
    if count_rows is not None:
        count_rows.extend(source_counts)
    return table


def _measurement_output_folder(sample, primary):
    subfolder = sample_output_subfolder(ANALYSIS_SUBFOLDER_NAME, primary,
                                        os.path.basename(MICROSAM_OUTPUT_ROOT))
    return os.path.join(sample, subfolder)


def _write_run_report(out_dir, total, analyzed, skipped, failures,
                      workbook_written, output_error, output_error_traceback,
                      *, no_iou_samples=(), excluded=0, partial=0):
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
        if excluded or partial:
            report.write(f"{excluded} excluded by review filter, {partial} analyzed with unavailable outputs.\n\n")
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
        "region_mode": REGION_MODE,
        "segmentation_run": os.path.basename(os.path.normpath(MICROSAM_OUTPUT_ROOT)),
        "total_samples": total,
        "analyzed": analyzed,
        "skipped_missing_channel": len(skipped),
        "excluded_unreviewed": excluded,
        "partial_samples": partial,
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


def main(*, use_saved_reviews=False, measurement_output=False, legacy_output=False):
    configured_outputs = not legacy_output and (measurement_output or MEASUREMENT_OUTPUT_DEFAULT)
    inventory = {}
    if configured_outputs:
        sources = analysis_samples(ANALYSIS_PROJECT, MICROSAM_OUTPUT_ROOT, IMPORTED_INPUTS)
        inventory = {path: image_channels(path) for _, path, _ in sources}
        project_folders = [path for _, path, _ in sources if inventory[path][0]]
    else:
        project_folders = get_project_folders(MICROSAM_OUTPUT_ROOT)
        sources = []
    if not project_folders:
        message = f"No project folders found in: {MICROSAM_OUTPUT_ROOT}"
        print(f"[ERROR] {message}")
        out_dir = ANALYSIS_OUTPUT_ROOT or MICROSAM_OUTPUT_ROOT or "."
        ensure_dir(out_dir)
        report_path = _write_run_report(
            out_dir, 0, 0, [], [], False, message, "",
        )
        print(
            f"\nComplete — 0 analyzed, 0 skipped (missing channel), "
            f"0 errors; report: {report_path}"
        )
        return

    # Keep custom count columns even on images with zero cells of that type.
    # Read only saved labels here, never whole images or prediction masks.
    samples = ((path, ch) for path in project_folders
               for ch in (inventory[path][0] if configured_outputs else _analysis_channels()))
    label_names = saved_label_names(samples)
    label_names.update({row["word"].upper(): row["word"] for row in active_decisions()})
    plan = None
    iou = []
    if configured_outputs:
        predicted = set().union(*(masks for masks, _ in inventory.values()))
        plan = default_measurements(predicted) if MEASUREMENT_PLAN is None else load_measurements(MEASUREMENT_PLAN)
        iou = load_iou_reports(IOU_REPORT) if len(predicted) > 1 else []
        for spec in plan:
            for word in spec.labels:
                label_names.setdefault(word, word)
        plan = consolidate_groups(plan, label_names)
        # All and IoU-only runs use the same per-image decisions as a label subset.
        use_saved_reviews = True
        if not plan and not iou:
            raise ValueError("No ROI measurements are configured, or the run has no prediction masks.")
    print(f"Found {len(project_folders)} project folder(s).")
    if plan is None and len(_analysis_channels()) == 1:
        print(f"Single-channel analysis on channel {COI_CHANNEL}.")

    missing_inputs = {pf: _missing_channel_inputs(pf) for pf in project_folders} if plan is None else {}

    # Preserve the all-images validation gate for legacy CLI runs.
    global CHANNEL_FULLY_VALIDATED
    CHANNEL_FULLY_VALIDATED = {}
    review_channels = _analysis_channels() if plan is None else sorted({ch for spec in plan for ch in spec.channels})
    if iou:
        review_channels = sorted(set(review_channels) | {ch for report in iou for ch in report.channels})
    within_roi = plan is not None and REGION_MODE != "whole"
    for ch in review_channels:
        CHANNEL_FULLY_VALIDATED[ch] = bool(project_folders) and all(
            is_validation_complete(pf, ch, within_roi=within_roi) for pf in project_folders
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
    count_rows = []
    skipped = []
    failures = []
    analyzed = 0
    excluded = partial = 0
    first = None
    out_dir = ANALYSIS_OUTPUT_ROOT or MICROSAM_OUTPUT_ROOT
    source_info = {path: (title, primary) for title, path, primary in sources}
    base_summary = _measurement_summary("", plan) if plan is not None else {}
    metric_columns = [key for key in base_summary if key not in (
        "project_name", "roi_cell_counting_rule", "roi_mask_file", "roi_area_pixels")]
    metric_columns.extend(column for report in iou for column in report.summary_columns())

    def incomplete_row(name, status, channels="", error=""):
        if plan is None:
            return _incomplete_summary_row(name, status, channels, error)
        return dict(_measurement_summary(name, plan), analysis_status=status,
                    missing_channels=channels, error=error)

    for project_folder in tqdm(project_folders, desc="Analyzing projects"):
        project_name = os.path.basename(project_folder)
        missing = missing_inputs.get(project_folder, {})
        selected_plan = plan
        selected_iou = iou
        missing_outputs = []
        if plan is not None:
            predicted, raw = inventory[project_folder]
            title, primary = source_info[project_folder]
            if REVIEWED_ONLY and not fully_reviewed(project_folder, predicted, within_roi=within_roi):
                excluded += 1
                row = incomplete_row(project_name, "excluded_unreviewed")
                all_summaries.append(pd.DataFrame([dict(row, source_project=title)]))
                continue
            selected_plan = [
                spec for spec in plan if set(spec.channels) <= predicted
                and (spec.intensity_channel is None or spec.intensity_channel in raw)]
            missing_outputs = [spec.key for spec in plan if spec not in selected_plan]
            selected_iou = []
            for report in iou:
                masks, intensity = iou_input_channels(report)
                if masks <= predicted:
                    selected_iou.append(report)
                    if absent := sorted(intensity - raw):
                        missing_outputs.append(f"{report.key} intensity on {', '.join(f'ch{ch}' for ch in absent)}")
                else:
                    missing_outputs.append("IoU report" if report.legacy_name else report.key)
            if not selected_plan and not selected_iou:
                masks = {ch for report in iou for ch in report.channels}
                masks.update(ch for spec in plan for ch in spec.channels)
                intensity = {spec.intensity_channel for spec in plan if spec.intensity_channel is not None}
                missing = _missing_measurement_channels(project_folder, masks, intensity)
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
            row = incomplete_row(project_name, "skipped_missing_channel", channels, reason)
            if plan is not None:
                row.update(source_project=title, unavailable_outputs=", ".join(missing_outputs))
            all_summaries.append(pd.DataFrame([row]))
            continue
        try:
            preview = {} if plan is not None and first is None else None
            if plan is None:
                summary_df = analyze_project_folder(project_folder, use_saved_reviews=use_saved_reviews,
                                                    label_names=label_names)
            else:
                sample_counts = []
                summary_df = analyze_measurements(project_folder, selected_plan, use_saved_reviews=use_saved_reviews,
                                                  iou=selected_iou, primary_input=primary, report_preview=preview,
                                                  count_rows=sample_counts, label_names=label_names)
                out = _measurement_output_folder(project_folder, primary)
                prefix = os.path.join(out, project_name)
                summary_df["source_project"] = title
                summary_df["unavailable_outputs"] = ", ".join(missing_outputs)
                summary_df["segmentation_output_folder"] = relative_output_link(out, out_dir)
                summary_df["individual_objects_file"] = (
                    relative_output_link(f"{prefix}_measurements.csv", out_dir) if selected_plan else "")
                for report in selected_iou:
                    summary_df[f"{report.key}_matched_objects_file"] = relative_output_link(
                        f"{prefix}_{report.key}_matches.csv", out_dir)
                if missing_outputs:
                    partial += 1
                    print(f"  [PARTIAL] Unavailable outputs: {', '.join(missing_outputs)}")
            summary_df["analysis_status"] = "analyzed"
            summary_df["missing_channels"] = ""
            summary_df["error"] = ""
            all_summaries.append(summary_df)
            if plan is not None:
                count_rows.extend({"Project": title, **counts} for counts in sample_counts)
            if preview is not None:
                first = (summary_df.iloc[0].to_dict(), preview.get("image"),
                         preview.get("legend", []), preview.get("channels", []))
            analyzed += 1
        except Exception as exc:
            print(f"\n[ERROR] Failed project: {project_name}\n{exc}")
            failures.append({
                "sample": project_name, "path": project_folder,
                "type": type(exc).__name__, "message": str(exc),
                "traceback": traceback.format_exc(),
            })
            row = incomplete_row(project_name, "error", error=f"{type(exc).__name__}: {exc}")
            if plan is not None:
                row.update(source_project=title)
            all_summaries.append(pd.DataFrame([row]))

    combined = pd.concat(all_summaries, ignore_index=True)
    per_image_counts = pd.DataFrame(count_rows).fillna(0)
    for column in per_image_counts:
        if column.startswith("Label · "):
            per_image_counts[column] = per_image_counts[column].astype(int)
    for column in combined:
        if column.startswith("channel_") and "_custom_" in column and column.endswith("_count"):
            total = column.partition("_custom_")[0] + "_total_count"
            combined.loc[combined[total].notna() & combined[column].isna(), column] = 0
    no_iou_samples = (
        combined.loc[combined["iou_result"] == NO_IOU_FOUND, "project_name"].tolist()
        if "iou_result" in combined else []
    )

    # Combined outputs go to ANALYSIS_OUTPUT_ROOT (the Analysis folder),
    # not MICROSAM_OUTPUT_ROOT (the Segmentation folder).
    ensure_dir(out_dir)

    workbook_written = False
    output_error = ""
    output_error_traceback = ""
    try:
        excel_path = os.path.join(out_dir, "combined_analysis_summary.xlsx")
        if plan is not None:
            for column in metric_columns:
                if column not in combined:
                    combined[column] = None
        with pd.ExcelWriter(filesystem_path(excel_path), engine="openpyxl") as writer:
            combined.to_excel(writer, sheet_name="Summary", index=False)
            if plan is not None:
                write_counts_sheet(writer, per_image_counts)
                pd.DataFrame([{
                    "measurement": spec.key, "roi_source": roi_title(*spec.source),
                    "intensity_channel": spec.intensity_channel,
                    "cell_labels": label_title(spec.labels),
                    "metrics": "Count, " + ", ".join(METRICS[key][0] for key in spec.metrics),
                } for spec in plan]).to_excel(writer, sheet_name="Measurement plan", index=False)
                add_output_hyperlinks(writer.sheets["Summary"], combined)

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
        if plan is not None:
            write_project_report(out_dir, combined, metric_columns, first, {
                "Images found": len(project_folders), "Analyzed": analyzed,
                "Partially analyzed": partial, "Excluded by review filter": excluded,
                "Skipped for missing channels": len(skipped), "Errors": len(failures),
                "Analysis region": REGION_MODES[REGION_MODE],
            }, iou=iou, cell_counts=per_image_counts)
            print(f"  Report: {os.path.join(out_dir, 'analysis_report.html')}")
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
        excluded=excluded, partial=partial,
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
    global ROI_CELL_RULE, ANALYSIS_SUBFOLDER_NAME, SAVE_QC_PNG, MEASUREMENT_PLAN, MEASUREMENT_OUTPUT_DEFAULT
    global ANALYSIS_PROJECT, IMPORTED_INPUTS, REVIEWED_ONLY, IOU_REPORT, REGION_MODE

    with open(filesystem_path(config_path)) as f:
        cfg = json.load(f)
    MEASUREMENT_PLAN = cfg.get("ana_measurements")
    MEASUREMENT_OUTPUT_DEFAULT = bool(cfg.get("ana_measurement_output", MEASUREMENT_PLAN is not None))
    ANALYSIS_PROJECT = str(cfg.get("project_output_folder") or "")
    IMPORTED_INPUTS = cfg.get("ana_imports") or []
    REVIEWED_ONLY = bool(cfg.get("ana_reviewed_only"))
    REGION_MODE = cfg.get("ana_region_mode", "auto")
    if REGION_MODE not in REGION_MODES:
        raise ValueError("Choose Auto, Use ROI or Use whole image in Step 5.")
    if REGION_MODE == "roi":
        MEASUREMENT_OUTPUT_DEFAULT = True
    IOU_REPORT = cfg.get("ana_iou_report")

    # MICROSAM_OUTPUT_ROOT = segmentation folder (project sub-dirs live here)
    seg_root = cfg.get("ana_microsam_output_root", "").strip()
    if seg_root or IMPORTED_INPUTS:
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
    ROI_MASK_FOLDER = "" if REGION_MODE == "whole" else roi_folder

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
    _output = _parser.add_mutually_exclusive_group()
    _output.add_argument("--measurement-output", action="store_true", help="Export the selected ROI measurements")
    _output.add_argument("--legacy-output", action="store_true", help="Export the original object matching report")
    _args, _ = _parser.parse_known_args()
    if os.path.exists(_args.config):
        _apply_config(_args.config)
    main(use_saved_reviews=_args.use_saved_reviews, measurement_output=_args.measurement_output,
         legacy_output=_args.legacy_output)
