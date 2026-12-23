"""Portable training curves and before/after validation for saved models."""

from __future__ import annotations

import csv
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .config import load_project_config, project_tile_geometry
from .file_paths import read_tiff
from .microsam2 import DEFAULT_MODEL as MICROSAM2_MODEL, MicroSam2
from .training_history import learning_curve, read_history, save_history

_DEFAULT_MODELS = {"cellpose": "cpsam", "microsam": "vit_b_lm",
                   "stardist": "2D_versatile_fluo", "microsam2": MICROSAM2_MODEL}


def _predict_mask(raw: np.ndarray, backend: str, model_name: str,
                  preprocess: str, *, tile_shape: tuple[int, int],
                  halo: tuple[int, int], architecture: str | None = None,
                  native_brightfield: np.ndarray | None = None) -> np.ndarray:
    """Run the same backend preprocessing and tiled predictor as segmentation."""
    from . import segmentation as seg
    import torch

    device = ("cuda" if torch.cuda.is_available() else
              "mps" if hasattr(torch.backends, "mps") and
              torch.backends.mps.is_available() else "cpu")
    model_name = model_name or _DEFAULT_MODELS.get(backend, "")
    predictor = segmenter = cellpose_model = None
    runtime = nullcontext()
    kwargs = {}
    if native_brightfield is not None and backend in ("cellpose", "microsam2"):
        kwargs["native_brightfield"] = native_brightfield
    if backend == "cellpose":
        from cellpose import models
        cellpose_model = models.CellposeModel(gpu=device != "cpu",
                                             pretrained_model=model_name)
    elif backend == "microsam2":
        runtime = MicroSam2(model_name, device)
    elif backend == "stardist":
        from .stardist_runtime import BUILTIN_MODEL, StarDistRuntime
        if model_name == BUILTIN_MODEL or Path(model_name).is_dir():
            runtime = StarDistRuntime("" if model_name == BUILTIN_MODEL else model_name)
        else:
            from stardist.models import StarDist2D
            runtime = nullcontext(StarDist2D.from_pretrained(model_name))
    elif backend == "microsam":
        from micro_sam.automatic_segmentation import get_predictor_and_segmenter
        from .retraining import microsam_architecture
        location = Path(model_name)
        custom = location.is_file()
        predictor, segmenter = get_predictor_and_segmenter(
            model_type=(architecture or microsam_architecture(model_name)) if custom else model_name,
            device=device, checkpoint=str(location) if custom else None)
        kwargs["min_size"] = 0
    else:
        raise ValueError(f"Unsupported backend: {backend}")

    override = {"PREPROCESS_MODE": preprocess, "MIN_OBJECT_SIZE": 0,
                "MAX_OBJECT_SIZE": 0, "MAX_MAJOR_MINOR_RATIO": 0,
                "RAW_MEAN_MIN": 0, "RAW_MEAN_MAX": 0,
                "SKIP_EMPTY_TILES": False, "TEST_RUN": False,
                "CELLPOSE_VARIANT": "cpsam", "CELLPOSE_DIAMETER": 0,
                "CELLPOSE_FLOW_THRESHOLD": .4,
                "CELLPOSE_CELLPROB_THRESHOLD": 0}
    if backend == "microsam2":
        override["MICROSAM2_PREPROCESS_MODE"] = preprocess
    previous = {key: getattr(seg, key) for key in override}
    try:
        for key, value in override.items():
            setattr(seg, key, value)
        with runtime as runtime_model:
            if backend == "microsam2":
                kwargs["microsam2_model"] = runtime_model
            elif backend == "stardist":
                kwargs["stardist_model"] = runtime_model
            return seg.segment_by_tiling(
                predictor, segmenter, raw,
                tile_shape, halo, 2, cellpose_model=cellpose_model, **kwargs)
    finally:
        for key, value in previous.items():
            setattr(seg, key, value)


# Key, display name, explanation, direction of improvement, percentage.
METRICS = (
    ("f1", "F1 score", "Balance of precision and recall", 1, True),
    ("precision", "Precision", "Share of detections that matched a cell", 1, True),
    ("recall", "Recall", "Share of reference cells detected", 1, True),
    ("mean_matched_iou", "Mean matched IoU", "Mask overlap for matched cells only", 1, True),
    ("predicted_count", "Detections", "All predicted objects", 0, False),
    ("true_positive", "Matched cells", "One prediction per reference cell", 1, False),
    ("missed_cell", "Missed cells", "Reference cells without a match", -1, False),
    ("false_positive", "False positives", "Detections without a match", -1, False),
)


def _scores(tp, fp, fn, summed_iou, threshold):
    """Undefined ratios stay blank so an empty comparison cannot look like a gain."""
    return {"true_positive": tp, "false_positive": fp, "missed_cell": fn,
            "reference_count": tp + fn, "predicted_count": tp + fp,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            "mean_matched_iou": summed_iou / tp if tp and summed_iou is not None else None,
            "iou_threshold": threshold}


def object_scores(predicted: np.ndarray, truth: np.ndarray,
                  threshold: float = .5) -> dict:
    """Greedy one-to-one object matching at an explicit IoU threshold."""
    return _object_matches(predicted, truth, threshold)[0]


def _object_matches(predicted, truth, threshold=.5):
    """Return scores, visible truth IDs and the subset with a one-to-one match."""
    if predicted.shape != truth.shape:
        raise ValueError("Validation mask dimensions differ")
    pred_ids, pred_count = np.unique(predicted[predicted > 0], return_counts=True)
    true_ids, true_count = np.unique(truth[truth > 0], return_counts=True)
    pred_area = dict(zip(pred_ids.tolist(), pred_count.tolist()))
    true_area = dict(zip(true_ids.tolist(), true_count.tolist()))
    both = (predicted > 0) & (truth > 0)
    pairs, intersections = np.unique(
        np.stack((predicted[both], truth[both]), axis=1), axis=0,
        return_counts=True) if np.any(both) else (np.empty((0, 2)), [])
    candidates = []
    for (pred_id, true_id), intersection in zip(pairs, intersections):
        iou = intersection / (pred_area[int(pred_id)] + true_area[int(true_id)] - intersection)
        if iou >= threshold:
            candidates.append((iou, int(pred_id), int(true_id)))
    used_pred, used_true = set(), set()
    summed_iou = 0.0
    for iou, pred_id, true_id in sorted(candidates, reverse=True):
        if pred_id not in used_pred and true_id not in used_true:
            used_pred.add(pred_id)
            used_true.add(true_id)
            summed_iou += float(iou)
    tp = len(used_pred)
    fp = len(pred_area) - tp
    fn = len(true_area) - tp
    return _scores(tp, fp, fn, summed_iou, threshold), true_area.keys(), used_true


def _score_field(original, trained, truth, manual_ids):
    """Measure recovery of corrections using the same matches as the full score."""
    before, visible, found_before = _object_matches(original, truth)
    after, _, found_after = _object_matches(trained, truth)
    result = {"before": before, "after": after}
    if manual_ids is not None:
        additions = visible & set(manual_ids)
        result["manual_additions"] = {
            "reference_count": len(additions), "before": len(additions & found_before),
            "after": len(additions & found_after)}
    return result


def compare_scores(records: list[dict]) -> dict:
    """Pool object counts after matching within each field. Support older reports."""
    def pooled(stage):
        rows = [entry[stage] for entry in records]
        overlap = None
        if all(not row["true_positive"] or row.get("mean_matched_iou") is not None
               for row in rows):
            overlap = sum(row["true_positive"] * (row.get("mean_matched_iou") or 0)
                          for row in rows)
        return _scores(sum(row["true_positive"] for row in rows),
                       sum(row["false_positive"] for row in rows),
                       sum(row["missed_cell"] for row in rows), overlap,
                       rows[0].get("iou_threshold", .5) if rows else .5)

    before, after = pooled("before"), pooled("after")
    changes = {key: (after[key] - before[key] if None not in (before[key], after[key])
                     else None) for key, *_ in METRICS}
    result = {"before": before, "after": after, "change": changes}
    for key in ("validated_cell_count", "artifact_count"):
        if records and all(row.get(key) is not None for row in records):
            result[key] = sum(row[key] for row in records)
    if records and all(row.get("manual_additions") is not None for row in records):
        result["manual_additions"] = {
            key: sum(row["manual_additions"][key] for row in records)
            for key in ("reference_count", "before", "after")}
    return result


def _review_counts(example, labels, roi):
    """Count distinct saved decisions in the displayed field, before target selection."""
    foreground = labels > 0
    if roi is not None:
        foreground &= roi
    present = set(np.unique(labels[foreground]).tolist())
    validated = example.get("validated_ids")
    if validated is None and example.get("label_ids"):
        validated = [i for group in example["label_ids"].values() for i in group]
    artifacts = example.get("rejected_ids")
    return {
        "validated_cell_count": len(present.intersection(validated)) if validated is not None else None,
        "artifact_count": len(present.intersection(artifacts)) if artifacts is not None else None,
    }


def epoch_settings(record: dict) -> dict:
    """Use per-run counts. The legacy 'epochs' field holds the request."""
    return {"Epochs requested": record.get("requested_epochs", record.get("epochs")),
            "Epochs completed": record.get("completed_epochs"),
            "Selected epoch": record.get("selected_epoch")}


def _write_comparison_csv(path: Path, report: dict) -> None:
    """Mirror the comparison table in a spreadsheet, followed by each field."""
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        epochs = epoch_settings(report)
        writer.writerow(["Scope", "Project", "Sample", "Channel", "Validation mode",
                         "Starting model", "Retrained model", "Reference type", "ROI applied",
                         "Reference cells", "Metric", "Before", "After", "Change",
                         "Change unit", "Validated cells", "Artifacts",
                         "Manual additions in reference", "Additions matched before",
                         "Additions matched after", *epochs, "Primary scoring region",
                         "Whole field reference cells", "Whole field before", "Whole field after",
                         "Whole field change", "ROI reference cells", "ROI before", "ROI after", "ROI change"])

        def write_rows(scope, entry, comparison, region, whole, roi):
            added = comparison.get("manual_additions", {})
            for key, label, _, _, percent in METRICS:
                def values(scores):
                    if not scores:
                        return [None] * 4
                    numbers = [scores[stage][key] for stage in ("before", "after", "change")]
                    if percent:
                        numbers = [round(v * 100, 6) if v is not None else None for v in numbers]
                    return [scores["before"]["reference_count"], *numbers]

                if percent:
                    label += " (%)"
                reference, *primary = values(comparison)
                writer.writerow([scope, entry.get("project"), entry.get("sample"),
                                 entry.get("channel"), report["validation_plan"]["mode"],
                                 report["starting_model"], report["model"],
                                 entry.get("review_level"), entry.get("roi_applied"),
                                 reference, label, *primary,
                                 "percentage points" if percent else "objects",
                                 comparison.get("validated_cell_count"), comparison.get("artifact_count"),
                                 added.get("reference_count"), added.get("before"), added.get("after"),
                                 *epochs.values(), region, *values(whole), *values(roi)])

        write_rows("Overall", {}, report["comparison"], report.get("score_scope"),
                   report.get("whole_comparison"), report.get("roi_comparison"))
        for entry in report["validation"]:
            write_rows("Image", entry, compare_scores([entry]), "roi" if entry["roi_applied"] else "whole",
                       compare_scores([entry["whole_scores"]]) if "whole_scores" in entry else None,
                       compare_scores([entry["roi_scores"]]) if "roi_scores" in entry else None)


def validation_overlay(raw: np.ndarray, mask: np.ndarray,
                       destination: Path, *, roi: np.ndarray | None = None) -> None:
    from PIL import Image
    from scipy.ndimage import binary_erosion

    stride = max(1, int(np.ceil(max(raw.shape) / 1100)))
    image = np.asarray(raw[::stride, ::stride], dtype=np.float32)
    labels = mask[::stride, ::stride]
    if roi is not None:
        visible = roi[::stride, ::stride]
        image = np.where(visible, image, 0)
        labels = np.where(visible, labels, 0)
    lo, hi = np.percentile(image, (1, 99.7))
    gray = np.uint8(np.clip((image - lo) / max(hi - lo, 1), 0, 1) * 255)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    edges = (labels > 0) & ~binary_erosion(labels > 0)
    rgb[edges] = (255, 222, 68)
    Image.fromarray(rgb).save(destination)


def _validation_roi(example, shape, warnings):
    """An optional scoring boundary must never expand a partial review."""
    from .retraining import training_roi_mask

    required = example.get("training_roi_path")
    if required:
        return training_roi_mask(required, shape)
    if example.get("roi_only"):
        raise ValueError(f"{example['sample']} requires its reviewed ROI to compute validation scores")
    path = example.get("scoring_roi_path")
    if not path:
        if example.get("scoring_roi_warning"):
            warnings.append(f"{example['sample']} · {example['scoring_roi_warning']}")
        return None, ""
    try:
        return training_roi_mask(path, shape)
    except (OSError, ValueError) as exc:
        warnings.append(f"{example['sample']} · Cannot score the drawn ROI. {exc}")
        return None, ""


def _select_scores(folder, records, warnings):
    """Choose one common scope after all fields have been checked."""
    all_roi = bool(records) and all("roi_scores" in row for row in records)
    all_whole = bool(records) and all("whole_scores" in row for row in records)
    scope = "roi" if all_roi else "whole" if all_whole else "mixed"
    if scope == "whole" and any("roi_scores" in row for row in records):
        warnings.append("Only some validation fields have usable drawn ROIs. The comparison uses "
                        "whole fields for every image. Available ROI scores are listed separately.")
    elif scope == "mixed" and records:
        warnings.append("Some references cover only the reviewed ROI. Other fields use the entire "
                        "validation image or patch. The combined score includes both scopes.")
    for row in records:
        use_roi = all_roi or "whole_scores" not in row
        row.update(row["roi_scores" if use_roi else "whole_scores"], roi_applied=use_roi)
    # A late missing boundary can change the primary scope of earlier previews.
    # Only small rendered previews need to be staged, never full slide arrays.
    for preview in folder.glob("roi_image_*.png"):
        if all_roi:
            preview.replace(folder / preview.name.removeprefix("roi_"))
        else:
            preview.unlink()
    result = {"comparison": compare_scores(records), "score_scope": scope,
              "scoring_warnings": warnings}
    if all_whole:
        result["whole_comparison"] = compare_scores([row["whole_scores"] for row in records])
    if all_roi:
        result["roi_comparison"] = result["comparison"]
    return result


def build_report(project: Path, output: Path, result: dict,
                 validation_examples: list[dict], base_model: str,
                 preprocess: str) -> Path:
    """Write a project-local report and return its JSON path."""
    from .retraining import _native_brightfield

    folder = project / "Training_Reports" / output.name
    folder.mkdir(parents=True, exist_ok=False)
    # A missing event log or a plotting failure must not hide the validation scores.
    warnings = {}
    try:
        history = read_history(output, result["backend"])
    except Exception as exc:
        history = {}
        warnings["history_error"] = str(exc)
    try:
        learning_curve(history, folder / "learning_curve.png")
    except Exception as exc:
        warnings["curve_error"] = str(exc)
    tiling = result.get("training_tiling")
    if tiling:
        tile_shape, halo = tuple(tiling["tile_shape"]), tuple(tiling["halo"])
    else:
        tile_shape, halo = project_tile_geometry(load_project_config(str(project)) or {})
    records, scoring_warnings = [], []
    for index, example in enumerate(validation_examples):
        raw = read_tiff(example["raw"])
        labels = read_tiff(example["mask"])
        roi, alignment = _validation_roi(example, labels.shape, scoring_warnings)
        restricted = bool(example.get("training_roi_path"))
        native = _native_brightfield(example, raw) if preprocess == "native" else None
        if example.get("crop"):
            y0, y1, x0, x1 = example["crop"]
            raw, labels = raw[y0:y1, x0:x1], labels[y0:y1, x0:x1]
            if roi is not None:
                roi = roi[y0:y1, x0:x1]
                if not restricted and not roi.any():
                    scoring_warnings.append(f"{example['sample']} · The validation patch lies outside the drawn ROI.")
                    roi, alignment = None, ""
            if native is not None:
                native = native[y0:y1, x0:x1]
        truth = np.where(np.isin(labels, example["accepted_ids"]), labels, 0)
        options = dict(tile_shape=tile_shape, halo=halo)
        if native is not None:
            options["native_brightfield"] = native
        original = _predict_mask(raw, result["backend"], base_model, preprocess, **options)
        # The new checkpoint's model.json does not exist until reporting ends.
        architecture = result.get("microsam_architecture")
        if architecture:
            options["architecture"] = architecture
        trained = _predict_mask(raw, result["backend"], result["model_path"], preprocess, **options)
        row = {"project": example["project"], "sample": example["sample"],
               "channel": example.get("channel", result.get("channel")),
               "review_level": example.get("review_level", "cell_labels"),
               "crop": example.get("crop"), "scoring_roi_alignment": alignment,
               "training_roi_alignment": example.get("training_roi_alignment", "")}
        manual = example.get("manual_added_ids")
        if not restricted:
            row["whole_scores"] = {**_review_counts(example, labels, None),
                                   **_score_field(original, trained, truth, manual)}
        if roi is not None:
            # Recompute one-to-one IoU on the clipped areas of boundary objects.
            row["roi_scores"] = {**_review_counts(example, labels, roi),
                                 **_score_field(original[roi], trained[roi], truth[roi], manual)}
        for suffix, mask in (("reviewed", truth), ("before", original), ("after", trained)):
            filename = f"image_{index+1}_{suffix}.png"
            validation_overlay(raw, mask, folder / filename, roi=roi if restricted else None)
            if not restricted and roi is not None:
                validation_overlay(raw, mask, folder / ("roi_" + filename), roi=roi)
        records.append(row)
    report = {**warnings, "model": result["name"], "backend": result["backend"],
              "preset": result.get("preset", ""),
              "channel": result.get("channel"), "completed_at": result.get("completed_at"),
              "segmentation_run": result.get("segmentation_run"),
              "starting_model": (result.get("starting_model_name") or base_model or
                                 _DEFAULT_MODELS.get(result["backend"], "")),
              **_select_scores(folder, records, scoring_warnings),
              "model_path": result["model_path"], "validation_plan":
              result["validation_plan"], "history": history,
              "validation": records, "training_sources": result["training_sources"],
              "training_samples": result["training_samples"],
              "training_images": result.get("training_images", []),
              "training_tiling": tiling,
              "repeated_training_tiles": result.get("repeated_training_tiles", 0),
              "limit_training_to_roi": result.get("limit_training_to_roi"),
              "training_roi_warnings": result.get("training_roi_warnings", []),
              "selected_cell_labels": result.get("selected_cell_labels", []),
              "excluded_keys": result["excluded_keys"], "epochs": result["epochs"],
              "requested_epochs": result.get("requested_epochs", result["epochs"]),
              "completed_epochs": result.get("completed_epochs"),
              "selected_epoch": result.get("selected_epoch"),
              "unfinished_review": result.get("unfinished_review", []),
              "allow_completed_only": result.get("allow_completed_only", False),
              "skipped": result.get("skipped", []),
              "advanced": result["advanced"], "preprocess": preprocess}
    if result["backend"] == "microsam2":
        # Compare the two actual Step 3 prediction paths. Document the
        # upstream tiling difference for large fields and built-in weights.
        trained_input = "One model input per project tile"
        report["evaluation_settings"] = {
            "Before": (trained_input if str(base_model).lower().endswith(".pt") else
                       "Built-in model splits project tiles larger than 768 px internally"),
            "After": trained_input,
        }
    path = folder / "report.json"
    try:
        _write_comparison_csv(folder / "validation_metrics.csv", report)
    except OSError as exc:
        # Keep the scores and previews usable even if the extra export fails.
        report["csv_error"] = str(exc)
    try:
        from .training_summary import write_summary
        write_summary(folder, report)
    except Exception as exc:
        report["summary_error"] = str(exc)
    path.write_text(json.dumps(report, indent=2) + "\n")
    return path
