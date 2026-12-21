"""Portable training curves and before/after validation for saved models."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .config import load_project_config, project_tile_geometry
from .file_paths import read_tiff

_DEFAULT_MODELS = {"cellpose": "cpsam", "microsam": "vit_b_lm",
                   "stardist": "2D_versatile_fluo"}


def save_history(output: Path, values: dict) -> None:
    """Keep numeric histories independent of backend-specific log formats."""
    clean = {}
    for key, series in values.items():
        try:
            clean[str(key)] = [float(value) for value in series]
        except (TypeError, ValueError):
            continue
    (output / "learning_history.json").write_text(json.dumps(clean, indent=2) + "\n")


def read_history(output: Path, backend: str) -> dict:
    path = output / "learning_history.json"
    if path.is_file():
        return json.loads(path.read_text())
    if backend != "microsam":
        return {}
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    history = {}
    for event_file in sorted(output.glob("logs/**/events.out.tfevents.*")):
        accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
        accumulator.Reload()
        for tag in accumulator.Tags().get("scalars", []):
            history.setdefault(tag, []).extend(
                (int(point.step), float(point.value)) for point in accumulator.Scalars(tag))
    return {key: [value for _step, value in sorted(set(series))]
            for key, series in history.items()}


def learning_curve(history: dict, destination: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4), dpi=145)
    colors = ("#4c78a8", "#e45756", "#54a24b", "#b279a2")
    shown = 0
    for key in ("train/loss", "validation/loss", "train_loss", "val_loss",
                "loss", "test_loss"):
        series = history.get(key)
        if not series:
            continue
        ax.plot(range(1, len(series) + 1), series, label=key.replace("/", " "),
                color=colors[shown % len(colors)], linewidth=1.7)
        shown += 1
    if not shown:
        ax.text(.5, .5, "No loss history was emitted by this backend",
                transform=ax.transAxes, ha="center", va="center")
    else:
        ax.legend(frameon=False)
    ax.set(xlabel="Training step / epoch", ylabel="Loss", title="Training history")
    ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(destination)
    plt.close(fig)


def _predict_mask(raw: np.ndarray, backend: str, model_name: str,
                  preprocess: str, *, tile_shape: tuple[int, int],
                  halo: tuple[int, int]) -> np.ndarray:
    """Run the same backend preprocessing and tiled predictor as segmentation."""
    from . import segmentation as seg
    import torch

    device = ("cuda" if torch.cuda.is_available() else
              "mps" if hasattr(torch.backends, "mps") and
              torch.backends.mps.is_available() else "cpu")
    model_name = model_name or _DEFAULT_MODELS.get(backend, "")
    predictor = segmenter = cellpose_model = stardist_model = None
    kwargs = {}
    if backend == "cellpose":
        from cellpose import models
        cellpose_model = models.CellposeModel(gpu=device != "cpu",
                                             pretrained_model=model_name)
    elif backend == "stardist":
        from stardist.models import StarDist2D
        location = Path(model_name) if model_name else None
        stardist_model = (StarDist2D(None, name=location.name,
                                    basedir=str(location.parent))
                          if location is not None and location.is_dir() else
                          StarDist2D.from_pretrained(model_name))
    elif backend == "microsam":
        from micro_sam.automatic_segmentation import get_predictor_and_segmenter
        from .retraining import microsam_architecture
        location = Path(model_name)
        custom = location.is_file()
        predictor, segmenter = get_predictor_and_segmenter(
            model_type=microsam_architecture(model_name) if custom else model_name,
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
    previous = {key: getattr(seg, key) for key in override}
    try:
        for key, value in override.items():
            setattr(seg, key, value)
        return seg.segment_by_tiling(
            predictor, segmenter, raw,
            tile_shape, halo, 2, cellpose_model=cellpose_model,
            stardist_model=stardist_model, **kwargs)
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
    return _scores(tp, fp, fn, summed_iou, threshold)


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


def _write_comparison_csv(path: Path, report: dict) -> None:
    """Mirror the comparison table in a spreadsheet, followed by each field."""
    with path.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.writer(out)
        writer.writerow(["Scope", "Project", "Sample", "Channel", "Validation mode",
                         "Starting model", "Retrained model", "Reference type", "ROI applied",
                         "Reference cells", "Metric", "Before", "After", "Change",
                         "Change unit", "Validated cells", "Artifacts"])

        def write_rows(scope, entry, comparison):
            for key, label, _, _, percent in METRICS:
                values = [comparison[stage][key] for stage in ("before", "after", "change")]
                if percent:
                    label += " (%)"
                    values = [round(v * 100, 6) if v is not None else "" for v in values]
                writer.writerow([scope, entry.get("project"), entry.get("sample"),
                                 entry.get("channel"), report["validation_plan"]["mode"],
                                 report["starting_model"], report["model"],
                                 entry.get("review_level"), entry.get("roi_applied"),
                                 comparison["before"]["reference_count"], label, *values,
                                 "percentage points" if percent else "objects",
                                 comparison.get("validated_cell_count"), comparison.get("artifact_count")])

        write_rows("Overall", {}, report["comparison"])
        for entry in report["validation"]:
            write_rows("Image", entry, compare_scores([entry]))


def validation_overlay(raw: np.ndarray, mask: np.ndarray,
                       destination: Path) -> None:
    from PIL import Image
    from scipy.ndimage import binary_erosion

    stride = max(1, int(np.ceil(max(raw.shape) / 1100)))
    image = np.asarray(raw[::stride, ::stride], dtype=np.float32)
    lo, hi = np.percentile(image, (1, 99.7))
    gray = np.uint8(np.clip((image - lo) / max(hi - lo, 1), 0, 1) * 255)
    rgb = np.repeat(gray[..., None], 3, axis=-1)
    labels = mask[::stride, ::stride]
    edges = (labels > 0) & ~binary_erosion(labels > 0)
    rgb[edges] = (255, 222, 68)
    Image.fromarray(rgb).save(destination)


def build_report(project: Path, output: Path, result: dict,
                 validation_examples: list[dict], base_model: str,
                 preprocess: str) -> Path:
    """Write a project-local report and return its JSON path."""
    from .retraining import training_roi_mask

    folder = project / "Training_Reports" / output.name
    folder.mkdir(parents=True, exist_ok=False)
    history = read_history(output, result["backend"])
    learning_curve(history, folder / "learning_curve.png")
    tiling = result.get("training_tiling")
    if tiling:
        tile_shape, halo = tuple(tiling["tile_shape"]), tuple(tiling["halo"])
    else:
        tile_shape, halo = project_tile_geometry(load_project_config(str(project)) or {})
    records = []
    for index, example in enumerate(validation_examples):
        raw = read_tiff(example["raw"])
        labels = read_tiff(example["mask"])
        roi, _ = training_roi_mask(example.get("training_roi_path"), labels.shape)
        if example.get("crop"):
            y0, y1, x0, x1 = example["crop"]
            raw, labels = raw[y0:y1, x0:x1], labels[y0:y1, x0:x1]
            if roi is not None:
                roi = roi[y0:y1, x0:x1]
        counts = _review_counts(example, labels, roi)
        truth = np.where(np.isin(labels, example["accepted_ids"]), labels, 0)
        original = _predict_mask(raw, result["backend"], base_model, preprocess,
                                 tile_shape=tile_shape, halo=halo)
        trained = _predict_mask(raw, result["backend"], result["model_path"], preprocess,
                                tile_shape=tile_shape, halo=halo)
        if roi is not None:
            raw, truth, original, trained = (np.where(roi, image, 0)
                                             for image in (raw, truth, original, trained))
        before = object_scores(original, truth)
        after = object_scores(trained, truth)
        validation_overlay(raw, truth, folder / f"image_{index+1}_reviewed.png")
        validation_overlay(raw, original, folder / f"image_{index+1}_before.png")
        validation_overlay(raw, trained, folder / f"image_{index+1}_after.png")
        records.append({"project": example["project"], "sample": example["sample"],
                        "channel": example.get("channel", result.get("channel")),
                        **counts,
                        "roi_applied": roi is not None,
                        "review_level": example.get("review_level", "cell_labels"),
                        "crop": example.get("crop"), "before": before, "after": after,
                        "training_roi_alignment": example.get("training_roi_alignment", "")})
    report = {"model": result["name"], "backend": result["backend"],
              "starting_model": (result.get("starting_model_name") or base_model or
                                 _DEFAULT_MODELS.get(result["backend"], "")),
              "comparison": compare_scores(records),
              "model_path": result["model_path"], "validation_plan":
              result["validation_plan"], "history": history,
              "validation": records, "training_sources": result["training_sources"],
              "training_samples": result["training_samples"],
              "training_images": result.get("training_images", []),
              "training_tiling": tiling,
              "limit_training_to_roi": result.get("limit_training_to_roi"),
              "training_roi_warnings": result.get("training_roi_warnings", []),
              "selected_cell_labels": result.get("selected_cell_labels", []),
              "excluded_keys": result["excluded_keys"], "epochs": result["epochs"],
              "unfinished_review": result.get("unfinished_review", []),
              "allow_completed_only": result.get("allow_completed_only", False),
              "skipped": result.get("skipped", []),
              "advanced": result["advanced"], "preprocess": preprocess}
    path = folder / "report.json"
    try:
        _write_comparison_csv(folder / "validation_metrics.csv", report)
    except OSError as exc:
        # Keep the scores and previews usable even if the extra export fails.
        report["csv_error"] = str(exc)
    path.write_text(json.dumps(report, indent=2) + "\n")
    return path
