"""Loss histories for the retraining report.

Scalar keys contain numeric lists, with None for missing observations. The
parallel lists in _steps hold the actual coordinates in _unit (epoch or step).
_notes explains backend-specific gaps or repairs to the recorded history.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import pickletools
import zipfile

import numpy as np


def _history(values: dict, backend: str) -> dict:
    """Normalize Keras and Cellpose arrays, including older saved histories."""
    steps = {}
    notes = list(values.get("_notes", []))
    data = {}
    for key, series in values.items():
        if key.startswith("_") or isinstance(series, (str, dict)):
            continue
        try:
            numbers = [float(v) if v is not None else None for v in series]
        except (ValueError, TypeError):
            continue
        if any(v is not None and not math.isfinite(v) for v in numbers):
            notes.append(f"{key} contains non-finite values. Check the training log for instability.")
            numbers = [v if v is not None and math.isfinite(v) else None for v in numbers]
        coords = values.get("_steps", {}).get(key)
        if coords is not None and len(coords) != len(numbers):
            raise ValueError(f"Missing learning history coordinates for {key}")
        steps[key] = list(coords) if coords is not None else list(range(1, len(numbers) + 1))
        data[key] = numbers

    # Cellpose 4.1.1 allocates a zero for *every* epoch, but measures only
    # at zero-based indices 0, 5, 10, 20, ... . Keep measured zeros intact.
    if backend == "cellpose":
        for key in ("val_loss", "test_loss"):
            losses = data.get(key, [])
            gaps = [i for i, v in enumerate(losses) if i != 5 and i % 10 and v == 0]
            if gaps and len(losses) == len(data.get("train_loss", [])):
                for i in gaps:
                    losses[i] = None
                notes.append("Cellpose checks validation at epochs 1, 6, 11, 21 and every "
                             "10 epochs thereafter. Blank epochs had no measurement.")
    if data or notes:
        data.update(_steps=steps, _unit=values.get("_unit", "epoch"), _notes=notes)
    return data


def save_history(output: Path, values: dict, backend: str = "") -> None:
    """Keep numeric histories independent of backend-specific log formats."""
    clean = _history(values, backend)
    (output / "learning_history.json").write_text(
        json.dumps(clean, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _tensorboard_history(files) -> dict:
    # Preserve event order. Two different losses can share both tag and step
    # at an epoch boundary, and may even have identical values.
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

    points = {}
    corrected = False
    for file in files:
        series = [(event.step, item.tag, item.simple_value)
                  for event in LegacyEventFileLoader(str(file)).Load()
                  for item in event.summary.value if item.HasField("simple_value")]
        for index, (step, tag, value) in enumerate(series):
            # Micro-SAM 1.7 JointSamLogger mislabels this one scalar. Require
            # its exact validation context so the next batch stays in train.
            if (tag == "train/instance_loss" and 0 < index < len(series) - 1
                    and series[index - 1][:2] == (step, "validation/model_iou")
                    and series[index + 1][:2] == (step, "validation/metric")):
                tag = "validation/instance_loss"
                corrected = True
            points.setdefault(tag, {})[step] = value
    if not points:
        return {}
    steps = {key: sorted(items) for key, items in points.items()}
    values = {key: [items[i] for i in steps[key]] for key, items in points.items()}
    notes = []
    if corrected:
        notes.append("Micro-SAM logged automatic validation loss under the training tag. "
                     "The validation event sequence identifies those measurements.")
    return _history(dict(values, _steps=steps, _unit="step", _notes=notes), "microsam")


def read_history(output: Path, backend: str) -> dict:
    """Load saved epoch histories or Micro-SAM's native TensorBoard steps."""
    path = output / "learning_history.json"
    if path.is_file():
        return _history(json.loads(path.read_text(encoding="utf-8")), backend)
    files = sorted(output.glob("logs/**/events.out.tfevents.*")) if backend == "microsam" else []
    return _tensorboard_history(files) if files else {}


def _microsam_epochs(output: Path) -> tuple[int, int]:
    """Read torch-em's two zero-based counters without unpickling the dataset or tensors."""
    path = output / "checkpoints" / "cellmatchr_microsam" / "latest.pt"
    with zipfile.ZipFile(path) as checkpoint:
        entry = next(name for name in checkpoint.namelist() if name.endswith("/data.pkl"))
        with checkpoint.open(entry) as stream:
            header = stream.read(4096)
    # DefaultTrainer writes these scalars before the model state, validation
    # having finished but the epoch counter not yet incremented. Only accept
    # the known leading dictionary fields, never similarly named nested data.
    values = (value for op, value, _ in pickletools.genops(header)
              if op.name not in {"PROTO", "FRAME", "EMPTY_DICT", "MARK", "BINPUT", "MEMOIZE"})
    counters = {}
    for key in ("iteration", "epoch", "best_epoch"):
        if next(values) != key:
            raise ValueError("Unexpected Micro-SAM checkpoint layout")
        count = next(values)
        if type(count) is not int or count < 0:
            raise ValueError(f"Invalid Micro-SAM {key}")
        counters[key] = count
    return counters["epoch"] + 1, counters["best_epoch"] + 1


def epoch_counts(output: Path, backend: str, requested: int) -> dict:
    """Describe one successfully returned run. Missing evidence leaves a count unknown."""
    completed = selected = None
    try:
        if backend == "microsam":
            completed, selected = _microsam_epochs(output)
        elif backend == "microsam2":
            # Read counters from the isolated trainer without importing its
            # packages or deserializing a checkpoint in the main environment.
            counts = json.loads((output / "training_epochs.json").read_text(encoding="utf-8"))
            completed = counts.get("completed_epochs")
            selected = counts.get("selected_epoch")
        elif backend == "cellpose":
            # train_seg always finishes its fixed loop and saves the final
            # weights on success. Validation is only sampled intermittently.
            losses = read_history(output, backend).get("train_loss")
            completed = selected = len(losses) if losses is not None else requested
        elif backend == "stardist":
            history = read_history(output, backend)
            completed = len(history.get("loss", [])) or None
            validation = history.get("val_loss", [])
            # CSBDeep's standard checkpoint retains the first minimum of
            # val_loss. Custom models can disable or rename this checkpoint.
            if (completed and len(validation) == completed
                    and (output / "cellmatchr_stardist" / "weights_best.h5").is_file()):
                scores = ((loss, i) for i, loss in enumerate(validation, 1) if loss is not None)
                _, selected = min(scores, default=(None, None))
    except Exception as exc:
        # A missing or unreadable history must not prevent saving the model.
        print(f"[WARNING] Could not read {backend} epoch history ({type(exc).__name__}).", flush=True)
    if type(completed) is not int or not 1 <= completed <= requested:
        completed = selected = None
    elif type(selected) is not int or not 1 <= selected <= completed:
        selected = None
    return {"requested_epochs": requested, "completed_epochs": completed, "selected_epoch": selected}


_TITLES = {
    "instance_loss": "Automatic segmentation loss",
    "loss": "Segmentation loss",
    "mask_loss": "Interactive mask loss",
    "iou_loss": "Interactive IoU regression loss",
    "metric": "Checkpoint metric · lower is better",
    "model_iou": "Model-estimated IoU",
    "learning_rate": "Learning rate",
    "prob_loss": "Object probability loss",
    "dist_loss": "Boundary distance loss",
}


def _curves(history):
    """Group comparable losses. Keep other scales on separate axes."""
    groups = {}
    for key, values in history.items():
        if key.startswith("_") or not any(v is not None for v in values):
            continue
        name = key
        for prefix in ("train/", "validation/", "train_", "val_", "test_"):
            if key.startswith(prefix):
                name = key[len(prefix):]
                break
        if name.endswith("loss") or name in _TITLES:
            phase = "Validation" if key.startswith(("val_", "test_", "validation/")) else "Training"
            groups.setdefault(name, []).append((key, phase))
    ordered = {name: groups.pop(name) for name in _TITLES if name in groups}
    return {**ordered, **groups}


def _title(name, history):
    if name == "loss" and any(key.endswith("/instance_loss") for key in history):
        return "Interactive segmentation loss"
    return _TITLES.get(name, name.replace("_", " ").capitalize())


def series_labels(history: dict) -> dict:
    """Map plotted tags to the same labels in the HTML report."""
    return {key: f"{phase} · {_title(name, history)}"
            for name, curves in _curves(history).items() for key, phase in curves}


def _plot(ax, history, title, curves):
    from matplotlib.ticker import MaxNLocator

    ax.set_title(title, loc="left", fontsize=14, weight="bold", color="#19384a", pad=12)
    ax.set_xlabel("Training step" if history["_unit"] == "step" else "Epoch", fontsize=12)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5, min_n_ticks=1))
    ax.tick_params(axis="both", labelsize=11)
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(axis="y", color="#dbe4eb")
    for key, phase in curves:
        x = history["_steps"][key]
        y = np.asarray(history[key], dtype=float)
        valid = phase == "Validation"
        # Mark isolated measurements explicitly. Never connect across missing
        # epochs or interpolate between occasional TensorBoard validations.
        marker = "D" if valid else "o"
        ax.plot(x, y, label=phase, color="#b9490c" if valid else "#126792",
                marker=marker if valid or len(x) < 40 or np.isnan(y).any() else None,
                linestyle="none" if valid and history["_unit"] == "step" else "-",
                linewidth=1.6, markersize=5 if len(x) < 80 else 3, zorder=3 if valid else 2)
    ax.legend(framealpha=.9, edgecolor="none", ncol=2, fontsize=11)


def learning_curve(history: dict, destination: Path) -> None:
    """Export a readable thumbnail, separate component plots and exact values."""
    from matplotlib.figure import Figure

    history = _history(history, "")
    groups = _curves(history)
    primary = next((name for name in groups if name.endswith("loss")), None)
    fig = Figure(figsize=(6.6, 3.9), dpi=150, constrained_layout=True)
    ax = fig.subplots()
    if primary:
        _plot(ax, history, _title(primary, history), groups.pop(primary))
    else:
        ax.set_axis_off()
        ax.text(.5, .5, "No loss measurements available", ha="center", va="center", fontsize=14)
    fig.savefig(destination)
    if groups:
        cols = min(len(groups), 2)
        rows = math.ceil(len(groups) / cols)
        fig = Figure(figsize=(6.0 * cols, 3.5 * rows), dpi=130, constrained_layout=True)
        for i, (name, curves) in enumerate(groups.items(), 1):
            _plot(fig.add_subplot(rows, cols, i), history, _title(name, history), curves)
        fig.savefig(destination.with_name("loss_components.png"))

    # A wide table retains the native coordinates, including empty validation
    # cells between checkpoints and the final step after the last batch.
    steps = history.get("_steps", {})
    if steps:
        columns = {k: dict(zip(xs, history[k])) for k, xs in steps.items()}
        with destination.with_name("learning_history.csv").open(
                "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([history["_unit"].title(), *columns])
            for x in sorted(set().union(*columns.values())):
                writer.writerow([x, *(col.get(x) for col in columns.values())])
