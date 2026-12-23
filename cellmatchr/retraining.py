"""Prepare reviewed CellMatchR masks and fine-tune a selected model.

Training writes a new model folder. Source masks and project validation files
are read only. Heavy training libraries are imported only for their backend.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import re
import secrets
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import tifffile

from .analysis_inputs import DRAWN_MASK_MISSING, DRAWN_MASK_NAME
from .config import PROJECT_CONFIG_FILE, load_project_config, project_tile_geometry
from .file_paths import filesystem_path, read_tiff, write_json_atomically
from .roi_editor import _find_mask, _find_raw, _prediction_baseline_path
from .roi_review import roi_review_complete
from .slide_roi_preview import is_drawn_slide_crop, slide_crop_mask, slide_roi_for_sample
from .training_history import epoch_counts
from .validation_state import get_change_state, get_validation_tsv_path, repair_id_history

BACKENDS = ("microsam", "cellpose", "stardist", "microsam2")
ENCODER_FREEZE_DEFAULTS = {"microsam": True, "microsam2": False}
DEFAULT_PATCH_TARGET_INCORRECT = 8
PREPROCESS_MODES = ("local_bg_subtract", "local_bg_subtract_mild",
                    "raw_percentile", "tile_clahe_mild", "tile_clahe",
                    "brightfield_invert", "native")
# Use the same limits for brightfield and fluorescence. Input preparation
# follows the project's channel independently of the training schedule.
TRAINING_PRESETS = {
    "High recall": {
        "description": "Repeat tiles with manually added cells. Check for extra false positives.",
        "epochs": {"microsam": 16, "cellpose": 50, "stardist": 1, "microsam2": 2},
        "learning_rate": 1e-5, "sampling_focus": "missed_cells",
    },
    "Default training": {
        "description": "Give training tiles equal weight. Compare held-out F1 with the starting model.",
        "epochs": {"microsam": 20, "cellpose": 40, "stardist": 2, "microsam2": 2},
        "learning_rate": 1e-5, "sampling_focus": "none",
    },
    "High precision": {
        "description": "Repeat tiles with artifacts or located erasures. Check for missed cells.",
        "epochs": {"microsam": 3, "cellpose": 15, "stardist": 5, "microsam2": 2},
        "learning_rate": 1e-5, "sampling_focus": "rejected_cells",
    },
    "Gentle follow-up": {
        "description": "Select saved weights above to continue at a lower learning rate.",
        "epochs": {"microsam": 8, "cellpose": 11, "stardist": 1, "microsam2": 1},
        "learning_rate": 3e-6, "sampling_focus": "none",
    },
    "Recall follow-up": {
        "description": "Select saved weights above. Use a lower rate and repeat tiles with manually added cells.",
        "epochs": {"microsam": 8, "cellpose": 11, "stardist": 1, "microsam2": 1},
        "learning_rate": 3e-6, "sampling_focus": "missed_cells",
    },
    "Precision follow-up": {
        "description": "Select saved weights above. Use a lower rate and repeat tiles with rejected objects.",
        "epochs": {"microsam": 8, "cellpose": 11, "stardist": 1, "microsam2": 1},
        "learning_rate": 3e-6, "sampling_focus": "rejected_cells",
    },
    "Short trial": {
        "description": "Check that training runs and inspect the predicted masks.",
        "epochs": {"microsam": 5, "cellpose": 11, "stardist": 1, "microsam2": 1},
        "learning_rate": 1e-5, "sampling_focus": "none",
    },
}


def training_recipe(backend: str, preset: str) -> dict:
    """Resolve family-specific settings for both single and comparison runs."""
    if backend not in BACKENDS or preset not in TRAINING_PRESETS:
        raise ValueError("Choose a supported training family and preset")
    recipe = TRAINING_PRESETS[preset].copy()
    recipe["epochs"] = recipe["epochs"][backend]
    if backend == "cellpose" and preset in ("High recall", "High precision"):
        # These limits came from equal-weight checkpoint comparisons.
        recipe["sampling_focus"] = "none"
        recipe["description"] = (
            "Give tiles equal weight. Check for fewer missed cells and more false positives."
            if preset == "High recall" else
            "Give tiles equal weight. Check for fewer false positives and more missed cells.")
    if backend == "stardist" and preset == "High precision":
        recipe["description"] = "Repeat tiles with rejected objects. Recall fell sharply in the pilot. Check missed cells."
    return recipe


def preset_label(backend: str, preset: str, epochs: int, advanced: dict) -> str:
    """Identify manual training overrides without mislabelling a run as a stock preset."""
    recipe = training_recipe(backend, preset)
    defaults = {"batch_size": 1, "learning_rate": recipe["learning_rate"],
                "sampling_focus": recipe["sampling_focus"], "loss": None}
    if backend in ENCODER_FREEZE_DEFAULTS:
        defaults["freeze_encoder"] = ENCODER_FREEZE_DEFAULTS[backend]
    if epochs != recipe["epochs"] or any(advanced.get(k, v) != v for k, v in defaults.items()):
        return f"Custom · {preset}"
    return preset


def model_library_root() -> Path:
    """Shared, visible model folder; environment override supports isolated tests."""
    override = os.environ.get("CELLMATCHR_MODEL_LIBRARY")
    return Path(override).expanduser() if override else Path.home() / "CellMatchR" / "Models"


def available_channels(seg_folder: str) -> list[int]:
    """Return channel IDs present in a segmentation run's prediction masks."""
    root = Path(seg_folder)
    found = set()
    for mask in root.glob("*/*_predict_original_ch*.tif"):
        match = re.search(r"_predict_original_ch(\d+)(?:_|\.)", mask.name)
        if match:
            found.add(int(match.group(1)))
    return sorted(found)


def list_trained_models(project: str, backend: str | None = None,
                        include_missing: bool = False) -> list[dict]:
    """Read shared models and older project-local records without modifying either."""
    roots = [(model_library_root(), "Shared library")]
    if project:
        legacy = Path(project) / "Trained_Models"
        if legacy != roots[0][0]:
            roots.append((legacy, "This project"))
    found = []
    for root, location in roots:
        if not root.is_dir():
            continue
        for record in sorted(root.glob("*/model.json"), reverse=True):
            try:
                data = json.loads(record.read_text())
                kind = data["backend"]
                model_path = Path(data["model_path"])
                if data.get("model_relative_path"):
                    local_path = record.parent / data["model_relative_path"]
                    if local_path.exists() or not model_path.is_absolute():
                        model_path = local_path
                if not model_path.exists() and record.parent.name in model_path.parts:
                    parts = model_path.parts
                    index = len(parts) - 1 - parts[::-1].index(record.parent.name)
                    model_path = record.parent.joinpath(*parts[index + 1:])
                available = model_path.exists()
                if kind not in BACKENDS or (backend and kind != backend) or (not available and not include_missing):
                    continue
                data["name"] = str(data.get("name") or record.parent.name)
                data["model_path"] = str(model_path)
                data["record_folder"] = record.parent.name
                data["record_dir"] = str(record.parent)
                data["location"] = location
                data["available"] = available
                found.append(data)
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return found


def export_trained_model(record: dict, destination: str) -> Path:
    """Copy the trained checkpoint and portable inference metadata."""
    source = Path(record["model_path"])
    if not source.is_file() and not source.is_dir():
        raise FileNotFoundError("The selected checkpoint is missing.")
    parent = Path(destination).resolve(strict=True)
    if not parent.is_dir() or (source.is_dir() and parent.is_relative_to(source.resolve())):
        raise ValueError("Choose an existing export folder outside the checkpoint.")
    target = parent / Path(record["record_dir"]).name
    target.mkdir()
    # Reserve the folder before copying. Publish model.json last so the
    # library never lists a checkpoint that is still being copied.
    try:
        checkpoint = target / ("trained_model" if source.is_dir() else f"trained_model{source.suffix}")
        if source.is_dir():
            shutil.copytree(source, checkpoint)
        else:
            shutil.copy2(source, checkpoint)
        portable_fields = ("name", "backend", "channel", "preprocess", "microsam_architecture",
                           "suggested_inference", "completed_at", "epochs", "requested_epochs",
                           "completed_epochs", "selected_epoch", "training_rounds",
                           "recorded_epochs", "history_complete", "selected_cell_labels",
                           "training_tiling", "preset", "advanced")
        manifest = {key: record[key] for key in portable_fields if key in record}
        if manifest["backend"] == "microsam" and not manifest.get("microsam_architecture"):
            manifest["microsam_architecture"] = microsam_architecture(str(source))
        manifest.update(model_path=checkpoint.name, model_relative_path=checkpoint.name)
        write_json_atomically(target / "model.json", manifest)
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return target


def registered_microsam_foreground_threshold(model_path: str,
                                              project: str = "") -> float | None:
    """Return a tested proposal setting only for its registered Micro-SAM model."""
    if not model_path:
        return None
    selected = os.path.normcase(os.path.realpath(model_path))
    for record in list_trained_models(project, "microsam"):
        if os.path.normcase(os.path.realpath(record["model_path"])) != selected:
            continue
        suggestion = record.get("suggested_inference")
        if not isinstance(suggestion, dict):
            return None
        try:
            threshold = float(suggestion["foreground_threshold"])
        except (KeyError, TypeError, ValueError):
            return None
        return threshold if 0.0 <= threshold <= 1.0 else None
    return None


def delete_managed_model(record_dir: str, project: str) -> None:
    """Remove one registered model folder after the UI's two confirmations."""
    folder = Path(record_dir)
    roots = [model_library_root()]
    if project:
        roots.append(Path(project) / "Trained_Models")
    if (folder.is_symlink() or not (folder / "model.json").is_file() or
            not any(folder.resolve().parent == root.resolve() for root in roots)):
        raise ValueError("Choose a model folder managed by CellMatchR")
    shutil.rmtree(folder)


def validate_advanced(backend: str, advanced: dict | None) -> dict:
    """Validate optional overrides before creating a model output folder."""
    settings = dict(advanced or {})
    allowed = {"learning_rate", "batch_size", "validation_percent",
               "loss", "freeze_encoder", "sampling_focus"}
    unknown = settings.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown advanced training setting: {', '.join(sorted(unknown))}")
    if "learning_rate" in settings:
        value = float(settings["learning_rate"])
        if not 0 < value <= 1:
            raise ValueError("Learning rate must be greater than 0 and at most 1")
        settings["learning_rate"] = value
    if "batch_size" in settings:
        value = int(settings["batch_size"])
        if not 1 <= value <= 64:
            raise ValueError("Batch size must be 1–64")
        settings["batch_size"] = value
    if "validation_percent" in settings:
        value = int(settings["validation_percent"])
        if not 5 <= value <= 50:
            raise ValueError("Validation percent must be 5–50")
        settings["validation_percent"] = value
    if "loss" in settings:
        if backend != "stardist" or settings["loss"] not in ("mae", "mse"):
            raise ValueError("Only StarDist supports choosing MAE or MSE distance loss")
    if backend in ENCODER_FREEZE_DEFAULTS:
        settings.setdefault("freeze_encoder", ENCODER_FREEZE_DEFAULTS[backend])
    if "freeze_encoder" in settings:
        if backend not in ENCODER_FREEZE_DEFAULTS or not isinstance(settings["freeze_encoder"], bool):
            raise ValueError("Freeze image encoder requires a yes or no choice for Micro-SAM or Micro-SAM2")
    if "sampling_focus" in settings and settings["sampling_focus"] not in (
            "none", "missed_cells", "rejected_cells"):
        raise ValueError("Sampling focus must be none, missed cells, or rejected cells")
    return settings


def _review_complete(sample: Path, channel: int) -> bool:
    validation = sample / "ROI Validation Results"
    if (validation / f"_validation_complete_ch{channel}").exists():
        return True
    if not (validation / "_validation_complete").exists():
        return False
    # A channel-neutral old marker cannot identify which of several masks it
    # reviewed. Use it only for a genuinely single-channel sample.
    return len(list(sample.glob("*_predict_original_ch*.tif"))) == 1


def _decisions(path: str) -> dict[int, str]:
    with open(path, newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, delimiter="\t")
        fields = {name.strip().lower(): name for name in (reader.fieldnames or [])}
        if not {"roi_id", "decision"}.issubset(fields):
            raise ValueError(f"Validation file lacks ROI_ID or Decision: {path}")
        result = {}
        for row in reader:
            try:
                number = float(row[fields["roi_id"]])
                if not number.is_integer() or number <= 0:
                    raise ValueError("ROI_ID must be a positive whole number")
                label_id = int(number)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid ROI_ID in {path}") from exc
            decision = str(row[fields["decision"]] or "").strip().upper()
            if label_id in result:
                raise ValueError(f"Duplicate ROI_ID {label_id} in {path}")
            result[label_id] = decision
    return result


def _logged_ids(path: Path, field: str) -> set[int]:
    """Read optional editor provenance without rejecting older projects."""
    if not path.is_file():
        return set()
    try:
        with path.open(newline="", encoding="utf-8") as source:
            return {int(row[field]) for row in csv.DictReader(source, delimiter="\t")}
    except (OSError, ValueError, KeyError, TypeError):
        return set()


def example_id(project: str, seg_run: str, channel: int, sample: str) -> str:
    """Stable identifier for a reviewed image across projects and platforms."""
    identity = json.dumps([os.path.normcase(os.path.realpath(project)),
                           seg_run, int(channel), sample], ensure_ascii=False)
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()[:20]


def microsam_architecture(model_name: str) -> str:
    """Recover the SAM backbone for a built-in or previously saved model."""
    match = re.match(r"^(vit_[blh])(?:_|$)", str(model_name))
    if match:
        return match.group(1)
    model_file = Path(model_name).expanduser()
    if model_file.is_file():
        record_file = model_file.parent / "model.json"
        try:
            with record_file.open(encoding="utf-8") as source:
                record = json.load(source)
            if record.get("backend") == "microsam":
                value = (record.get("microsam_architecture") or
                         record.get("base_model") or
                         record.get("starting_model_name", ""))
                match = re.match(r"^(vit_[blh])(?:_|$)", str(value))
                if match:
                    return match.group(1)
        except (OSError, ValueError, TypeError):
            pass
    return "vit_b"  # Older custom checkpoints were always loaded as vit_b.


def project_runs(project_file: str) -> list[dict]:
    """List valid segmentation runs in a project file's actual folder."""
    path = Path(project_file).expanduser().resolve()
    if path.name != "cellmatchr_project.json" or not path.is_file():
        raise ValueError("Choose a project's cellmatchr_project.json file")
    with path.open(encoding="utf-8") as source:
        settings = json.load(source)
    if not isinstance(settings, dict):
        raise ValueError(f"Project settings are invalid: {path}")
    runs = []
    for folder in path.parent.iterdir():
        if folder.is_dir() and not folder.is_symlink() and folder.name.startswith("Segmentation"):
            channels = available_channels(str(folder))
            if channels:
                runs.append({"name": folder.name, "channels": channels})
    return sorted(runs, key=lambda item: item["name"])


def collect_source_examples(sources: list[dict], *, with_review_status: bool = False,
                            limit_training_to_roi: bool = True):
    """Read corrected or verified images from projects without altering sources."""
    examples, skipped, unfinished, seen = [], [], [], set()
    for source in sources:
        project = Path(source["project"]).expanduser().resolve()
        run = str(source["seg_run"])
        channel = int(source["channel"])
        if (not project.is_dir() or os.path.basename(run) != run or
                not run.startswith("Segmentation") or channel < 0):
            raise ValueError(f"Invalid training source: {project} / {run} / channel {channel}")
        folder = project / run
        if not folder.is_dir() or folder.is_symlink():
            raise FileNotFoundError(f"Segmentation run not found: {folder}")
        found, omitted, pending = collect_examples(
            str(folder), channel, with_review_status=True,
            limit_training_to_roi=limit_training_to_roi)
        title = str(source.get("name") or project.name)
        skipped.extend(f"{title} / {run} / ch{channel}: {reason}" for reason in omitted)
        unfinished.extend(f"{title} / {run} / ch{channel}: {reason}" for reason in pending)
        for item in found:
            key = example_id(str(project), run, channel, item["sample"])
            if key in seen:
                continue
            seen.add(key)
            item.update({"key": key, "project": str(project),
                         "project_name": title, "seg_run": run, "channel": channel})
            examples.append(item)
    return (examples, skipped, unfinished) if with_review_status else (examples, skipped)


MISSING_TRAINING_ROI = "drawn slide ROI missing or ambiguous"


def _training_roi_path(sample: Path, run: Path, limit_to_roi: bool):
    """Report a missing boundary without ever applying it to a whole crop."""
    imported = sample / DRAWN_MASK_NAME
    if imported.is_file():
        return (str(imported) if limit_to_roi else None), ""
    expected = is_drawn_slide_crop(sample.name) or (sample / DRAWN_MASK_MISSING).is_file()
    if not limit_to_roi and not expected:
        return None, ""
    try:
        path = slide_roi_for_sample(sample.name, run=run)
    except OSError as exc:
        if limit_to_roi:
            raise
        return None, f"Could not check the drawn ROI ({exc}). Using the whole crop."
    if not path and expected:
        if limit_to_roi:
            raise ValueError(f"{MISSING_TRAINING_ROI}. Restore the matching mask or turn off "
                             "‘Limit training to the drawn slide ROI’ to use the whole crop.")
        return None, f"{MISSING_TRAINING_ROI}. Using the whole crop, including pixels outside the ROI."
    return (path if limit_to_roi else None), ""


def training_roi_mask(path, shape):
    """Load the saved slide region in the original training image coordinates."""
    if not path:
        return None, ""
    if Path(path).name == DRAWN_MASK_NAME:
        mask, alignment = read_tiff(path) > 0, "imported drawn ROI"
    else:
        mask, alignment = slide_crop_mask(path, shape)
    if mask.shape != shape or not mask.any():
        raise ValueError("the drawn slide ROI is empty or does not match this image")
    return mask, alignment


def _attach_scoring_roi(example):
    """Use a held-out slide boundary for scoring without clipping the training tiles."""
    if example.get("training_roi_warning"):
        example.update(scoring_roi_path=None, scoring_roi_warning=example["training_roi_warning"])
        return
    run = Path(example["project"]) / example["seg_run"]
    try:
        path, warning = _training_roi_path(run / example["sample"], run, True)
    except (OSError, ValueError) as exc:
        path, warning = None, f"Cannot score the drawn ROI. {exc}"
    example.update(scoring_roi_path=path, scoring_roi_warning=warning)


def collect_examples(seg_folder: str, channel: int, *, with_review_status: bool = False,
                     limit_training_to_roi: bool = True):
    """Find verified masks or masks saved after correction in the editor."""
    from .channel_checks import blocked_samples

    root = Path(seg_folder)
    if not root.is_dir():
        raise FileNotFoundError(f"Segmentation run not found: {root}")
    examples, skipped, unfinished = [], [], []
    blocked = blocked_samples(root)
    for sample in sorted(root.iterdir()):
        if sample.name in blocked or not sample.is_dir() or sample.name.startswith((".", "DEBUG")):
            continue
        raw, mask = _find_raw(str(sample), channel), _find_mask(str(sample), channel)
        if not raw or not mask:
            skipped.append(f"{sample.name}: raw image or channel mask missing")
            continue
        # Neither training route is possible without a saved correction baseline
        # or a completed review. Avoid reading a large TIFF and rasterizing its
        # slide polygon just to reject an untouched image.
        baseline_path = _prediction_baseline_path(mask, channel)
        baseline_exists = os.path.isfile(baseline_path)
        complete = _review_complete(sample, channel)
        roi_complete = not complete and roi_review_complete(sample, channel, mask)
        if roi_complete and not limit_training_to_roi:
            # A corrected-mask baseline must not promote an ROI-only review
            # to whole-image training with unverified outside predictions.
            reason = f"{sample.name}: only the drawn ROI is reviewed. Finish whole-image review in Step 4."
            skipped.append(reason)
            unfinished.append(reason)
            continue
        if not complete and not roi_complete and not baseline_exists:
            reason = f"{sample.name}: correct the mask or finish channel {channel} validation"
            skipped.append(reason)
            unfinished.append(reason)
            continue
        state = get_change_state(str(sample), channel, mask)
        if state["status"] == "unknown":
            reason = f"{sample.name}: mask changes need review in the editor"
            skipped.append(reason)
            unfinished.append(reason)
            continue
        labels = read_tiff(mask)
        try:
            roi_path, roi_warning = _training_roi_path(sample, root, limit_training_to_roi)
            roi, roi_alignment = training_roi_mask(roi_path, labels.shape)
        except (OSError, ValueError) as exc:
            reason = f"{sample.name}: {exc}"
            skipped.append(reason)
            unfinished.append(reason)
            continue
        reviewed_labels = labels[roi] if roi is not None else labels
        present = {int(v) for v in np.unique(reviewed_labels) if v > 0}
        baseline_ids = set()
        corrected = False
        if baseline_exists:
            baseline = read_tiff(baseline_path)
            if baseline.shape != labels.shape:
                raise ValueError(f"{sample.name}: prediction baseline shape differs from edited mask")
            reviewed_baseline = baseline[roi] if roi is not None else baseline
            baseline_ids = {int(value) for value in np.unique(reviewed_baseline) if value > 0}
            corrected = not np.array_equal(reviewed_baseline, reviewed_labels)
        verified = (state["status"] != "pending" and complete) or (roi_complete and roi is not None)
        if not verified and not corrected:
            reason = f"{sample.name}: correct the mask or finish channel {channel} validation"
            skipped.append(reason)
            unfinished.append(reason)
            continue
        review = get_validation_tsv_path(str(sample), channel)
        if verified and not review:
            reason = f"{sample.name}: validation decisions missing"
            skipped.append(reason)
            unfinished.append(reason)
            continue
        decisions = _decisions(review) if review else {}
        if verified and (present - decisions.keys() or
                         any(not decisions[v] for v in present)):
            reason = f"{sample.name}: some current cells have no saved label"
            skipped.append(reason)
            unfinished.append(reason)
            continue
        accepted = {v for v in present if decisions.get(v) != "ARTIFACT"}
        artifacts = present - accepted
        if not accepted:
            skipped.append(f"{sample.name}: no cells to train on")
            continue
        additions = _logged_ids(sample / f"_manual_additions_ch{channel}.tsv", "label_id")
        repaired, retired = repair_id_history(sample, channel)
        additions |= repaired | retired
        deletions = _logged_ids(sample / f"_manual_deletions_ch{channel}.tsv", "label_id")
        if baseline_exists:
            erased_ids = baseline_ids - present - additions
            original_count = len(baseline_ids - retired)
            additions |= present - baseline_ids
        else:
            # Older edited projects may have no pre-edit mask to consult.
            # A deletion ID without its original pixels cannot be placed inside a drawn ROI.
            erased_ids = deletions - present if roi is None else set()
            original_count = len(present - additions) + len(erased_ids)
        accepted_additions = additions & accepted
        label_ids = ({word: sorted(v for v in accepted if decisions[v] == word)
                      for word in sorted({decisions[v] for v in accepted})}
                     if verified else {})
        # A label filter can narrow accepted_ids later. Keep the original review
        # membership for the report, excluding unlabeled bulk corrections.
        accepted_ids = sorted(accepted)
        validated_ids = accepted_ids if verified else [v for v in accepted_ids if decisions.get(v)]
        examples.append({"sample": sample.name, "raw": raw, "mask": mask,
                         "roi_only": roi_complete,
                         "review_level": "cell_labels" if verified else "mask_correction",
                         "accepted_ids": accepted_ids,
                         "validated_ids": validated_ids,
                         "label_ids": label_ids,
                         "manual_added_ids": sorted(accepted_additions),
                         "erased_prediction_ids": sorted(erased_ids),
                         "rejected_ids": sorted(artifacts),
                         "rejected_count": len(artifacts),
                         "manual_added_count": len(accepted_additions),
                         "original_count": original_count,
                         "incorrect_count": len(artifacts) + len(erased_ids),
                         "final_count": len(accepted),
                         "deletion_count": len(erased_ids),
                         "training_roi_path": roi_path,
                         "training_roi_warning": roi_warning,
                         "training_roi_alignment": roi_alignment,
                         "prediction_baseline": baseline_path if baseline_exists else ""})
    return (examples, skipped, unfinished) if with_review_status else (examples, skipped)


def select_training_labels(examples: list[dict], labels: list[str] | None
                           ) -> tuple[list[dict], list[str]]:
    """Choose cell targets without changing source masks or artifact decisions."""
    chosen = {str(word).strip().upper() for word in (labels or [])}
    if "" in chosen or "ARTIFACT" in chosen:
        raise ValueError("Choose non-empty cell labels other than ARTIFACT")
    if not chosen:
        return examples, []
    filtered, skipped = [], []
    for example in examples:
        targets = sorted({int(value) for word, ids in example["label_ids"].items()
                          if word in chosen for value in ids})
        if not targets:
            skipped.append(f"{example['sample']}: no cells with selected labels")
            continue
        selected_additions = sorted(set(example.get("manual_added_ids", [])) &
                                    set(targets))
        item = dict(example, accepted_ids=targets, final_count=len(targets),
                    manual_added_ids=selected_additions,
                    manual_added_count=len(selected_additions))
        filtered.append(item)
    return filtered, skipped


def _accepted_manual_additions(sample: Path, channel: int,
                               accepted: set[int]) -> int:
    """Count target cells that the editor recorded as manual additions."""
    path = sample / f"_manual_additions_ch{channel}.tsv"
    if not path.is_file():
        return 0
    try:
        with path.open(newline="", encoding="utf-8") as source:
            return len({int(row["label_id"]) for row in csv.DictReader(
                source, delimiter="\t") if int(row["label_id"]) in accepted})
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def _patch_validation_split(example: dict, target_incorrect: int,
                            rng: np.random.Generator
                            ) -> tuple[list[dict], dict, dict]:
    """Reserve a spatial patch; training strips never contain its pixels."""
    labels = read_tiff(example["mask"])
    if labels.ndim != 2:
        raise ValueError(f"{example['sample']}: patch validation needs a 2D mask")
    baseline_path = example.get("prediction_baseline")
    baseline = read_tiff(baseline_path) if baseline_path else None
    if baseline is not None and baseline.shape != labels.shape:
        raise ValueError(f"{example['sample']}: prediction baseline shape differs from edited mask")
    roi, _ = training_roi_mask(example.get("training_roi_path"), labels.shape)
    if roi is not None:
        labels = np.where(roi, labels, 0)
        if baseline is not None:
            baseline = np.where(roi, baseline, 0)
    centers = {}
    for value in example.get("rejected_ids", []):
        y, x = np.where(labels == value)
        if y.size:
            centers[int(value)] = (float(y.mean()), float(x.mean()))
    if baseline is not None:
        for value in example.get("erased_prediction_ids", []):
            y, x = np.where(baseline == value)
            if y.size:
                centers[int(value)] = (float(y.mean()), float(x.mean()))
    if not centers:
        raise ValueError("Patch validation needs a reviewed ARTIFACT or erased "
                         "prediction with a preserved original mask")
    incorrect = sorted(centers)
    anchor = incorrect[int(rng.integers(len(incorrect)))]
    ay, ax = centers[anchor]
    chosen = sorted(incorrect, key=lambda value:
                    (centers[value][0] - ay) ** 2 + (centers[value][1] - ax) ** 2
                    )[:max(1, target_incorrect)]
    accepted_centers = {}
    for value in example["accepted_ids"]:
        y, x = np.where(labels == value)
        if y.size:
            accepted_centers[int(value)] = (float(y.mean()), float(x.mean()))
    if not accepted_centers:
        raise ValueError("The patch candidate has no accepted cells")
    closest_yes = min(accepted_centers, key=lambda value:
                      (accepted_centers[value][0] - ay) ** 2 +
                      (accepted_centers[value][1] - ax) ** 2)
    selected = labels == closest_yes
    for value in chosen:
        selected |= ((baseline if baseline is not None and
                      value in example.get("erased_prediction_ids", []) else labels) == value)
    ys, xs = np.where(selected)
    height, width = labels.shape
    patch_h = min(height, max(256, int(ys.max() - ys.min() + 65)))
    patch_w = min(width, max(256, int(xs.max() - xs.min() + 65)))
    y0 = max(0, min(height - patch_h, int((ys.min() + ys.max()) / 2 - patch_h / 2)))
    x0 = max(0, min(width - patch_w, int((xs.min() + xs.max()) / 2 - patch_w / 2)))
    y1, x1 = y0 + patch_h, x0 + patch_w
    heldout = dict(example, crop=(y0, y1, x0, x1))
    heldout_ids = set(np.unique(labels[y0:y1, x0:x1]).tolist()) - {0}
    strips = ((0, y0, 0, width), (y1, height, 0, width),
              (y0, y1, 0, x0), (y0, y1, x1, width))
    training = []
    for box in strips:
        top, bottom, left, right = box
        if bottom - top < 64 or right - left < 64:
            continue
        cropped = labels[top:bottom, left:right]
        trainable_ids = [value for value in example["accepted_ids"]
                         if value not in heldout_ids and np.any(cropped == value)]
        if not trainable_ids:
            continue
        training.append(dict(example, crop=box, accepted_ids=trainable_ids,
                             sample=f"{example['sample']} [outside holdout {len(training)+1}]"))
    contained = {value for value, (y, x) in centers.items()
                 if y0 <= y < y1 and x0 <= x < x1}
    return training, heldout, {"crop": [y0, y1, x0, x1],
                               "incorrect_objects_in_patch": len(contained)}


def _raw_fingerprint(path):
    """Identify identical pixels even when TIFF tags or compression differ."""
    image = _training_image(path)
    image = np.ascontiguousarray(image, dtype=image.dtype.newbyteorder("<"))
    digest = hashlib.sha256(repr((image.shape, image.dtype.str)).encode("ascii"))
    digest.update(memoryview(image).cast("B"))
    return digest.hexdigest()


def _training_image_groups(examples):
    """Keep duplicate images and channels from a known shared field together."""
    parents = list(range(len(examples)))
    known = {}
    fingerprints = {}
    run_sources = {}

    def representative(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, item in enumerate(examples):
        raw_path = os.path.normcase(os.path.realpath(item["raw"]))
        if raw_path not in fingerprints:
            fingerprints[raw_path] = _raw_fingerprint(raw_path)
        keys = [("pixels", fingerprints[raw_path]),
                ("sample folder", os.path.dirname(raw_path))]
        project, run = item.get("project"), item.get("seg_run")
        if project and run:
            run_key = (project, run)
            if run_key not in run_sources:
                records = {}
                progress = Path(filesystem_path(Path(project) / run / "_run_progress.json"))
                try:
                    inputs = json.loads(progress.read_text(encoding="utf-8"))["input_sources"]
                    if inputs.get("converter_run"):
                        records = {
                            row["sample_name"]: (project, inputs["converter_run"], row["path"],
                                                 row.get("scene_index"))
                            for row in inputs["samples"]
                        }
                except (OSError, ValueError, TypeError, KeyError, AttributeError):
                    pass  # Older projects may have no usable source record.
                run_sources[run_key] = records
            identity = run_sources[run_key].get(item["sample"])
            if identity:
                keys.append(("converter source", identity))
        for key in keys:
            first = known.setdefault(key, index)
            a, b = representative(first), representative(index)
            if a != b:
                parents[max(a, b)] = min(a, b)

    groups = {}
    for index, item in enumerate(examples):
        groups.setdefault(representative(index), []).append(item)
    return list(groups.values())


def plan_examples(examples: list[dict], validation_mode: str,
                  validation_key: str = "",
                  patch_target_incorrect: int = DEFAULT_PATCH_TARGET_INCORRECT,
                  validation_percent: int = 20, *, patch_seed: int | None = None
                  ) -> tuple[list[dict], list[dict], dict]:
    """Create an explicit split, including the disclosed in-sample option."""
    if not examples:
        raise ValueError("No corrected or verified images are selected for training")
    if validation_mode == "automatic":
        groups = _training_image_groups(examples)
        if len(groups) < 2:
            raise ValueError("Automatic validation needs at least two distinct image fields")
        count = min(len(groups) - 1, max(1, round(len(groups) * validation_percent / 100)))
        return ([item for group in groups[:-count] for item in group],
                [item for group in groups[-count:] for item in group], {"mode": "automatic"})
    if validation_mode == "whole_image":
        matches = [item for item in examples if item["key"] == validation_key]
        if len(matches) != 1:
            raise ValueError("Click one image in the library to reserve it for validation")
        groups = _training_image_groups(examples)
        if len(groups) < 2:
            raise ValueError("Whole-image holdout needs at least two distinct image fields")
        training = [item for group in groups if matches[0] not in group for item in group]
        return training, matches, {"mode": "whole_image", "heldout_key": validation_key}
    if validation_mode == "training_image":
        # Deliberately reuse a training image. This is not independent validation.
        choice = next((item for item in examples if item["key"] == validation_key), examples[0])
        return examples, [choice], {"mode": "training_image", "heldout_key": choice["key"],
                                     "independent": False}
    if validation_mode == "patch":
        if not 1 <= patch_target_incorrect <= 50:
            raise ValueError("Incorrect predictions per patch must be 1–50")
        candidates = ([item for item in examples if item["key"] == validation_key]
                      if validation_key else examples)
        candidates = [item for item in candidates if
                      item.get("rejected_ids") or
                      (item.get("erased_prediction_ids") and
                       item.get("prediction_baseline"))]
        if not candidates:
            raise ValueError("Patch validation needs an image with ARTIFACT or "
                             "erased predictions whose original mask is preserved")
        random_seed = secrets.randbits(64) if patch_seed is None else patch_seed
        rng = np.random.default_rng(random_seed)
        choice = candidates[int(rng.integers(len(candidates)))]
        strips, heldout, details = _patch_validation_split(
            choice, patch_target_incorrect, rng)
        groups = _training_image_groups(examples)
        training = [item for group in groups if choice not in group for item in group] + strips
        if not training:
            raise ValueError("The validation patch leaves no trainable cells outside it; "
                             "choose another image or use the all-data option")
        return training, [heldout], {"mode": "patch", "heldout_key": choice["key"],
                                      "independent": True, "random_seed": random_seed,
                                      **details}
    raise ValueError("Choose a validation approach before starting training")


def _training_image(path):
    """Read just the accessed pixels of an uncompressed exported TIFF."""
    try:
        return tifffile.memmap(filesystem_path(path), mode="r")
    except ValueError:
        return read_tiff(path)


def _record_native_sources(examples):
    """Resolve the original brightfield export per segmentation run, including imported projects."""
    from .slide_signal import brightfield_source, is_brightfield, preview_is_brightfield, read_run_progress

    runs = {}
    for example in examples:
        run = Path(example["project"]) / example["seg_run"]
        if run not in runs:
            record = read_run_progress(run)
            settings = load_project_config(str(run.parent)) or {}
            identity = record.get("run_identity")
            identity = identity if isinstance(identity, dict) else {}
            sources = record.get("input_sources") or {}
            brightfield = preview_is_brightfield(record, settings)
            if identity.get("slide_signal_type") is None:
                brightfield |= (identity.get("preprocess") == "native_rgb" or
                                (is_brightfield(settings) and isinstance(sources, dict)
                                 and sources.get("converter_run") != ""))
            runs[run] = brightfield, settings.get("input_root_folder"), sources
        brightfield, inputs, sources = runs[run]
        if brightfield:
            source = (brightfield_source(example["sample"], run.parent, inputs, sources)
                      if isinstance(sources, dict) else None)
            # A missing key means fluorescence. A missing export must never fall back to gray.
            example["native_brightfield_path"] = str(source) if source else None


def _native_brightfield(example, gray):
    """Match Step 3's original RGB or grayscale input to its measurement plane."""
    if "native_brightfield_path" not in example:
        return None
    from .segmentation import _brightfield_gray, _brightfield_pixels

    source = example["native_brightfield_path"]
    if not source:
        raise ValueError(f"{example['sample']}: the matching brightfield TIFF is required for "
                         "original values. Restore the converter export or choose another preprocessing method.")
    with tifffile.TiffFile(filesystem_path(source)) as tif:
        axes = tif.series[0].axes
    pixels = _brightfield_pixels(_training_image(source), axes)
    # A copied export can have the right name and dimensions but different tissue.
    # Verify in bands so a large slide needs no second full-size grayscale array.
    if pixels.shape[:2] != gray.shape or any(
        not np.array_equal(_brightfield_gray(pixels[y:y + 512], "YXS"), gray[y:y + 512],
                           equal_nan=True)
        for y in range(0, gray.shape[0], 512)
    ):
        raise ValueError(f"{example['sample']}: original brightfield TIFF does not match "
                         "the saved measurement image. Restore the original converter export.")
    return pixels


def _prepare_tiles(example: dict, destination: Path, index: int,
                   preprocess_mode: str, tile_shape: tuple[int, int],
                   halo: tuple[int, int], backend: str, *,
                   focus: str = "none", focused: list | None = None) -> list[tuple[str, str]]:
    from .segmentation import make_tile_coordinates, preprocess_tile_for_sam

    raw = _training_image(example["raw"])
    mask = _training_image(example["mask"])
    if raw.ndim != 2 or mask.ndim != 2 or raw.shape != mask.shape:
        raise ValueError(f"{example['sample']}: raw image and mask must be matching 2D arrays")
    native = preprocess_mode == "native"
    if native:
        pixels = _native_brightfield(example, raw)
        if pixels is not None:
            raw = pixels
    roi, _ = training_roi_mask(example.get("training_roi_path"), mask.shape)
    baseline = None
    if (focus == "rejected_cells" and example.get("erased_prediction_ids")
            and example.get("prediction_baseline")):
        baseline = _training_image(example["prediction_baseline"])
        if baseline.shape != mask.shape:
            raise ValueError(f"{example['sample']}: original and corrected masks differ in size")
    if example.get("crop"):
        y0, y1, x0, x1 = example["crop"]
        raw, mask = raw[y0:y1, x0:x1], mask[y0:y1, x0:x1]
        if baseline is not None:
            baseline = baseline[y0:y1, x0:x1]
        if roi is not None:
            roi = roi[y0:y1, x0:x1]
        if not raw.size:
            raise ValueError(f"{example['sample']}: empty training crop")
    coords = make_tile_coordinates(mask.shape, tile_shape, halo, verbose=False)
    pairs = []
    for tile_index, (y, x) in enumerate(coords):
        box = (slice(y, y + tile_shape[0]), slice(x, x + tile_shape[1]))
        labels = mask[box]
        curated = np.where(np.isin(labels, example["accepted_ids"]), labels, 0)
        if roi is not None:
            tile_roi = roi[box]
            if not tile_roi.any():
                continue
            curated = np.where(tile_roi, curated, 0)
        if backend in ("microsam", "microsam2"):
            # Skip empty or tiny fragments that cannot supply a training target.
            ids, counts = np.unique(curated, return_counts=True)
            if not np.any((ids > 0) & (counts >= 5)):
                continue
        if native:
            processed = raw[box]
        else:
            processed, _rgb = preprocess_tile_for_sam(raw[box], mode=preprocess_mode)
        if roi is not None:
            processed = np.where(tile_roi[..., None] if processed.ndim == 3 else tile_roi, processed, 0)
        stem = f"{index:04d}_{tile_index:04d}"
        image_path = destination / f"image_{stem}.tif"
        label_path = destination / f"labels_{stem}.tif"
        tifffile.imwrite(filesystem_path(image_path), processed,
                         photometric="rgb" if processed.ndim == 3 else "minisblack")
        tifffile.imwrite(filesystem_path(label_path), curated.astype(np.uint32))
        pairs.append((str(image_path), str(label_path)))
        if focus != "none" and focused is not None:
            if focus == "missed_cells":
                matches = np.isin(curated, example.get("manual_added_ids", []))
            else:
                matches = np.isin(labels, example.get("rejected_ids", []))
                if baseline is not None:
                    matches |= np.isin(baseline[box], example["erased_prediction_ids"])
                if roi is not None:
                    matches &= tile_roi
            if matches.any():
                focused.append(pairs[-1])
    if len(pairs) != len(coords):
        print(f"[TRAINING TILES] {example['sample']}: kept {len(pairs)}/{len(coords)} "
              "eligible training tiles", flush=True)
    return pairs


def _remove_staging_data(stage: Path) -> None:
    """Release dataset readers before deleting training TIFFs on Windows."""
    for attempt in range(8):
        gc.collect()
        try:
            shutil.rmtree(stage)
            return
        except FileNotFoundError:
            return
        except OSError as exc:
            if attempt == 7:
                print(f"[WARNING] Could not remove temporary training data {stage}: {exc}",
                      flush=True)
            else:
                time.sleep(0.25)


def _train_cellpose(train_pairs, val_pairs, output: Path, epochs: int,
                    base_model: str, advanced: dict | None = None) -> str:
    if epochs < 2:
        raise ValueError("Cellpose starts at a zero learning rate. Use at least 2 epochs, preferably 11 or more.")
    from cellpose import models, train
    import torch

    def arrays(pairs):
        return ([read_tiff(p[0]) for p in pairs], [read_tiff(p[1]) for p in pairs])

    x_train, y_train = arrays(train_pairs)
    x_val, y_val = arrays(val_pairs)
    use_gpu = (torch.cuda.is_available() or
               (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()))
    model = models.CellposeModel(gpu=use_gpu,
                                pretrained_model=base_model or "cpsam")
    settings = advanced or {}
    model_path, loss, val_loss = train.train_seg(
        model.net, train_data=x_train, train_labels=y_train,
        test_data=x_val, test_labels=y_val, n_epochs=epochs,
        learning_rate=settings.get("learning_rate", 1e-5),
        batch_size=settings.get("batch_size", 1),
        weight_decay=0.1, bsize=256, min_train_masks=1, channel_axis=-1,
        save_path=str(output), model_name="cellmatchr_cellpose",
    )
    from .training_report import save_history
    save_history(output, {"train_loss": loss, "val_loss": val_loss}, backend="cellpose")
    return str(model_path)


def _identity_pair(raw, labels):
    """Disable torch-em's default random flips for held-out data."""
    return raw, labels


def _train_microsam(train_pairs, val_pairs, output: Path, epochs: int,
                    base_model: str, advanced: dict | None = None) -> str:
    from torch.nn.functional import pad
    from torch.utils.data import default_collate
    from micro_sam.training import default_sam_loader, train_sam
    from micro_sam.util import export_custom_sam_model
    from torch_em.data.sampler import MinInstanceSampler

    settings = advanced or {}

    def collate_tiles(samples):
        # Keep small fields at their true size unless a batch must share a shape.
        height = max(raw.shape[-2] for raw, _ in samples)
        width = max(raw.shape[-1] for raw, _ in samples)
        padded = []
        for raw, labels in samples:
            padding = (0, width - raw.shape[-1], 0, height - raw.shape[-2])
            padded.append((pad(raw, padding), pad(labels, padding)) if any(padding)
                          else (raw, labels))
        return default_collate(padded)

    def loader(pairs, is_train):
        data = default_sam_loader(
            raw_paths=[p[0] for p in pairs], raw_key=None,
            label_paths=[p[1] for p in pairs], label_key=None,
            patch_shape=settings["tile_shape"], with_padding=False,
            with_segmentation_decoder=True,
            batch_size=settings.get("batch_size", 1), num_workers=0,
            n_samples=len(pairs), collate_fn=collate_tiles,
            shuffle=is_train, transform=None if is_train else _identity_pair,
            is_train=is_train, min_size=5,
            sampler=MinInstanceSampler(1, min_size=5, exclude_ids=[0]),
        )
        # ImageCollectionDataset otherwise samples with replacement whenever
        # n_samples is set. Present each staged entry once, including repeats.
        if hasattr(data.dataset, "sample_random_index"):
            data.dataset.sample_random_index = False
        return data

    checkpoint = base_model if base_model and os.path.isfile(base_model) else None
    model_type = (microsam_architecture(base_model) if checkpoint else
                  (base_model or "vit_b_lm"))
    if not checkpoint:
        # Reuse the installer's verified registry and replacement URLs.
        from .model_download import download
        download("microsam", model_type)
    train_sam(
        name="cellmatchr_microsam", model_type=model_type,
        train_loader=loader(train_pairs, True),
        val_loader=loader(val_pairs, False),
        n_epochs=epochs, early_stopping=10, n_sub_iteration=2, n_objects_per_batch=4,
        checkpoint_path=checkpoint, with_segmentation_decoder=True,
        freeze=["image_encoder"] if settings.get("freeze_encoder", ENCODER_FREEZE_DEFAULTS["microsam"]) else [],
        lr=settings.get("learning_rate", 1e-5), save_root=str(output),
        verify_n_labels_in_loader=4,
    )
    best = output / "checkpoints" / "cellmatchr_microsam" / "best.pt"
    if not best.is_file():
        raise RuntimeError("Micro-SAM training finished without a best checkpoint")
    exported = output / "cellmatchr_microsam.pth"
    export_custom_sam_model(best, model_type=microsam_architecture(model_type),
                            save_path=exported,
                            with_segmentation_decoder=True)
    return str(exported)


def _train_microsam2(train_pairs, val_pairs, output: Path, epochs: int,
                     base_model: str, advanced: dict | None = None) -> str:
    from .microsam2_training import train_microsam2
    return train_microsam2(train_pairs, val_pairs, output, epochs, base_model, advanced or {})


def _train_stardist(train_pairs, val_pairs, output: Path, epochs: int,
                    base_model: str, advanced: dict | None = None) -> str:
    from .stardist_training import train_stardist

    if base_model and Path(base_model).is_dir():
        from .training_models import model_status
        if model_status("stardist", base_model) != "Local folder":
            raise ValueError("Choose a complete single-channel StarDist model with config.json and weights.")
    return train_stardist(train_pairs, val_pairs, output, epochs, base_model, advanced)


TRAINERS = {"microsam": _train_microsam, "cellpose": _train_cellpose,
            "stardist": _train_stardist, "microsam2": _train_microsam2}


def train_model(project: str, seg_run: str, channel: int, backend: str,
                epochs: int, base_model: str = "", preprocess_mode: str = "local_bg_subtract",
                model_name: str = "", advanced: dict | None = None,
                sources: list[dict] | None = None,
                excluded_keys: set[str] | None = None,
                validation_mode: str = "automatic", validation_key: str = "",
                patch_target_incorrect: int = DEFAULT_PATCH_TARGET_INCORRECT,
                generate_report: bool = False,
                allow_completed_only: bool = False,
                selected_labels: list[str] | None = None,
                limit_training_to_roi: bool = True, *,
                output_root: Path | None = None, patch_seed: int | None = None,
                check_split=None, preset: str = "") -> dict:
    if backend not in BACKENDS:
        raise ValueError(f"Choose one of: {', '.join(BACKENDS)}")
    if epochs < 1 or epochs > 500:
        raise ValueError("Epochs must be between 1 and 500")
    if channel < 0:
        raise ValueError("Channel must be 0 or higher")
    if preprocess_mode not in PREPROCESS_MODES:
        raise ValueError(f"Choose a preprocessing mode: {', '.join(PREPROCESS_MODES)}")
    if backend == "microsam2":
        from .microsam2 import DEFAULT_MODEL, TRAINABLE_MODELS, validated_model_name
        base_model = validated_model_name(base_model or DEFAULT_MODEL)
        if base_model not in TRAINABLE_MODELS and not Path(base_model).is_absolute():
            raise ValueError("Choose a Micro-SAM2 cell model or a trained .pt checkpoint.")
    elif preprocess_mode == "native" and (backend != "cellpose" or
            (base_model and base_model != "cpsam" and not Path(base_model).expanduser().is_file())):
        raise ValueError("Only Cellpose-SAM and Micro-SAM2 support training on original values.")
    model_name = model_name.strip()
    if len(model_name) > 60 or any(ch in model_name for ch in "/\\\n\r\t"):
        raise ValueError("Model name must be at most 60 characters with no slashes or line breaks")
    advanced = dict(advanced or {})
    if advanced.pop("patch_size", None) is not None:
        print("[TRAINING TILES] The project tile size in Step 3 replaces the former "
              "training patch-size override.", flush=True)
    advanced = validate_advanced(backend, advanced)
    if base_model and (os.path.sep in base_model or base_model.endswith((".pt", ".pth"))):
        model = Path(base_model).expanduser()
        if backend == "stardist" and not model.is_dir():
            raise FileNotFoundError(f"Starting StarDist model folder not found: {model}")
        if backend != "stardist" and not model.is_file():
            raise FileNotFoundError(f"Starting model file not found: {model}")
        base_model = str(model.resolve())
    if os.path.basename(seg_run) != seg_run or not seg_run.startswith("Segmentation"):
        raise ValueError("Choose a segmentation run inside the project")
    project_path = Path(project).resolve()
    project_config = load_project_config(str(project_path))
    if project_config is None and (project_path / PROJECT_CONFIG_FILE).exists():
        raise ValueError("Could not read the saved project settings. Reopen the project in Step 1.")
    tile_shape, halo = project_tile_geometry(project_config or {})
    seg_folder = project_path / seg_run
    if sources is None:
        examples, skipped, unfinished = collect_examples(
            str(seg_folder), channel, with_review_status=True,
            limit_training_to_roi=limit_training_to_roi)
        for item in examples:
            item.update({"key": example_id(str(project_path), seg_run, channel,
                                            item["sample"]),
                         "project": str(project_path),
                         "project_name": project_path.name,
                         "seg_run": seg_run, "channel": channel})
    else:
        examples, skipped, unfinished = collect_source_examples(
            sources, with_review_status=True, limit_training_to_roi=limit_training_to_roi)
    if selected_labels:
        unfinished.extend(
            f"{item['project_name']} / {item['seg_run']} / ch{item['channel']} / "
            f"{item['sample']}: individual cell labels not verified"
            for item in examples if item["review_level"] != "cell_labels")
    if unfinished and not allow_completed_only:
        raise ValueError(f"{len(unfinished)} image(s) are not ready for this "
                         "training choice. Confirm training on ready images only.")
    for reason in skipped:
        print(f"[SKIP] {reason}", flush=True)
    excluded = set(excluded_keys or ())
    examples = [item for item in examples if item["key"] not in excluded]
    examples, label_skips = select_training_labels(examples, selected_labels)
    skipped.extend(label_skips)
    for reason in label_skips:
        print(f"[SKIP] {reason}", flush=True)
    if not examples:
        raise ValueError("No corrected or verified images contain training targets "
                         "for the chosen labels")
    roi_warnings = [
        f"{item['project_name']} / {item['seg_run']} / ch{item['channel']} / "
        f"{item['sample']}: {item['training_roi_warning']}"
        for item in examples if item.get("training_roi_warning")
    ]
    for warning in roi_warnings:
        print(f"[WARNING] {warning}", flush=True)
    if preprocess_mode == "native" or check_split is not None:
        _record_native_sources(examples)
    train_examples, val_examples, split = plan_examples(
        examples, validation_mode, validation_key, patch_target_incorrect,
        advanced.get("validation_percent", 20), patch_seed=patch_seed)
    if generate_report and not limit_training_to_roi:
        for example in val_examples:
            _attach_scoring_roi(example)
    if check_split is not None:
        check_split(examples, train_examples, val_examples, tile_shape, halo)
    print(f"Training targets: {sum(len(e['accepted_ids']) for e in examples)} cells; "
          f"{sum(e['incorrect_count'] for e in examples)} incorrect predictions "
          "(ARTIFACT or erased) across "
          f"{len(examples)} samples", flush=True)

    parent = None
    custom_base = bool(base_model and os.path.isabs(base_model))
    if custom_base:
        starting_path = os.path.normcase(os.path.realpath(base_model))
        parent = next((model for model in list_trained_models(str(project_path), backend)
                       if os.path.normcase(os.path.realpath(model["model_path"])) == starting_path),
                      None)
    prior_rounds = int(parent.get("training_rounds") or 1) if parent else 0
    prior_epochs = 0
    history_complete = not custom_base
    # Legacy Micro-SAM entries added the requested count even after early
    # stopping. Leave those rounds unverified instead of carrying forward an
    # inflated total. An explicit null in a new record is also unknown.
    if parent and (backend != "microsam" or "completed_epochs" in parent):
        prior_epochs = int(parent.get("recorded_epochs", parent.get("epochs")) or 0)
        history_complete = prior_epochs > 0 and bool(parent.get("history_complete", True))

    output_root = output_root or model_library_root()
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name_slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")[:32]
    folder_stem = f"{backend}_ch{channel}"
    if name_slug:
        folder_stem += f"_{name_slug}"
    output = output_root / f"{folder_stem}_{timestamp}"
    suffix = 2
    while output.exists():
        output = output_root / f"{folder_stem}_{timestamp}_{suffix}"
        suffix += 1
    output.mkdir()
    stage = Path(tempfile.mkdtemp(prefix=".training_data_", dir=output))
    try:
        print(f"[TRAINING TILES] Project size {tile_shape[0]} × {tile_shape[1]} px; "
              f"halo {halo[0]} × {halo[1]} px per edge. Preparing reviewed images.",
              flush=True)
        staged = {}
        focus = advanced.get("sampling_focus", "none")
        focused = []
        training_ids = {id(example) for example in train_examples}
        for example in train_examples + val_examples:
            if id(example) not in staged:
                staged[id(example)] = _prepare_tiles(
                    example, stage, len(staged), preprocess_mode, tile_shape, halo, backend,
                    focus=focus if id(example) in training_ids else "none", focused=focused)
        train_groups = [staged[id(example)] for example in train_examples]
        val_pairs = [pair for example in val_examples for pair in staged[id(example)]]
        train_tile_count = sum(map(len, train_groups))
        if not train_tile_count or not val_pairs:
            split_name = "training" if not train_tile_count else "validation"
            hint = (" Micro-SAM and Micro-SAM2 need at least one reviewed cell of "
                    "5 pixels or more in a tile." if backend in ("microsam", "microsam2") else "")
            raise ValueError(f"No usable {split_name} tiles.{hint}")
        train_pairs = [pair for group in train_groups for pair in group]
        if focus != "none" and len(focused) in (0, train_tile_count):
            print(f"[TRAINING] {len(focused)}/{train_tile_count} tiles match {focus}. "
                  "No relative weighting is possible. Using equal weights.", flush=True)
        else:
            train_pairs.extend(focused)
        if check_split is not None:
            check_split(examples, train_examples, val_examples, tile_shape, halo)
        print(f"Training {backend}: {train_tile_count} tiles from {len(train_examples)} samples "
              f"({len(train_pairs)} presentations; focus={focus}); validation: "
              f"{len(val_pairs)} tiles ({split['mode']}); channel {channel}",
              flush=True)
        trainer_settings = dict(advanced, tile_shape=tile_shape)
        path = TRAINERS[backend](train_pairs, val_pairs, output, epochs, base_model, trainer_settings)
        counts = epoch_counts(output, backend, epochs)
        completed = counts["completed_epochs"]
        print(f"[EPOCHS] Requested {epochs}, completed {completed or 'unknown'}, "
              f"selected {counts['selected_epoch'] or 'unknown'}.", flush=True)
        result = {"backend": backend, "model_path": path, "channel": channel,
                  "model_relative_path": str(Path(path).relative_to(output)),
                  "name": model_name or f"{backend} channel {channel} {timestamp}",
                  "source_project": str(project_path),
                  "starting_model_name": parent["name"] if parent else base_model,
                  "parent_model_path": parent["model_path"] if parent else "",
                  "training_rounds": prior_rounds + 1,
                  "recorded_epochs": (prior_epochs + (completed or 0)) or None,
                  "history_complete": history_complete and completed is not None,
                  "segmentation_run": seg_run, "preprocess": preprocess_mode,
                  "epochs": epochs, **counts, "advanced": advanced, "preset": preset,
                  "repeated_training_tiles": len(train_pairs) - train_tile_count,
                  "training_tiling": {"tile_shape": list(tile_shape), "halo": list(halo),
                                      "training_tiles": train_tile_count,
                                      "validation_tiles": len(val_pairs)},
                  "training_samples": [e["sample"] for e in train_examples],
                  "validation_samples": [e["sample"] for e in val_examples],
                  "training_images": [{"project": e["project"],
                                       "seg_run": e["seg_run"],
                                       "channel": e["channel"],
                                       "sample": e["sample"],
                                       "review_level": e["review_level"],
                                       "crop": e.get("crop"),
                                       "training_roi_path": e.get("training_roi_path"),
                                       "training_roi_alignment": e.get("training_roi_alignment", ""),
                                       "prediction_baseline": e.get("prediction_baseline", ""),
                                       "original_proposals": e["original_count"],
                                       "manually_added_ids": e["manual_added_ids"],
                                       "erased_prediction_ids": e["erased_prediction_ids"],
                                       "incorrect_predictions": e["incorrect_count"]}
                                      for e in train_examples],
                  "training_sources": sources or [{"project": str(project_path),
                                                   "seg_run": seg_run, "channel": channel}],
                  "selected_cell_labels": sorted({str(word).strip().upper()
                                                  for word in (selected_labels or [])}),
                  "excluded_keys": sorted(excluded), "validation_plan": split,
                  "limit_training_to_roi": limit_training_to_roi,
                  "training_roi_warnings": roi_warnings,
                  "skipped": skipped, "unfinished_review": unfinished,
                  "allow_completed_only": allow_completed_only,
                  "base_model": base_model,
                  "microsam_architecture": (microsam_architecture(base_model)
                                            if backend == "microsam" else None),
                  "completed_at": datetime.now().isoformat(timespec="seconds")}
        if generate_report:
            if check_split is not None:
                check_split(examples, train_examples, val_examples, tile_shape, halo)
            try:
                from .training_report import build_report
                report_path = build_report(project_path, output, result,
                                           val_examples, base_model, preprocess_mode)
                result["report_path"] = str(report_path)
                print(f"[REPORT] {report_path}", flush=True)
            except Exception as exc:
                report_folder = project_path / "Training_Reports" / output.name
                report_folder.mkdir(parents=True, exist_ok=True)
                report_path = report_folder / "report.json"
                result["report_path"] = str(report_path)
                result["report_error"] = f"{type(exc).__name__}: {exc}"
                report_path.write_text(json.dumps({
                    "status": "report_error", "model_path": path,
                    "epochs": epochs, **counts, "preset": preset, "advanced": advanced,
                    "preprocess": preprocess_mode,
                    "message": result["report_error"], "validation_plan": split,
                    "training_tiling": result["training_tiling"],
                    "training_sources": result["training_sources"],
                    "selected_cell_labels": result["selected_cell_labels"],
                    "unfinished_review": unfinished,
                    "allow_completed_only": allow_completed_only}, indent=2) + "\n")
                print(f"[REPORT ERROR] {result['report_error']}; {report_path}", flush=True)
        (output / "model.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"[COMPLETE] Trained model: {path}", flush=True)
        return result
    finally:
        _remove_staging_data(stage)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a CellMatchR segmentation model")
    parser.add_argument("--project", required=True)
    parser.add_argument("--seg-run", required=True)
    parser.add_argument("--channel", type=int, required=True)
    parser.add_argument("--backend", choices=BACKENDS, required=True)
    parser.add_argument("--preset", choices=tuple(TRAINING_PRESETS), default="Default training")
    parser.add_argument("--epochs", type=int, help="Override the preset's epoch limit")
    parser.add_argument("--base-model", default="")
    parser.add_argument("--preprocess", help="Defaults to the project's compatible channel setting")
    parser.add_argument("--model-name", default="")
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--patch-size", type=int, help="Deprecated. Training uses the project's segmentation tiles.")
    parser.add_argument("--validation-percent", type=int)
    parser.add_argument("--loss", choices=("mae", "mse"))
    parser.add_argument("--freeze-encoder", choices=("yes", "no"),
                        help="Keep the image encoder fixed. Defaults to yes for Micro-SAM and no for Micro-SAM2.")
    parser.add_argument("--sampling-focus", choices=("none", "missed_cells", "rejected_cells"))
    parser.add_argument("--sources-json", help="JSON list of project/run/channel sources")
    parser.add_argument("--exclude-key", action="append", default=[])
    parser.add_argument("--limit-training-to-roi", action=argparse.BooleanOptionalAction, default=True,
                        help="Blank pixels outside saved drawn ROIs in the staged training images and labels")
    parser.add_argument("--allow-completed-only", action="store_true",
                        help="Use ready corrected or verified images when other images are unfinished")
    parser.add_argument("--cell-label", action="append", default=[],
                        help="Train selected cell labels; repeat for multiple labels")
    parser.add_argument("--validation-mode", choices=("automatic", "whole_image",
                                                       "patch", "training_image"),
                        default="automatic")
    parser.add_argument("--validation-key", default="")
    parser.add_argument("--patch-target-incorrect", type=int,
                        default=DEFAULT_PATCH_TARGET_INCORRECT)
    args = parser.parse_args()
    from .slide_signal import is_brightfield
    from .training_models import project_preprocessing, training_preprocessing
    recipe = training_recipe(args.backend, args.preset)
    if args.epochs is None:
        args.epochs = recipe["epochs"]
    if args.preprocess is None:
        config = load_project_config(args.project) or {}
        args.preprocess = training_preprocessing(
            project_preprocessing(config, args.channel), args.backend, is_brightfield(config))
    if args.learning_rate is None:
        args.learning_rate = recipe["learning_rate"]
    if args.sampling_focus is None:
        args.sampling_focus = recipe["sampling_focus"]
    advanced = {key: getattr(args, key) for key in
                ("learning_rate", "batch_size", "patch_size", "validation_percent",
                 "loss", "sampling_focus")
                if getattr(args, key) is not None}
    if args.freeze_encoder is not None:
        advanced["freeze_encoder"] = args.freeze_encoder == "yes"
    sources = json.loads(args.sources_json) if args.sources_json else None
    if sources is not None and not isinstance(sources, list):
        parser.error("--sources-json must contain a list")
    train_model(args.project, args.seg_run, args.channel, args.backend,
                args.epochs, args.base_model, args.preprocess, args.model_name, advanced,
                sources, set(args.exclude_key), args.validation_mode,
                args.validation_key, args.patch_target_incorrect,
                generate_report=True, preset=preset_label(args.backend, args.preset, args.epochs, advanced),
                allow_completed_only=args.allow_completed_only,
                selected_labels=args.cell_label,
                limit_training_to_roi=args.limit_training_to_roi)


if __name__ == "__main__":
    main()
