"""Run independent retraining trials sequentially on one locked validation split."""

from __future__ import annotations

from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading

from .file_paths import write_json_atomically
from .retraining import (PREPROCESS_MODES, model_library_root, preset_label, train_model, training_recipe,
                         validate_advanced)
from .training_models import model_status, training_models
from .training_ranking import write_ranking


def make_trial(backend, base_model, preset, preprocess, *, epochs=None, base_label=""):
    recipe = training_recipe(backend, preset)
    epochs = recipe["epochs"] if epochs is None else epochs
    if not isinstance(epochs, int) or not 1 <= epochs <= 500 or preprocess not in PREPROCESS_MODES:
        raise ValueError("Choose a supported preprocessing method and 1–500 epochs.")
    if backend == "cellpose" and epochs < 2:
        raise ValueError("Cellpose starts at zero learning rate. Choose at least 2 epochs, preferably 11 or more.")
    if preprocess == "native" and backend not in ("cellpose", "microsam2"):
        raise ValueError("Only Cellpose-SAM and Micro-SAM2 support original values for retraining.")
    base_model = base_model or training_models(backend)[0]
    if base_model not in training_models(backend):
        status = model_status(backend, base_model)
        if status not in ("Local file", "Local folder"):
            raise ValueError(f"Check the starting model. {status} — {Path(base_model).name}")
    settings = {"sampling_focus": recipe["sampling_focus"], "batch_size": 1}
    if recipe["learning_rate"] is not None:
        settings["learning_rate"] = recipe["learning_rate"]
    if backend == "microsam":
        settings["freeze_encoder"] = True
    return dict(backend=backend, base_model=base_model, base=base_label or Path(base_model).name,
                preset=preset_label(backend, preset, epochs, settings), preprocess=preprocess, epochs=epochs,
                advanced=validate_advanced(backend, settings))


def _check_split(path, expected, examples, training, validation, tile_shape, halo):
    """Check labels, fields, crops and source file versions without rereading slides."""
    if expected is not None and sorted(e["key"] for e in examples) != sorted(expected):
        raise ValueError("The included images changed. Refresh the training library.")
    files = {}
    for item in examples:
        for key in ("raw", "mask", "training_roi_path", "prediction_baseline", "native_brightfield_path"):
            source = item.get(key)
            if source:
                stat = os.stat(source)
                files[str(source)] = (stat.st_size, stat.st_mtime_ns)
    # A validation patch may be a separate copy with its own scoring mask.
    for item in validation:
        source = item.get("scoring_roi_path")
        if source:
            try:
                stat = os.stat(source)
                files[str(source)] = (stat.st_size, stat.st_mtime_ns)
            except OSError:
                # An optional boundary may be unavailable for every trial.
                files[str(source)] = None
    split = [[(item["key"], item.get("crop"), item.get("scoring_roi_path"))
              for item in group] for group in (training, validation)]
    data = json.dumps([examples, files, split, tile_shape, halo], sort_keys=True, default=str)
    digest = hashlib.sha256(data.encode()).hexdigest()
    if not path.exists():
        path.write_text(digest, encoding="ascii")
    elif path.read_text(encoding="ascii") != digest:
        raise ValueError("The training or validation data changed. Start a new comparison.")


def _train_one(request):
    """Child process. Release the entire runtime and its GPU memory on exit."""
    import numpy as np
    from functools import partial

    seed = request["seed"]
    random.seed(seed)
    np.random.seed(seed)
    args = request["args"]
    if args["backend"] in ("stardist", "microsam2"):
        os.environ["CELLMATCHR_TRAINING_SEED"] = str(seed)
    else:
        if sys.platform == "darwin":
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        torch.manual_seed(seed)
    work = Path(request["work"])
    check = partial(_check_split, work.parent / "split", request["expected"])
    result = train_model(**args, output_root=work, patch_seed=seed, check_split=check,
                         generate_report=True)
    write_json_atomically(work / "result.json", result)
    # The exported .pth already contains the automatic decoder. Avoid holding
    # multi-GB optimizer checkpoints while the next model is training.
    if args["backend"] == "microsam":
        checkpoints = Path(result["model_path"]).parent / "checkpoints"
        if checkpoints.is_dir() and checkpoints.resolve().is_relative_to(work):
            try:
                shutil.rmtree(checkpoints)
            except OSError as exc:
                print(f"[WARNING] Could not clear temporary checkpoints yet. {exc}", flush=True)


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _score(report):
    after = report["comparison"]["after"]
    f1 = after.get("f1")
    if not after.get("reference_count") or f1 is None or not math.isfinite(f1) or not 0 <= f1 <= 1:
        raise ValueError("No usable validation score. Check the reference cells.")
    return f1


def _update_report(row, path=""):
    """A comparison never advertises the temporary training location as a model."""
    report_path = Path(row["report_path"])
    report = _read(report_path)
    report.update(model_path=path, comparison_run=row["number"], preset=row["preset"])
    write_json_atomically(report_path, report)
    if "comparison" in report:
        from .training_summary import write_summary
        try:
            write_summary(report_path.parent, report)
        except Exception as exc:
            row["error"] = f"Could not refresh the HTML report. {exc}"


def _save_model(work, row, library):
    """Publish only exported inference weights and their metadata, never optimizer copies."""
    result = _read(work / "result.json")
    src = Path(result["model_path"]).resolve()
    relative = Path(result["model_relative_path"])
    folder = work / src.relative_to(work.resolve()).parts[0]
    if not src.exists() or relative.is_absolute() or ".." in relative.parts or src != folder / relative:
        raise ValueError("Unexpected trained model location")
    target = library / folder.name
    ready = work / "publish"
    (ready / relative).parent.mkdir(parents=True, exist_ok=True)
    src.rename(ready / relative)
    result.update(model_path=str(target / relative), comparison_run=row["number"], preset=row["preset"])
    write_json_atomically(ready / "model.json", result)
    if target.exists():
        raise FileExistsError(f"Model already exists at {target}")
    ready.rename(target)
    row.update(model_path=result["model_path"], status="Saved")
    _update_report(row, result["model_path"])


class ComparisonJob:
    """Tracked like a launcher process so closing the app also cancels queued trials."""

    def __init__(self):
        self._lock = threading.Lock()
        self._cancel = threading.Event()
        self._done = threading.Event()
        self._proc = None

    def poll(self):
        return 0 if self._done.is_set() else None

    def terminate(self, *, force=False):
        self._cancel.set()
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.kill() if force else self._proc.terminate()

    def kill(self):
        self.terminate(force=True)

    def wait(self, timeout=None):
        if not self._done.wait(timeout):
            raise subprocess.TimeoutExpired("Model comparison", timeout)
        return 0

    def _launch(self, request, log):
        with self._lock:
            if self._cancel.is_set():
                return
            proc = self._proc = subprocess.Popen(
                [sys.executable, "-u", "-m", "cellmatchr.training_comparison"],
                cwd=Path(__file__).resolve().parents[1], stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                errors="replace", env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        last = ""
        with proc:
            with proc.stdin:
                proc.stdin.write(json.dumps(request))
            for line in proc.stdout:
                line = line.rstrip()
                if line and not line.startswith("[COMPLETE]"):
                    last = line
                    log(line)
        if proc.returncode:
            raise RuntimeError(last or f"Trainer exited with code {proc.returncode}")

    def run(self, common, trials, *, keep_all=False, expected=None, log=print):
        try:
            if common["validation_mode"] not in ("whole_image", "automatic", "patch"):
                raise ValueError("Reserve an image or patch before comparing models.")
            if len(trials) < 2:
                raise ValueError("Add at least two training runs.")
            library = model_library_root().resolve()
            library.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(prefix=".cmp-", dir=library) as temp:
                return self._compare(Path(temp), common, trials, keep_all, expected, log)
        finally:
            self._done.set()

    def _compare(self, root, common, trials, keep_all, expected, log):
        seed = secrets.randbits(32)
        batch = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{seed:08x}"
        folder = Path(common["project"]).resolve() / "Training_Reports" / f"Comparison_{batch}"
        folder.mkdir(parents=True)
        rows = []
        best_work = None
        scoring_region = None
        mode = common["validation_mode"]
        for number, trial in enumerate(trials, 1):
            if self._cancel.is_set():
                break
            suffix = f" {number:02d} {trial['backend']} {seed:08x}"
            name = common["model_name"][:60-len(suffix)].rstrip() + suffix
            row = dict(trial, number=number, name=name, status="Failed",
                       requested_epochs=trial["epochs"], completed_epochs=None, selected_epoch=None)
            rows.append(row)
            log(f"[{number}/{len(trials)}] {trial['base']} · {trial['preset']} · {trial['preprocess']}")
            work = root / str(number)
            work.mkdir()
            args = dict(common, model_name=name, backend=trial["backend"], base_model=trial["base_model"],
                        epochs=trial["epochs"], preprocess_mode=trial["preprocess"], advanced=trial["advanced"],
                        preset=trial["preset"])
            try:
                self._launch(dict(args=args, work=str(work), seed=seed, expected=expected), log)
                if self._cancel.is_set():
                    row["status"] = "Canceled"
                    break
                result = _read(work / "result.json")
                row.update(report_path=result["report_path"], status="Unscored",
                           completed_epochs=result.get("completed_epochs"),
                           selected_epoch=result.get("selected_epoch"))
                report = _read(row["report_path"])
                for key in ("comparison", "score_scope", "roi_comparison", "whole_comparison",
                            "scoring_warnings", "repeated_training_tiles"):
                    if key in report:
                        row[key] = report[key]
                row["training_tiles"] = (report.get("training_tiling") or {}).get("training_tiles")
                if keep_all:
                    _save_model(work, row, root.parent)
                else:
                    _update_report(row)
                if result.get("report_error"):
                    raise ValueError(result["report_error"])
                score = _score(report)
                region = (report.get("score_scope"), tuple(
                    (item.get("roi_applied"), item["before"]["reference_count"])
                    for item in report["validation"]))
                if scoring_region is not None and region != scoring_region:
                    raise ValueError("Validation boundaries or reference counts changed. Check the ROI masks.")
                scoring_region = region
                row["score"] = score
                if not keep_all:
                    row["status"] = "Report only"
                log(f"[VALIDATION] {name} · F1 {score:.4f}")
            except Exception as exc:
                if self._cancel.is_set():
                    row["status"] = "Canceled"
                    break
                row["error"] = str(exc)
                log(f"[{row['status']}] {name} · {exc}")
            ranked = sorted((item for item in rows if "score" in item), key=lambda r: -r["score"])
            for rank, item in enumerate(ranked, 1):
                item["rank"] = rank
            if not keep_all and row.get("rank") == 1:
                if best_work:
                    shutil.rmtree(best_work)
                best_work = work
            else:
                shutil.rmtree(work)
            write_json_atomically(folder / "comparison.json", dict(seed=seed, validation_mode=mode,
                                                                   keep_all=keep_all, runs=rows))
        if best_work:
            _save_model(best_work, ranked[0], root.parent)
        write_json_atomically(folder / "comparison.json", dict(seed=seed, validation_mode=mode,
                                                               keep_all=keep_all, runs=rows))
        write_ranking(folder, rows, keep_all=keep_all, validation_mode=mode)
        return folder, rows


if __name__ == "__main__":
    _train_one(json.load(sys.stdin))
