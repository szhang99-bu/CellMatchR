"""Write a portable comparison of retraining runs from their recorded scores."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from urllib.parse import quote

from .config import PREPROCESS_LABELS
from .training_report import METRICS, epoch_settings
from .training_summary import _CSS, _EPOCH_NOTE, _change, _pairs, _table, _text, _value


_REGIONS = {"roi": "Drawn ROI", "whole": "Whole field", "mixed": "Mixed review regions"}


def _epoch_comparison(ordered):
    """Compare requested limits only within runs with the same effective recipe."""
    groups = {}
    for row in ordered:
        if row.get("rank") is None:
            continue
        key = (row["backend"], row.get("base_model", row["base"]), row["preprocess"],
               json.dumps(row.get("advanced") or {}, sort_keys=True))
        groups.setdefault(key, []).append(row)
    results = []
    for group in groups.values():
        if len({r["epochs"] for r in group}) < 2:
            continue
        best = group[0]
        peak = best["comparison"]["after"]["f1"]
        near = min((r for r in group if peak - r["comparison"]["after"]["f1"] <= .005 + 1e-12),
                   key=lambda r: r["epochs"])
        results.append((", ".join(str(r["number"]) for r in sorted(group, key=lambda r: r["epochs"])),
                        best["number"], best["epochs"], _value(peak, True),
                        near["epochs"], _value(near["comparison"]["after"]["f1"], True)))
    if not results:
        return ""
    return ("<h2>Comparing epoch limits</h2><p>Each row holds the starting weights, input and "
            "other training settings fixed. The shortest qualifying limit is the smallest tested "
            "limit within 0.5 percentage points of the best retrained F1. This practical tolerance "
            "does not establish statistical significance. Early stopping can select an earlier epoch.</p>" +
            _table(("Run numbers by limit", "Best run", "Best limit", "Best F1",
                    "Shortest qualifying limit", "F1 at that limit"), results))


def _report_link(folder, path):
    """Only link to local HTML reports within the same Training_Reports tree."""
    if not path:
        return ""
    try:
        source = Path(path)
        if source.name != "report.json" or not source.is_absolute():
            return ""
        folder = folder.resolve()
        report = source.with_suffix(".html").resolve()
        if not report.is_relative_to(folder.parent) or not report.is_file():
            return ""
        return quote(Path(os.path.relpath(report, folder)).as_posix(), safe="/")
    except (OSError, RuntimeError, ValueError):
        return ""


def _csv_cell(value):
    # A model name or an error message must never become a spreadsheet formula.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _csv_row(row, mode, link):
    epochs = epoch_settings(row)
    result = {"Rank": row.get("rank"), "Run": row["number"], "Model": row["name"],
              "Status": row["status"], "Family": row["backend"], "Starting model": row["base"],
              "Preset": row["preset"], "Preprocessing": row["preprocess"],
              "Epochs": epochs.pop("Epochs requested"),
              "Advanced settings": json.dumps(row.get("advanced") or {}, ensure_ascii=False),
              "Validation mode": mode}
    comparison = row.get("comparison") or {}
    before = comparison.get("before", {})
    result["Reference cells"] = before.get("reference_count")
    result["IoU threshold"] = before.get("iou_threshold")
    for key, label, *_ in METRICS:
        for stage in ("before", "after", "change"):
            result[f"{label} {stage}"] = comparison.get(stage, {}).get(key)
    result["Report"] = link
    result["Error"] = row.get("error")
    result.update(epochs)
    result["Primary scoring region"] = row.get("score_scope")
    for key, label in (("roi_comparison", "ROI"), ("whole_comparison", "Whole field")):
        for stage in ("before", "after"):
            result[f"{label} F1 {stage}"] = (row.get(key) or {}).get(stage, {}).get("f1")
    result["Scoring warnings"] = " | ".join(row.get("scoring_warnings") or [])
    result["Training tiles"] = row.get("training_tiles")
    result["Repeated training tiles"] = row.get("repeated_training_tiles")
    return result


def _run_details(row, link):
    family = {"microsam": "Micro-SAM", "cellpose": "Cellpose", "stardist": "StarDist"}
    settings = {
        "Model family": family.get(row["backend"], row["backend"]),
        "Starting model": row["base"],
        "Preset": row["preset"],
        "Preprocessing": PREPROCESS_LABELS.get(row["preprocess"], row["preprocess"]),
        **epoch_settings(row),
    }
    for key, value in (row.get("advanced") or {}).items():
        label = key.replace("_", " ").capitalize()
        settings[label] = ("Yes" if value else "No") if isinstance(value, bool) else value
    title = f'Run {row["number"]} · {row["name"]} · {row["status"]}'
    parts = [f"<h3>{_text(title)}</h3>"]
    if link:
        parts.append(f'<a href="{_text(link)}">Open individual report</a>')
    if row.get("error"):
        parts.append(f'<p class="notice">{_text(row["error"])}</p>')
    for warning in row.get("scoring_warnings") or []:
        parts.append(f'<p class="notice">{_text(warning)}</p>')
    if row.get("training_tiles") is not None:
        settings["Training tiles"] = row["training_tiles"]
        settings["Repeated training tiles"] = row.get("repeated_training_tiles")
    parts.append(_pairs(settings))
    return "".join(parts)


def write_ranking(folder: Path, rows: list[dict], *, keep_all: bool, validation_mode: str) -> None:
    """Keep the scheduler's ranking, including failed and unscored runs in queue order."""
    folder.mkdir(parents=True, exist_ok=True)
    ordered = sorted(rows, key=lambda r: (r.get("rank") is None, r.get("rank")))
    scores, details, records, regions = [], [], [], []
    for row in ordered:
        comparison = row.get("comparison") or {}
        before, after = comparison.get("before", {}), comparison.get("after", {})
        scores.append((
            row["name"], row.get("rank"), row["status"], _value(before.get("f1"), True),
            _value(after.get("f1"), True), _change(comparison.get("change", {}).get("f1"), True),
            _value(after.get("precision"), True), _value(after.get("recall"), True),
            _value(after.get("missed_cell")), _value(after.get("false_positive")),
        ))
        link = _report_link(folder, row.get("report_path"))
        details.append(_run_details(row, link))
        records.append(_csv_row(row, validation_mode, link))
        if row.get("score_scope"):
            regions.append((row["name"], _REGIONS.get(row["score_scope"]),
                            *(_value((row.get(key) or {}).get(stage, {}).get("f1"), True)
                              for key in ("roi_comparison", "whole_comparison")
                              for stage in ("before", "after"))))

    retention = ("You chose to keep all trained models." if keep_all else
                 "You chose to keep only the highest-ranked model.")
    scope = {
        "automatic": "CellMatchR reserved the same image fields for all runs.",
        "whole_image": "All runs used the same reserved image for scoring.",
        "patch": "All runs used the same reserved patch. Training used other parts of that image.",
        "training_image": "Training and scoring used the same image. Scores only describe the fit to that image.",
    }.get(validation_mode, "All runs used the same validation data.")
    columns = ("Model", "Rank", "Status", "F1 before", "F1 after", "Change", "Precision",
               "Recall", "Missed", "False positives")
    parts = [f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CellMatchR · Retraining comparison</title><style>{_CSS}
.ranking td{{white-space:nowrap;text-align:right}}.ranking td:nth-child(3){{text-align:left}}
.ranking td:nth-child(5){{font-weight:700;color:#006656}}.ranking thead th:nth-child(n+4){{text-align:right}}
</style></head><body><main><header><strong>CellMatchR · Retraining</strong>
<nav><a href="#details">Run settings and reports</a></nav></header>
<section><h1>Retraining comparison</h1>"""]
    ranked = [r for r in ordered if r.get("rank") is not None]
    if ranked:
        region = _REGIONS.get(ranked[0].get("score_scope"), "Validation")
        parts.append(f"<p><strong>{region}</strong> · Runs are ranked by F1 after training. "
                     "Compare each run with its own starting model to see whether retraining helped.</p>")
        base = max(ranked, key=lambda r: r["comparison"]["before"]["f1"])
        baseline = base["comparison"]["before"]["f1"]
        if baseline >= ranked[0]["comparison"]["after"]["f1"]:
            parts.append(f'<p class="notice">No retrained model beat the best starting F1 '
                         f'of {baseline:.2%} (run {base["number"]}, {_text(base["base"])}). '
                         'Consider using those starting weights.</p>')
    else:
        parts.append('<p class="notice">No runs could be ranked. Check the run details below.</p>')
    if scores:
        parts.append(_table(columns, scores, "ranking"))
    if regions and any(r.get("roi_comparison") and r.get("whole_comparison") for r in ordered):
        parts.append("<h2>F1 by region</h2>" + _table(
            ("Model", "Ranked on", "ROI before", "ROI after", "Whole field before", "Whole field after"), regions))
    parts.append(_epoch_comparison(ordered))
    parts.append(f"""<p class="caption">F1 change is in percentage points (pp). The remaining metrics show
results after training. A dash means a value is unavailable or undefined.</p>
<p>{retention} <strong>Saved</strong> identifies weights retained in the model library.
<strong>Report only</strong> means the report remains available without the trained weights.</p>
</section><section><h2>How to read the scores</h2>
<p>F1 balances precision and recall. Precision is the share of detections that match a reference cell.
Recall is the share of reference cells found. A missed cell has no matching detection.
A false positive has no matching reference cell.</p>
<p>{scope} CellMatchR matched cells one to one within each image and pooled the counts before
calculating scores. Step 3 size, shape and intensity filters were off for every run.</p>
<p class="notice">Choosing a model on these images can make its score look optimistic.
Check the selected model on previously unseen, fully reviewed images, ideally from different subjects.
Incomplete annotations can make real cells appear to be false positives.</p>
</section><section id="details"><h2>Run settings and reports</h2>
<p>{_EPOCH_NOTE}</p>
<p class="caption">The comparison.csv file in this folder includes before and after scores
and their changes. It stores rates as fractions from 0 to 1. Its Epochs column gives the requested count.</p>""")
    parts.extend(details)
    parts.append("</section></main></body></html>")
    (folder / "comparison.html").write_text("\n".join(parts), encoding="utf-8")
    with (folder / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        if records:
            writer.writerow(records[0])
            writer.writerows(map(_csv_cell, record.values()) for record in records)
