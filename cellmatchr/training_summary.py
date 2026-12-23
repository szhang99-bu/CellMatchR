"""Offline, human-readable companion to a saved CellMatchR retraining report."""

from __future__ import annotations

from html import escape
from math import isfinite
from pathlib import Path

from .config import PREPROCESS_LABELS
from .training_history import series_labels
from .training_models import TRAINING_FAMILIES
from .training_report import METRICS, compare_scores, epoch_settings


_EPOCH_NOTE = ("Epochs start at 1 for each run. CellMatchR measures F1 after training "
               "using the weights from the selected epoch. Another epoch might have scored higher.")


_CSS = """
*{box-sizing:border-box}
body{margin:0;background:#f4f7fa;color:#183348;font:16px/1.5 system-ui,sans-serif;
 font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main{max-width:1100px;margin:0 auto;padding:24px 20px}
header,nav,.counts{display:flex;align-items:center;gap:10px 22px;flex-wrap:wrap}
header{justify-content:space-between;padding:0 0 16px;font-size:.91rem}
a,summary{color:#075e78;font-weight:600;text-underline-offset:4px}
a:hover,summary:hover{color:#00705e}
section{border:1px solid #d5e0e9;background:white;border-radius:12px;margin-bottom:18px;
 padding:clamp(16px,3vw,32px)}
h1,h2,h3,p,figure{margin:0}h1,h2,h3{line-height:1.22}h1{font-size:clamp(1.6rem,4vw,2.25rem)}
h2{font-size:1.42rem}h3{margin-top:18px;font-size:1.05rem}
p,ul{margin-top:9px}ul{padding-left:20px;margin-bottom:0}
small,figcaption,.caption{display:block;color:#425c71;font-size:.91rem}
.counts{border-block:1px solid #d5e0e9;padding:14px 0;margin:18px 0;justify-content:space-between}
.counts strong{display:block;font-size:1.45rem;color:#124860}
.counts strong.score{color:#006656}
.notice{border-left:4px solid #cb851a;background:#fff6de;color:#69420e;padding:9px 13px;margin-top:12px}
.scroll{overflow:auto;margin:12px 0}
table{font-size:.92rem;border-collapse:collapse;width:100%;text-align:left}
th,td{border-bottom:1px solid #dce5ec;padding:7px 10px;vertical-align:top}
thead th{background:#edf3f7;color:#2c5068;white-space:nowrap}
tbody th{font-weight:600;min-width:9em}
.scores td:nth-child(-n+4),.scores thead th:nth-child(n+2):nth-child(-n+4){text-align:right;white-space:nowrap}
.scores td:nth-child(3){font-weight:700}.scores td:last-child:nth-child(5){min-width:13em;color:#425c71}
details{margin-top:14px;border-top:1px solid #dce5ec;padding-top:12px}
summary{cursor:pointer}summary span{display:block;margin:4px 0;color:#425c71;font-size:.89rem}
.images{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:14px 0}
figure img{width:100%;display:block;margin-top:5px}
.curve{max-width:780px;margin:14px auto}
dl{display:grid;grid-template-columns:minmax(110px,1fr) minmax(0,2fr);gap:6px 20px;margin:10px 0}
dt{color:#425c71}dd{margin:0}
@media(max-width:600px){main{padding:14px 9px}.images{grid-template-columns:1fr}
nav{column-gap:14px;font-size:.84rem}.counts{display:grid;grid-template-columns:1fr 1fr}
.counts div:first-child{grid-column:1/-1}.counts strong{font-size:1.23rem}.caption{font-size:.87rem}
.scores{font-size:.84rem}.scores th,.scores td{padding:6px}.scores tbody th{min-width:7em}}
@media print{body{background:white;font-size:11pt}nav{display:none}main,section{padding:0}section{border:0}
.scroll{overflow:visible}table{font-size:9pt}th,td{padding:4px}tr,figure,.images,.counts{break-inside:avoid}}
"""


def _text(value):
    return escape(str(value)) if value is not None else "—"


def _value(number, percent=False):
    if number is None:
        return "—"
    return f"{number:.2%}" if percent else f"{number:,}"


def _change(number, percent):
    if number is None:
        return "—"
    if percent:
        if 0 < abs(number) < .00005:
            return ("+" if number > 0 else "−") + "<0.01 pp"
        return f"{number * 100:+.2f} pp" if number else "0 pp"
    return f"{number:+,}" if number else "0"


def _table(columns, rows, style=""):
    head = "".join(f'<th scope="col">{_text(c)}</th>' for c in columns)
    body = []
    for first, *rest in rows:
        cells = "".join(f"<td>{_text(c)}</td>" for c in rest)
        body.append(f'<tr><th scope="row">{_text(first)}</th>{cells}</tr>')
    return (f'<div class="scroll"><table class="{style}"><thead><tr>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def _pairs(data):
    return "<dl>" + "".join(f"<dt>{_text(k)}</dt><dd>{_text(v)}</dd>"
                            for k, v in data.items()) + "</dl>"


def _items(values):
    return "<ul>" + "".join(f"<li>{_text(v)}</li>" for v in values) + "</ul>"


def _scores(comparison, explain=False):
    columns = ["Metric", "Before", "After", "Change"]
    if explain:
        columns.append("What it measures")
    rows = []
    for key, name, meaning, _, percent in METRICS:
        row = [name, _value(comparison["before"][key], percent),
               _value(comparison["after"][key], percent),
               _change(comparison["change"][key], percent)]
        if explain:
            row.append(meaning)
        rows.append(row)
    return _table(columns, rows, "scores")


def _scope(report):
    mode = report["validation_plan"]["mode"]
    message = {
        "whole_image": "CellMatchR reserved the selected image for validation.",
        "automatic": "CellMatchR automatically reserved image fields for validation.",
        "patch": "The reserved patch targets previous errors. Training used other parts of the same image.",
        "training_image": "The model trained on this image. These scores only describe its fit to familiar data.",
    }.get(mode, "")
    if mode in ("automatic", "whole_image"):
        message += " Images from the same subject can still appear in both groups."
    if any(e.get("review_level") == "mask_correction" for e in report["validation"]):
        message += (" Some references use bulk corrections. Unchecked detections may remain in "
                    "the masks, and a real cell missing from a mask can count as a false positive.")
    return message.strip()


def _additions(record):
    added = record.get("manual_additions")
    if not added or not added["reference_count"]:
        return ""
    return (f'<p>Matches among manually added reference cells · {_value(added["reference_count"])} total · '
            f'<strong>{_value(added["before"])}</strong> before · <strong>{_value(added["after"])}</strong> after</p>')


def _other_scores(label, comparison):
    before, after = comparison["before"], comparison["after"]
    return (f'<details><summary>{_text(label)} · F1 {_value(before["f1"], True)} → '
            f'{_value(after["f1"], True)}</summary>'
            f'<p>{_value(before["reference_count"])} reference cells</p>'
            + _additions(comparison) + _scores(comparison) + '</details>')


def _overview(report):
    entries = report["validation"]
    if not entries:
        return "<p>No validation images were scored.</p>"
    comparison = report.get("comparison") or compare_scores(entries)
    before, after = comparison["before"], comparison["after"]
    region = report.get("score_scope")
    scope_label = {"roi": " · Inside drawn ROIs", "whole": " · Whole validation fields",
                   "mixed": " · Mixed scoring regions"}.get(region, "")
    counts = [
        (f"F1 before → after{scope_label}", f'{_value(before["f1"], True)} → {_value(after["f1"], True)}'),
        ("Reference cells", _value(before["reference_count"])),
        ("Validated cells", _value(comparison.get("validated_cell_count"))),
        ("Artifacts", _value(comparison.get("artifact_count"))),
    ]
    parts = ['<div class="counts">']
    for i, (label, value) in enumerate(counts):
        tone = "score" if i == 0 else ""
        parts.append(f'<div><small>{label}</small><strong class="{tone}">{value}</strong></div>')
    parts.append("</div>")
    roi_count = sum(bool(e.get("roi_applied")) for e in entries)
    filters = ("See Run details for the filters used." if report.get("evaluation_settings") else
               "CellMatchR scored both models without the Step 3 object filters.")
    if report.get("backend") == "microsam2" and report.get("evaluation_settings"):
        filters = "CellMatchR scored both models without Step 3 object filters."
        if report["evaluation_settings"].get("Before") != report["evaluation_settings"].get("After"):
            filters += (" For tiles larger than 768 px, the built-in model splits each tile again. "
                        "The retrained model uses each project tile as one input, as during training. "
                        "Scores reflect both the weights and how each model processes large tiles.")
    parts.append(f'<p>Drawn ROI applied to {roi_count} of {len(entries)} validation fields. {filters}</p>')
    if roi_count and region:
        parts.append('<p class="caption">ROI scores use only the parts of predictions and reference '
                     'cells inside the drawn boundary.</p>')
    for warning in report.get("scoring_warnings", []):
        parts.append(f'<p class="notice">{_text(warning)}</p>')
    scope = _scope(report)
    if scope:
        parts.append(f'<p class="notice">{_text(scope)}</p>')
    if not before["reference_count"]:
        parts.append('<p class="notice">No reference cells were available. F1 cannot establish an improvement.</p>')
    parts.append(_additions(comparison))
    parts.append(_scores(comparison, explain=True))
    parts.append('<p class="caption">Changes show percentage points (pp) or object counts. '
                 'A dash means the value is unavailable or undefined.</p>')
    if region == "roi" and report.get("whole_comparison"):
        parts.append(_other_scores("Whole validation fields including pixels outside the ROI",
                                   report["whole_comparison"]))
    parts.append(f'<p>CellMatchR matched predictions and reference cells one to one within each image '
                 f'at an intersection over union (IoU) of at least {_value(before["iou_threshold"], True)}. '
                 'It pooled the counts across images before calculating scores.</p>')
    parts.append('<details><summary>How to interpret the scores</summary>'
                 '<p>F1 is the harmonic mean of precision and recall. Higher recall means fewer '
                 'missed cells. If precision falls as recall rises, check the additional detections '
                 'before accepting a higher count.</p>'
                 '<p>IoU divides the area shared by two masks by their combined area. A close count '
                 'can hide poor alignment, and mean matched IoU excludes missed cells.</p>'
                 '<p>Validated cells count individual decisions other than Artifact before label selection. '
                 'The reference includes only eligible targets. It excludes artifacts and can include '
                 'bulk corrections without individual labels.</p></details>')
    return "".join(parts)


def _preview(folder, filename, label):
    # Filenames come only from the fixed report layout, never from a project path.
    if not (folder / filename).is_file():
        return ""
    return (f'<figure><figcaption>{_text(label)}</figcaption><a href="{filename}">'
            f'<img loading="lazy" src="{filename}" alt="{_text(label)}"></a></figure>')


def _history_table(history):
    unit = "step" if history.get("_unit") == "step" else "epoch"
    rows = []
    for key, label in series_labels(history).items():
        values = history[key]
        steps = history.get("_steps", {}).get(key, range(1, len(values) + 1))
        points = [(x, y) for x, y in zip(steps, values) if y is not None and isfinite(y)]
        if not points:
            continue
        low = min(points, key=lambda p: p[1])
        rows.append((label, len(points), f"{points[0][1]:.5g}", f"{points[-1][1]:.5g}",
                     points[-1][0], f"{low[1]:.5g}" if key.endswith("loss") else None,
                     low[0] if key.endswith("loss") else None))
    if not rows:
        return ""
    return ("<details><summary>Recorded values by series</summary>" +
            _table(("Series", "Points", "First", "Last", f"Last {unit}", "Lowest loss",
                    f"At {unit}"), rows) + "</details>")


def _learning(folder, report):
    history = report.get("history") or {}
    parts = ['<section id="learning"><h2>Learning curve</h2>']
    requested = report.get("requested_epochs", report.get("epochs"))
    completed, selected = report.get("completed_epochs"), report.get("selected_epoch")
    if completed is not None and requested is not None:
        parts.append(f"<p>The trainer completed <strong>{_text(completed)} of {_text(requested)}</strong> "
                     "requested epochs.</p>")
    if selected is not None:
        parts.append(f'<p><strong>Selected epoch {_text(selected)}</strong> · {_EPOCH_NOTE}</p>')
    for key in ("history_error", "curve_error"):
        if report.get(key):
            parts.append(f'<p class="notice">{_text(report[key])}</p>')
    curve = _preview(folder, "learning_curve.png", "Loss over training")
    if curve:
        parts.append(f'<div class="curve">{curve}</div>')
    table = _history_table(history)
    if not table:
        parts.append("<p>No loss history was available for this run.</p>")
    else:
        parts.append("<p>Training loss measures how well the model fits its training targets. "
                     "When available, validation loss tracks the fit on the validation data. "
                     "Falling training loss alongside rising validation loss can signal overfitting.</p>"
                     "<p>F1 scores the final object matches after segmentation. "
                     "A smaller loss can coincide with more missed cells or extra detections. "
                     "The lowest recorded loss may come from a different checkpoint than the saved model.</p>")
        if any(k.endswith("/instance_loss") for k in history):
            parts.append("<p>Micro-SAM uses the instance loss for automatic segmentation. "
                         "The interactive loss tracks the separate task of segmenting prompted objects.</p>")
        parts.append(table)
    if history.get("_notes"):
        parts.append(_items(history["_notes"]))
    components = _preview(folder, "loss_components.png", "Additional training signals")
    if components:
        parts.append(f'<details><summary>Loss components and diagnostics</summary>{components}</details>')
    parts.append("</section>")
    return "".join(parts)


def _images(folder, entries):
    parts = ['<section id="images"><h2>Validation images</h2>']
    if entries:
        parts.append('<p class="caption">Expand an image for its scores. Select a preview to enlarge it.</p>')
    else:
        parts.append("<p>No validation images available.</p>")
    for i, entry in enumerate(entries, 1):
        role = entry.get("role")
        title = f'{i}. {entry["sample"]}'
        if role:
            title += f' · {role}'
        scope = "Drawn ROI" if entry.get("roi_applied") else "Full field"
        if entry.get("crop"):
            scope = "Patch within ROI" if entry.get("roi_applied") else "Patch"
        before, after = entry["before"], entry["after"]
        expand = " open" if i == 1 else ""
        parts.append(f'<details{expand}><summary>{_text(title)}'
                     f'<span>{scope} · Channel {_text(entry.get("channel"))} · '
                     f'F1 {_value(before["f1"], True)} → {_value(after["f1"], True)}</span></summary>')
        review = {"mask_correction": "Bulk corrections", "cell_labels": "Individual labels"}
        artifact_word = "artifact" if entry.get("artifact_count") == 1 else "artifacts"
        parts.append(f'<p>{_text(review.get(entry.get("review_level"), "Reference"))} · '
                     f'{_value(before["reference_count"])} reference cells · '
                     f'{_value(entry.get("validated_cell_count"))} validated cells · '
                     f'{_value(entry.get("artifact_count"))} {artifact_word}</p>')
        parts.append(_additions(entry))
        parts.append('<div class="images">')
        for suffix, label in (("before", "Before training"), ("after", "After training"),
                              ("reviewed", "Reference masks")):
            parts.append(_preview(folder, f"image_{i}_{suffix}.png", label))
        parts.append('</div>')
        parts.append(_scores(compare_scores([entry])))
        if entry.get("roi_applied") or entry.get("whole"):
            extra = entry.get("whole_scores") or entry.get("whole")
            label = "Whole patch" if entry.get("crop") else "Whole image"
            label += " including pixels outside the ROI"
        else:
            extra = entry.get("roi_scores")
            label = "Inside the drawn ROI"
        if extra:
            parts.append(_other_scores(label, compare_scores([extra])))
        if entry.get("project"):
            parts.append(f'<p class="caption">Project · {_text(entry["project"])}</p>')
        parts.append("</details>")
    parts.append("</section>")
    return "".join(parts)


def _settings(report):
    settings = {
        "Model family": TRAINING_FAMILIES.get(report["backend"], report["backend"]),
        "Starting model": report.get("starting_model"),
        **epoch_settings(report),
        "Preprocessing": PREPROCESS_LABELS.get(report.get("preprocess"), report.get("preprocess")),
        "Target labels": ", ".join(report.get("selected_cell_labels", [])) or "All kept cells",
    }
    if report.get("completed_at"):
        settings["Completed"] = report["completed_at"].replace("T", " ")
    if report.get("preset"):
        settings["Training preset"] = report["preset"]
    tiling = report.get("training_tiling") or {}
    repeated = report.get("repeated_training_tiles")
    if repeated is not None:
        count = _value(repeated)
        if tiling.get("training_tiles") is not None:
            count += f' of {_value(tiling["training_tiles"])}'
        settings["Repeated training tiles"] = count
    if report.get("limit_training_to_roi") is not None:
        settings["Training area"] = "Drawn ROIs where available" if report["limit_training_to_roi"] else "Whole images"
    for key, label in (("tile_shape", "Tile size (height × width)"), ("halo", "Halo per edge (Y × X)")):
        if tiling.get(key):
            settings[label] = " × ".join(map(str, tiling[key])) + " px"
    for key, label in (("training_tiles", "Training tiles"), ("validation_tiles", "Validation tiles")):
        if tiling.get(key) is not None:
            settings[label] = _value(tiling[key])
    for key, value in (report.get("advanced") or {}).items():
        label = key.replace("_", " ").capitalize()
        settings[label] = ("Yes" if value else "No") if isinstance(value, bool) else value
    parts = ['<section id="settings"><h2>Run details</h2>', _pairs(settings)]
    if (report.get("advanced") or {}).get("sampling_focus") in ("missed_cells", "rejected_cells"):
        if repeated == 0:
            parts.append('<p>Sampling focus did not change the relative weight of any training tile.</p>')
        elif repeated:
            parts.append('<p>Sampling focus adds a second copy of each matching training tile. '
                         'Validation tiles keep their original weight.</p>')
    if report.get("evaluation_settings"):
        parts.extend(["<h3>Segmentation settings used for scoring</h3>", _pairs(report["evaluation_settings"])])
    if report.get("model_path"):
        parts.append(f'<p class="caption">Saved model · {_text(report["model_path"])}</p>')
    elif report.get("comparison_run"):
        parts.append('<p class="caption">Report only. The comparison did not retain these weights.</p>')
    if report.get("training_sources"):
        parts.append("<details><summary>Source projects</summary>")
        rows = [(source.get("project"), source.get("seg_run"), source.get("channel"))
                for source in report["training_sources"]]
        parts.append(_table(("Project", "Segmentation run", "Channel"), rows) + "</details>")
    training = report.get("training_images") or []
    samples = report.get("training_samples") or []
    if training or samples:
        parts.append(f'<details><summary>Training samples · {len(training or samples):,}</summary>')
        if training:
            rows = []
            for image in training:
                rows.append((image["sample"], image.get("channel"), image.get("original_proposals"),
                             len(image["manually_added_ids"]) if "manually_added_ids" in image else None,
                             image.get("incorrect_predictions"), image.get("seg_run")))
            parts.append(_table(("Sample", "Channel", "Proposals", "Added", "Rejected", "Run"), rows))
            parts.append('<p class="caption">Rejected includes artifacts and erased predictions. '
                         'Patch splits can list several training strips from the same image.</p>')
        else:
            parts.append(_items(samples))
        parts.append("</details>")
    for key, label in (("training_roi_warnings", "ROI warnings"), ("skipped", "Skipped samples"),
                       ("unfinished_review", "Unfinished reviews"), ("excluded_keys", "Excluded sample IDs")):
        if report.get(key):
            parts.append(f'<details><summary>{label} · {len(report[key]):,}</summary>'
                         + _items(report[key]) + "</details>")
    parts.append("</section>")
    return "".join(parts)


def write_summary(folder: Path, report: dict) -> Path:
    """Render only recorded data and sibling images, without rerunning inference."""
    model = _text(report["model"])
    entries = report["validation"]
    parts = [f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{model} · CellMatchR retraining</title><style>{_CSS}</style></head>
<body><main><header><strong>CellMatchR · Retraining report</strong>
<nav><a href="#performance">Performance</a><a href="#learning">Learning curve</a>
<a href="#images">Images</a><a href="#settings">Run details</a></nav></header>
<section id="performance"><h1>{model}</h1>
<p>Starting model · {_text(report.get("starting_model"))}</p>''']
    if report.get("notes"):
        parts.append(_items(report["notes"]))
    parts.extend([_overview(report), "</section>", _learning(folder, report),
                  _images(folder, entries), _settings(report)])
    if report.get("csv_error"):
        parts.append(f'<p class="notice">CSV export failed. {_text(report["csv_error"])}</p>')
    files = ["report.json"] + [name for name in ("validation_metrics.csv", "learning_history.csv")
                               if (folder / name).is_file()]
    parts.append(f'<p class="caption">Data in this folder · {" · ".join(files)}</p>')
    parts.append("</main></body></html>")
    destination = folder / "report.html"
    destination.write_text("\n".join(parts), encoding="utf-8")
    return destination
