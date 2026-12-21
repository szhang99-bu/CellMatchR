"""Write the human-readable analysis report and navigable Excel summaries."""

from html import escape
import os
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_dilation
from skimage.segmentation import find_boundaries

if __package__:
    from .analysis_measurements import label_title
    from .file_paths import filesystem_path
else:
    from analysis_measurements import label_title
    from file_paths import filesystem_path


PROJECT_WORKBOOK = "project_analysis_summary.xlsx"
IMAGE_WORKBOOK = "combined_analysis_summary.xlsx"
REPORT = "analysis_report.html"
PREVIEW = "analysis_first_image.png"
PREVIEW_MAX_SIDE = 800
CHANNEL_COLORS = ((103, 164, 255), (255, 104, 124), (90, 239, 131), (214, 128, 255),
                  (82, 219, 255), (255, 142, 212))
IOU_COLORS = ((255, 220, 67), (80, 250, 213), (255, 162, 76), (249, 255, 169))


def metric_label(key):
    def readable(part):
        return part.replace("_intensity_ch", " · intensity ch ").replace("_average_", " · mean ").replace("_", " ")

    source, marker, rest = key.partition("_labels_")
    if marker:
        labels, _, result = rest.partition("_")
        title = label_title([unquote(word) for word in labels.split("+")])
        return f"{readable(source)} · {title} · {readable(result)}"
    return readable(key)


def project_statistics(images, metric_columns):
    ordered = []
    for key in metric_columns:
        values = pd.to_numeric(images[key], errors="coerce").dropna()
        if values.empty:
            continue
        is_count = key.endswith("_count")
        ordered.append({
            "measurement": metric_label(key), "images_with_value": len(values),
            "total_across_images": int(values.sum()) if is_count else None,
            "mean_per_image": values.mean(),
            "min_image_value": values.min(), "max_image_value": values.max(),
        })
    return pd.DataFrame(ordered, columns=("measurement", "images_with_value",
                                          "total_across_images", "mean_per_image",
                                          "min_image_value", "max_image_value"))


def relative_output_link(path, parent):
    return Path(os.path.relpath(Path(path).resolve(), Path(parent).resolve())).as_posix()


def composite_preview(predictions, original_channels, read_original, matches, drawn_mask=None,
                      *, region_label="Drawn slide ROI"):
    """Composite every source channel and trace the analyzed masks."""
    shape = next(iter(predictions.values())).shape
    stride = max(1, (max(shape) + PREVIEW_MAX_SIDE - 1) // PREVIEW_MAX_SIDE)
    reduced = {ch: labels[::stride, ::stride] for ch, labels in predictions.items()}
    rgb = np.zeros((*next(iter(reduced.values())).shape, 3), dtype=np.float32)
    source_channels, legend, outlines = [], [], []
    colors = {channel: CHANNEL_COLORS[channel % len(CHANNEL_COLORS)]
              for channel in set(original_channels) | predictions.keys()}

    def mark(labels, color, label):
        edge = find_boundaries(np.pad(labels, 1), connectivity=2, mode="inner")[1:-1, 1:-1]
        # Expand the stroke toward the background while preserving the mask interior.
        stroke = edge | (binary_dilation(edge, iterations=2) & (labels == 0))
        outlines.append((stroke, color))
        legend.append((label, "#%02x%02x%02x" % color))

    for channel in sorted(original_channels):
        original = read_original(channel)
        if original is None or original.shape != shape:
            continue
        source_channels.append(channel)
        pixels = original[::stride, ::stride].astype(np.float32)
        finite = pixels[np.isfinite(pixels)]
        if finite.size:
            low, high = np.percentile(finite, (1, 99.6))
            if high > low:
                scaled = np.nan_to_num(np.clip((pixels - low) / (high - low), 0, 1))
                color = colors[channel] if len(original_channels) > 1 else (255, 255, 255)
                signal = scaled[..., None] * (np.asarray(color, np.float32) * (0.72 / 255))
                rgb += (1 - rgb) * signal

    for channel, labels in sorted(reduced.items()):
        mark(labels, colors[channel], f"Channel {channel} ROI")

    for index, ((left, right), pairs) in enumerate(matches):
        left_mask = reduced[left]
        overlap = np.zeros(left_mask.shape, dtype=bool)
        if not pairs.empty:
            left_ids = pairs[f"ch{left}_label"].to_numpy(dtype=left_mask.dtype)
            right_ids = pairs[f"ch{right}_label"].to_numpy(dtype=reduced[right].dtype)
            order = np.argsort(left_ids)
            indices = np.searchsorted(left_ids[order], left_mask).clip(max=len(order) - 1)
            overlap = (left_mask == left_ids[order][indices]) & (reduced[right] == right_ids[order][indices])
        color = IOU_COLORS[index % len(IOU_COLORS)]
        mark(overlap, color,
             f"IoU {left} & {right} · overlap of {len(pairs)} matched pairs")

    if drawn_mask is not None:
        crop = drawn_mask[::stride, ::stride]
        mark(crop, (235, 240, 248), region_label)

    rgb = np.uint8(rgb * 255)
    counts = np.sum([boundary for boundary, _ in outlines], axis=0)
    # Alternate in short strokes where different contours share the same pixels.
    rows, cols = np.ogrid[:counts.shape[0], :counts.shape[1]]
    choice = ((rows + 2 * cols) // 8) % np.maximum(counts, 1)
    rank = np.zeros_like(counts)
    for boundary, color in outlines:
        rgb[boundary & (rank == choice)] = color
        rank += boundary
    return rgb, legend, source_channels


def _save_preview(image, output):
    if image is None:
        return
    gray = np.asarray(image)
    if gray.ndim == 2 and gray.dtype != np.uint8:
        low, high = np.nanpercentile(gray, (1, 99.5))
        gray = (np.clip((gray.astype(np.float32) - low) / (high - low), 0, 1) * 255).astype(np.uint8) if high > low else np.zeros(gray.shape, np.uint8)
    rendered = Image.fromarray(gray)
    rendered.thumbnail((PREVIEW_MAX_SIDE, PREVIEW_MAX_SIDE), Image.Resampling.LANCZOS)
    rendered.save(filesystem_path(output / PREVIEW))


def add_output_hyperlinks(sheet, images):
    for title in images.columns:
        if title not in ("segmentation_output_folder", "individual_objects_file") and not title.endswith("_matched_objects_file"):
            continue
        col = images.columns.get_loc(title) + 1
        for row, link in enumerate(images[title], start=2):
            if isinstance(link, str) and link:
                cell = sheet.cell(row, col)
                cell.hyperlink = link
                cell.style = "Hyperlink"


def _file_locations(items):
    return "<dl class='paths'>" + "".join(
        f"<dt>{escape(title)}</dt><dd><code>{escape(str(path))}</code></dd>"
        for title, path in items) + "</dl>"


def write_counts_sheet(writer, counts):
    counts.to_excel(writer, sheet_name="Cell counts", index=False)
    sheet = writer.sheets["Cell counts"]
    sheet.freeze_panes = "B2"
    sheet.auto_filter.ref = sheet.dimensions
    for column in sheet.columns:
        width = max(len(str(cell.value)) for cell in column)
        sheet.column_dimensions[column[0].column_letter].width = min(60, max(12, width + 5))


def write_project_report(output, images, metric_columns, first, totals, iou=(), cell_counts=None):
    output = Path(output)
    numeric = project_statistics(images, metric_columns)
    counts_html = ""
    if cell_counts is not None and not cell_counts.empty:
        channel_totals = (cell_counts.drop(columns=["Project", "Image"])
                          .groupby(["Channel", "Region"], as_index=False).sum(numeric_only=True))
        counts_html = (
            "<section><h2>Cell counts by review label</h2>"
            "<p>The total includes unlabeled cells. Cells marked ARTIFACT are excluded from "
            "totals, measurements and IoU. Each source object is counted once per channel and region, "
            "even when it appears in several outputs. Regions may overlap.</p>"
            f'<div class="scroll">{channel_totals.to_html(index=False)}</div>'
            '<details><summary>Cell counts for each image</summary>'
            f'<div class="scroll">{cell_counts.to_html(index=False)}</div></details></section>')
    iou_notes = ""
    iou_settings = []
    if iou:
        if __package__:
            from .analysis_measurements import METRICS
        else:
            from analysis_measurements import METRICS
        for report in iou:
            left, right = report.channels
            intensity = ", ".join("Own channel" if ch == "own" else f"Channel {ch}"
                                  for ch in report.intensity_channels) or "—"
            titles = ", ".join(METRICS[key][0] for key in report.metrics) or "Counts only"
            iou_settings.append({"first_channel": left, "second_channel": right,
                                 "minimum_iou": report.threshold, "intensity_channels": intensity,
                                 "measurements": titles})
            counts = images.get(f"{report.key}_matched_pair_count", pd.Series(dtype=float)).dropna()
            result = ("Unavailable" if counts.empty else
                      f"{int(counts.sum()):,} matched pairs" if counts.sum() else "No IoU found")
            iou_settings[-1]["result"] = result
            iou_notes += (f"<p><strong>IoU {left} &amp; {right}</strong> Minimum {report.threshold:g}. "
                          f"{escape(titles)}. Intensity channels {escape(intensity)}. {result}.</p>")
    with pd.ExcelWriter(filesystem_path(output / PROJECT_WORKBOOK), engine="openpyxl") as writer:
        pd.DataFrame([totals]).to_excel(writer, sheet_name="Project totals", index=False)
        if counts_html:
            write_counts_sheet(writer, channel_totals)
        numeric.to_excel(writer, sheet_name="Project measurements", index=False)
        if iou_settings:
            pd.DataFrame(iou_settings).to_excel(writer, sheet_name="IoU settings", index=False)

    preview = ""
    first_details = "<p>No image was analyzed.</p>"
    if first is not None:
        row, image, legend, channels = first
        _save_preview(image, output)
        if image is not None:
            legend_html = "".join(
                f'<li><i style="background:{color}"></i>{escape(label)}</li>' for label, color in legend)
            caption = ("Source channels " + ", ".join(map(str, channels)) + " · colour composite"
                       if channels else "Analyzed ROI outlines")
            caption += " · all source outlines after artifact removal"
            preview = (f'<figure><img src="{PREVIEW}" alt="Source image with analyzed ROI and IoU outlines">'
                       f'<figcaption>{caption}</figcaption>'
                       f'<ul class="legend">{legend_html}</ul></figure>')
        stats = pd.DataFrame(
            [(metric_label(key), value) for key in metric_columns
             if pd.notna(value := row.get(key))],
            columns=("Measurement", "Value"),
        )
        locations = []
        for key, value in row.items():
            if not isinstance(value, str) or not value:
                continue
            if key == "segmentation_output_folder" or key == "individual_objects_file" or key.endswith("_matched_objects_file"):
                label = ("Segmentation output folder" if key == "segmentation_output_folder"
                         else "Individual objects" if key == "individual_objects_file" else metric_label(key))
                locations.append((label, (output / value).resolve()))
        region = escape(str(row.get("analysis_region") or "whole image"))
        first_details = (f"<h3>{escape(str(row['project_name']))}</h3><p>Analyzed region · {region}</p>"
                         + stats.to_html(index=False, na_rep="—", float_format=lambda n: f"{n:.4g}")
                         + _file_locations(locations))

    cards = "".join(f'<div><strong>{value}</strong><span>{escape(label)}</span></div>'
                    for label, value in totals.items())
    stats = numeric.rename(columns=lambda key: key.replace("_", " ").capitalize())
    table = stats.to_html(index=False, na_rep="—", float_format=lambda n: f"{n:.4g}")
    paths = _file_locations([("Analysis folder", output.resolve()),
                             ("Project summary workbook", output.resolve() / PROJECT_WORKBOOK),
                             ("Per-image workbook", output.resolve() / IMAGE_WORKBOOK),
                             ("Analysis log", output.resolve() / "analysis_errors.log")])
    with open(filesystem_path(output / REPORT), "w", encoding="utf-8") as stream:
        stream.write(f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>CellMatchR analysis report</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;color:#1e293b;background:#f5f7fc;margin:0}}
main{{max-width:1200px;margin:35px auto;padding:0 25px}}
h1,h2,h3{{line-height:1.25}}h1{{font-size:2.25rem;margin-bottom:12px}}h2{{margin-top:0}}
section{{background:white;padding:23px;margin:20px 0;border:1px solid #d9e2ee;border-radius:10px}}
a{{color:#164f98}}.cards{{display:flex;gap:16px;flex-wrap:wrap}}.cards div{{padding:10px 16px;background:#e9f1fc;min-width:105px;border-radius:6px}}
strong,span{{display:block}}.cards strong{{font-size:1.6rem}}.location{{border-left:5px solid #365783;padding:12px 16px;background:#edf3fb}}
.location strong{{display:inline}}.content{{display:flex;gap:26px;align-items:start;flex-wrap:wrap}}.content>div{{flex:1;min-width:290px}}figure{{margin:22px 0 0;max-width:45%;min-width:260px}}img{{max-width:100%;border-radius:4px}}figcaption{{color:#475569}}
table{{border-collapse:collapse;width:100%;border:none}}th,td{{padding:7px 10px;border:0;border-bottom:1px solid #e2e8f0;text-align:left}}th{{background:#eff3f9}}.scroll{{overflow:auto}}
summary{{margin:16px 0 8px;color:#164f98;font-weight:600;cursor:pointer}}details .scroll{{max-height:60vh}}details th{{position:sticky;top:0}}
.legend{{list-style:none;padding:0}}.legend li{{display:flex;gap:8px;align-items:center}}.legend i{{width:14px;height:14px;border:1px solid #64748b;border-radius:3px}}
.paths dt{{font-weight:600;margin-top:9px}}.paths dd{{margin:2px 0;overflow-wrap:anywhere}}.paths code{{color:#334155}}
</style></head><body><main>
<h1>CellMatchR analysis report</h1>
<section aria-label="Analysis completion"><div class="cards">{cards}</div>
<p class="location"><strong>Individual-image analysis outputs are in the Segmentation folder.</strong> Open the appropriate sample’s analysis subfolder for its per-object CSV and IoU tables. Imported samples have their own Segmentation folders under Analysis_Inputs.</p>
{paths}</section>
{counts_html}
<section><h2>Project-wide measurements</h2>{iou_notes}<p>Each image contributes one value to these averages. Count totals sum the images with that result.</p><div class="scroll">{table}</div></section>
<section><h2>First analyzed image</h2><div class="content">{preview}<div class="scroll">{first_details}</div></div></section>
</main></body></html>''')
