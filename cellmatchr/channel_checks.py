"""Inspect acquisition metadata and record which segmentation results can be used."""

from collections import Counter
from math import prod
import json
import os
from pathlib import Path
import re
from xml.etree import ElementTree

if __package__:
    from .file_paths import filesystem_path, write_json_atomically
else:
    from file_paths import filesystem_path, write_json_atomically


REPORT_NAME = "_channel_check.json"
PROMPT_PREFIX = "[CHANNEL CHECK] "
ACQUISITION_NOTE = (
    "Use separate projects for images acquired with different settings. "
    "Analyze each project separately and combine the exported summaries if appropriate."
)


def tiff_axes_index(shape, axes):
    """Select singleton dimensions the TIFF splitter ignores."""
    if len(shape) != len(axes):
        return None
    index = tuple(0 if axis not in "ZCSYX" and size == 1 else slice(None)
                  for axis, size in zip(axes, shape))
    axes = "".join(axis for axis, pos in zip(axes, index) if isinstance(pos, slice))
    if len(set(axes)) == len(axes) and {"Y", "X"} <= set(axes) <= set("ZCSYX"):
        return axes, index
    return None


def _tiff_count(shape, axes):
    if "T" in axes and len(shape) == len(axes):
        i = axes.index("T")
        shape, axes = shape[:i] + shape[i + 1:], axes[:i] + axes[i + 1:]
    if tiff_axes_index(shape, axes) is not None:
        return prod(shape[i] for i, axis in enumerate(axes) if axis in "CS")
    if len(shape) == 2:
        return 1
    if len(shape) == 3:
        if "C" in axes:
            return shape[axes.index("C")]
        if "Z" in axes:
            return 1
        return next((size for size in (shape[0], shape[-1]) if size <= 10), 1)
    if len(shape) == 4:
        return shape[axes.index("C")] if {"C", "Z"} <= set(axes) else min(shape[:2])
    raise ValueError(f"Unsupported TIFF dimensions {shape}")


def _xml_names(metadata, parent, attribute):
    if not metadata:
        return ()
    try:
        root = ElementTree.fromstring(metadata)
    except (ValueError, ElementTree.ParseError):
        return ()
    group = root.find(parent)
    return tuple(node.get(attribute, "") for node in group.findall("{*}Channel")) if group is not None else ()


def _lif_channel_names(root, prefix=""):
    """Use the same scoping as readlif's scene names."""
    descriptions = {}
    for element in root.findall("./Children/Element") or root.findall("./Element"):
        path = prefix + "/" + element.get("Name", "") if prefix else element.get("Name", "")
        channels = element.findall("./Data/Image/ImageDescription/Channels/ChannelDescription")
        if channels:
            key = path.split("/", 1)[-1]
            names = tuple(node.get("Name") or node.get("Fluor") or node.get("DyeName") or ""
                          for node in channels)
            descriptions[key] = names if key not in descriptions else ()
        descriptions.update(_lif_channel_names(element, path))
    return descriptions


def _channel_metadata(path, scene, brightfield, lif_files):
    suffix = Path(path).suffix.lower()
    if suffix in (".tif", ".tiff"):
        from tifffile import TiffFile

        with TiffFile(filesystem_path(path)) as image:
            series = image.series[0]
            if brightfield:
                return 1, ()
            count = _tiff_count(series.shape, series.axes.upper())
            names = _xml_names(image.ome_metadata, ".//{*}Pixels", "Name")
            return count, names
    if suffix == ".lif":
        from readlif.reader import LifFile

        if path not in lif_files:
            lif = LifFile(filesystem_path(path))
            lif_files[path] = lif, _lif_channel_names(lif.xml_root)
        lif, names = lif_files[path]
        image = lif.get_image(scene)
        return int(image.channels), names.get(image.name, ())
    if suffix == ".nd2":
        from nd2 import ND2File

        with ND2File(filesystem_path(path)) as image:
            names = [channel.channel.name for channel in getattr(image.metadata, "channels", ()) or ()]
            return image.sizes.get("C", 1), names
    if suffix == ".czi":
        from czifile import CziFile

        with CziFile(filesystem_path(path)) as image:
            names = _xml_names(image.metadata(), ".//{*}Dimensions/{*}Channels", "Name")
            return image.shape[image.axes.index("C")] if "C" in image.axes else 1, names

    from oiffile import OifFile

    with OifFile(filesystem_path(path)) as image:
        return image.shape[image.axes.index("C")] if "C" in image.axes else 1, ()


def _names(names, count):
    """Generic numbers describe position and do not identify a stain."""
    if len(names) != count:
        return ()
    result = tuple(str(name or "").strip().casefold() for name in names)
    result = tuple("" if re.fullmatch(r"(?:channel|ch|c)?[ :_-]*\d+", name) else name
                   for name in result)
    return result if any(result) else ()


def inspect_channels(work, channels, project_names=(), brightfield=False):
    files, samples = {}, []
    for path, scene, name in work:
        entry = {"sample": name, "path": path, "scene": scene, "count": None,
                 "names": [], "error": ""}
        try:
            count, names = _channel_metadata(path, scene, brightfield, files)
            entry.update(count=int(count), names=list(_names(names, count)))
        except Exception as error:
            entry["error"] = str(error)
        samples.append(entry)

    frequency = Counter(item["count"] for item in samples if not item["error"])
    known = (_names(project_names, len(project_names))
             if not brightfield and max(channels, default=0) < len(project_names) else ())
    options = []
    if frequency:
        counts = ([len(known)] if known else
                  sorted(count for count, n in frequency.items() if n == max(frequency.values())))
        for count in counts:
            if known:
                options.append((count, known))
                break
            layouts = Counter(tuple(s["names"]) for s in samples
                              if s["count"] == count and s["names"])
            if layouts:
                most_common = max(layouts.values())
                options.extend((count, names) for names, n in sorted(layouts.items())
                               if n == most_common)
            else:
                options.append((count, ()))
    report = {"channels": sorted(set(channels)), "reference_options": options, "samples": samples}
    return classify_channels(report, options[0] if len(options) == 1 else (None, ()))


def classify_channels(report, reference):
    count, labels = reference
    report["reference"] = [count, list(labels)]
    for item in report["samples"]:
        actual = item["count"]
        item["different_count"] = count is not None and actual is not None and actual != count
        item["missing"] = [ch for ch in report["channels"] if actual is not None and ch >= actual]
        names = item["names"]
        item["mapping"] = {}
        item["different_identity"] = bool(labels and names and any(
            expected and observed and expected != observed
            for expected, observed in zip(labels, names)
        ))
        if item["different_identity"] and not item["missing"]:
            # Reorder named channels only when each requested stain has a unique
            # match. Otherwise show the actual indexed mapping for confirmation.
            matches = {ch: names.index(labels[ch]) for ch in report["channels"]
                       if ch < len(labels) and labels[ch] and names.count(labels[ch]) == 1}
            if len(matches) == len(report["channels"]) and len(set(matches.values())) == len(matches):
                unused = set(range(actual)) - set(matches.values())
                for ch in range(actual):
                    if ch not in matches and ch in unused:
                        matches[ch] = ch
                        unused.remove(ch)
                for ch in range(actual):
                    if ch not in matches:
                        matches[ch] = min(unused)
                        unused.remove(matches[ch])
                item["mapping"] = {str(ch): source for ch, source in matches.items() if ch != source}
    return report


def read_channel_report(folder):
    path = filesystem_path(Path(folder) / REPORT_NAME)
    try:
        with open(path, encoding="utf-8") as source:
            report = json.load(source)
            if not isinstance(report, dict) or not isinstance(report.get("samples"), list):
                raise ValueError(f"Invalid channel check file: {path}")
            return report
    except FileNotFoundError:
        return {}


def write_channel_report(folder, report):
    os.makedirs(filesystem_path(folder), exist_ok=True)
    write_json_atomically(Path(folder) / REPORT_NAME, report)


def blocked_samples(folder):
    return {item["sample"] for item in read_channel_report(folder).get("samples", [])
            if item.get("skip") or item["different_count"] and item.get("include") is not True}


def channel_summary(report):
    items = report.get("samples", [])
    awaiting = sum(
        not (item.get("skip") or item["missing"] or item["error"]) and (
            item["different_identity"] and "confirmed" not in item
            or item["different_count"] and "include" not in item
        )
        for item in items
    )
    return (
        f"{sum(item['different_count'] for item in items)} with a different channel count · "
        f"{sum(bool(item.get('skip') or item['missing'] or item['error']) for item in items)} skipped · "
        f"{awaiting} awaiting approval · "
        f"{sum(item.get('include') is False for item in items)} excluded from review and analysis"
    )


def sample_label(item):
    scene = "" if item["scene"] is None else f" · scene {item['scene'] + 1}"
    count = "" if item["count"] is None else f" · {item['count']} channels"
    return f"{item['sample']} ({os.path.basename(item['path'])}{scene}{count})"
