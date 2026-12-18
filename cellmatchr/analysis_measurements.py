"""Measurement plans for predicted regions and original image channels."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
if __package__:
    from .analysis_inputs import image_channels, image_folders
else:
    from analysis_inputs import image_channels, image_folders


# Display label, output columns, and whether an original intensity image is required.
METRICS = {
    "area": ("Area", ("area_px",), False),
    "mean": ("Mean gray value", ("mean_intensity",), True),
    "min_max": ("Min & max gray value", ("min_intensity", "max_intensity"), True),
    "std": ("Standard deviation", ("intensity_std",), True),
    "median": ("Median", ("median_intensity",), True),
    "mode": ("Modal gray value", ("mode_intensity",), True),
    "density": ("Integrated density", ("integrated_intensity",), True),
    "centroid": ("Centroid", ("centroid_y", "centroid_x"), False),
    "center_of_mass": ("Center of mass", ("center_of_mass_y", "center_of_mass_x"), True),
    "perimeter": ("Perimeter", ("perimeter_px",), False),
    "bounds": ("Bounding rectangle", ("top_y", "left_x", "height_px", "width_px"), False),
    "ellipse": ("Fit ellipse", ("major_axis_px", "minor_axis_px", "orientation_deg"), False),
    "shape": ("Shape descriptors", ("circularity", "aspect_ratio", "roundness", "solidity"), False),
    "feret": ("Maximum Feret diameter", ("feret_max_px",), False),
    "skewness": ("Skewness", ("intensity_skewness",), True),
    "kurtosis": ("Excess kurtosis", ("intensity_excess_kurtosis",), True),
}
DEFAULT_METRICS = ("area", "mean", "min_max")
SLIDE_AXES = {"centroid_x": 0, "centroid_y": 1, "center_of_mass_x": 0,
              "center_of_mass_y": 1, "left_x": 0, "top_y": 1}


def add_slide_coordinates(table, origin):
    """Translate positions only. An unknown slide origin leaves the extra fields blank."""
    if origin is None:
        return
    for key, axis in SLIDE_AXES.items():
        if key in table:
            offset = origin[axis]
            table[f"slide_{key}"] = table[key] + offset if offset is not None else None


def roi_sources(channels):
    channels = tuple(sorted(set(channels)))
    yield from (("channel", (channel,)) for channel in channels)
    for size in range(2, len(channels) + 1):
        for group in combinations(channels, size):
            yield "intersection", group
            yield "union", group


def roi_title(operation, channels):
    if operation == "channel":
        return f"Channel {channels[0]} ROI"
    return f"{operation.title()} of " + " & ".join(f"Ch {channel}" for channel in channels)


def discover_channels(run_folder):
    """Return predicted and original channel sets across saved sample folders."""
    predicted, original = set(), set()
    for sample in image_folders(run_folder):
        masks, raw = image_channels(sample)
        predicted.update(masks)
        original.update(raw)
    return predicted, original


@dataclass(frozen=True)
class Measurement:
    operation: str
    channels: tuple
    intensity_channel: int | None
    metrics: tuple

    @property
    def source(self):
        return self.operation, self.channels

    @property
    def source_key(self):
        if self.operation == "channel":
            return f"channel_{self.channels[0]}_roi"
        return self.operation + "_ch" + "_".join(map(str, self.channels))

    @property
    def key(self):
        suffix = f"_intensity_ch{self.intensity_channel}" if self.intensity_channel is not None else ""
        return self.source_key + suffix

    def columns(self, *, slide=False):
        for metric in self.metrics:
            for column in METRICS[metric][1]:
                yield column
                if slide and column in SLIDE_AXES:
                    yield f"slide_{column}"

    def config(self):
        return {"operation": self.operation, "channels": list(self.channels),
                "intensity_channel": self.intensity_channel, "metrics": list(self.metrics)}


def measurement(operation, channels, intensity_channel, metrics):
    channels = tuple(sorted(channels))
    if (not channels or len(set(channels)) != len(channels)
            or any(type(channel) is not int or channel < 0 for channel in channels)
            or (operation == "channel" and len(channels) != 1)
            or (operation in ("intersection", "union") and len(channels) < 2)
            or operation not in ("channel", "intersection", "union")):
        raise ValueError("Choose a valid predicted ROI source.")
    metrics = tuple(dict.fromkeys(metrics))
    if not metrics or any(key not in METRICS for key in metrics):
        raise ValueError("Choose one or more supported measurements.")
    if any(METRICS[key][2] for key in metrics):
        if type(intensity_channel) is not int or intensity_channel < 0:
            raise ValueError("Choose the original image channel for intensity measurements.")
    else:
        intensity_channel = None
    return Measurement(operation, channels, intensity_channel, metrics)


def load_measurements(records):
    if not isinstance(records, list):
        raise ValueError("The measurement plan must be a list.")
    plan = {}
    for item in records:
        if not isinstance(item, dict):
            raise ValueError("Invalid measurement in the saved plan.")
        try:
            spec = measurement(item["operation"], item["channels"],
                               item.get("intensity_channel"), item["metrics"])
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid measurement in the saved plan.") from exc
        previous = plan.get(spec.key)
        if previous:
            spec = measurement(*spec.source, spec.intensity_channel, previous.metrics + spec.metrics)
        plan[spec.key] = spec
    return list(plan.values())


def default_measurements(channels):
    return [measurement("channel", (ch,), ch, DEFAULT_METRICS) for ch in sorted(set(channels))]


def measurement_plan_problem(plan, predicted, original=None):
    if not plan:
        return "Add at least one measurement to run analysis."
    for spec in plan:
        if set(spec.channels) - set(predicted):
            return f"{roi_title(*spec.source)} has no prediction mask in this run."
        if (original is not None and spec.intensity_channel is not None
                and spec.intensity_channel not in original):
            return f"The original image for Channel {spec.intensity_channel} is missing."
    return ""


def combine_rois(label_images, operation):
    """Keep original label IDs, or label 8-connected components in a pixelwise combination."""
    if operation == "channel":
        return label_images[0]

    import numpy as np
    from skimage.measure import label

    first, *others = label_images
    foreground = first > 0
    combine = np.logical_and if operation == "intersection" else np.logical_or
    for image in others:
        if image.shape != foreground.shape:
            raise ValueError("Prediction masks for the ROI combination have different dimensions.")
        combine(foreground, image > 0, out=foreground)
    return label(foreground, connectivity=2)


def measure_regions(labels, intensity, tissue_mask, tissue_rule, spec, *, slide_origin=None):
    import numpy as np
    import pandas as pd
    from skimage.measure import regionprops

    if labels.ndim != 2 or (intensity is not None and intensity.shape != labels.shape):
        raise ValueError("The prediction mask and original intensity image must have matching 2-D dimensions.")
    if tissue_mask is not None and tissue_mask.shape != labels.shape:
        raise ValueError("The tissue ROI and predicted mask have different dimensions.")
    if labels.dtype.kind not in "iu" or (labels.dtype.kind == "i" and labels.min() < 0):
        raise ValueError("Prediction masks must contain non-negative integer labels.")

    # Compact sparse labels for regionprops while retaining the actual ROI IDs in the output.
    ids = np.unique(labels)
    if len(ids) and ids[-1] > max(1024, 4 * len(ids)):
        ids = ids[ids > 0]
        labels = np.searchsorted(np.r_[0, ids], labels)
    else:
        ids = None

    titles = ("measurement", "roi_source", "roi_id", "intensity_channel", "inside_roi")
    columns = list(spec.columns())
    rows = []
    for region in regionprops(labels):
        inside = None
        if tissue_mask is not None:
            if tissue_rule == "any_pixel":
                inside = bool(np.any(tissue_mask[region.slice] & region.image))
            else:
                y, x = (int(round(value)) for value in region.centroid)
                inside = bool(tissue_mask[y, x])
        roi_id = region.label if ids is None else int(ids[region.label - 1])
        values = ()
        if intensity is not None:
            coords = region.coords
            raw = intensity[coords[:, 0], coords[:, 1]].astype(np.float64)
            finite = np.isfinite(raw)
            values = raw[finite]
        result = []
        for metric in spec.metrics:
            if METRICS[metric][2]:
                result.extend(_intensity_metric(metric, values, coords[finite] if metric == "center_of_mass" else None))
            else:
                result.extend(_geometry_metric(metric, region))
        rows.append((spec.key, roi_title(*spec.source), roi_id, spec.intensity_channel, inside, *result))
    table = pd.DataFrame(rows, columns=(*titles, *columns))
    add_slide_coordinates(table, slide_origin)
    return table


def _geometry_metric(metric, region):
    import math

    if metric == "area":
        return (int(region.area),)
    if metric == "centroid":
        return region.centroid
    if metric == "perimeter":
        return (region.perimeter,)
    if metric == "bounds":
        y, x, bottom, right = region.bbox
        return y, x, bottom - y, right - x
    if metric == "ellipse":
        return region.axis_major_length, region.axis_minor_length, math.degrees(region.orientation)
    if metric == "shape":
        major, minor, perimeter = region.axis_major_length, region.axis_minor_length, region.perimeter
        return (min(1.0, 4 * math.pi * region.area / perimeter ** 2) if perimeter else None,
                major / minor if minor else None,
                4 * region.area / (math.pi * major ** 2) if major else None, region.solidity)
    if min(region.image.shape) == 1:
        return (math.hypot(*region.image.shape),)
    return (region.feret_diameter_max,)


def _intensity_metric(metric, values, coords):
    import numpy as np

    if not len(values):
        return (None,) * len(METRICS[metric][1])
    if metric == "mean":
        return (values.mean(),)
    if metric == "min_max":
        return values.min(), values.max()
    if metric == "std":
        return (values.std(ddof=1) if len(values) > 1 else 0.0,)
    if metric == "median":
        return (np.median(values),)
    if metric == "mode":
        unique, frequency = np.unique(values, return_counts=True)
        return (unique[frequency.argmax()],)
    if metric == "density":
        return (values.sum(),)
    if metric == "center_of_mass":
        weight = values.sum()
        return tuple(values @ coords / weight) if weight else (None, None)
    deviation = values.std()
    if not deviation:
        return (None,)
    standardized = (values - values.mean()) / deviation
    return ((standardized ** 3).mean(),) if metric == "skewness" else ((standardized ** 4).mean() - 3,)


@dataclass(frozen=True)
class IoUReport:
    channels: tuple[int, int]
    threshold: float
    intensity_channels: tuple[int | str, ...]
    metrics: tuple[str, ...]
    legacy_name: bool = False

    @property
    def key(self):
        return "iou" if self.legacy_name else f"iou_ch{self.channels[0]}_ch{self.channels[1]}"

    def config(self):
        return {"channels": list(self.channels), "threshold": self.threshold,
                "intensity_channels": list(self.intensity_channels), "metrics": list(self.metrics)}

    def measurements_for(self, channel):
        geometry = tuple(metric for metric in self.metrics if not METRICS[metric][2])
        intensity = tuple(metric for metric in self.metrics if METRICS[metric][2])
        if geometry:
            yield measurement("channel", (channel,), None, geometry)
        if intensity:
            for source in dict.fromkeys(channel if ch == "own" else ch for ch in self.intensity_channels):
                yield measurement("channel", (channel,), source, intensity)

    def matched_columns(self, channel, spec, *, slide=False):
        suffix = f"_ch{spec.intensity_channel}" if spec.intensity_channel is not None else ""
        return {column: f"ch{channel}_matched_{column}{suffix}"
                for column in spec.columns(slide=slide)}

    def summary_columns(self):
        yield f"{self.key}_matched_pair_count"
        for channel in self.channels:
            yield f"{self.key}_ch{channel}_roi_count"
            yield f"{self.key}_ch{channel}_matched_roi_count"
            for spec in self.measurements_for(channel):
                for column in self.matched_columns(channel, spec).values():
                    yield f"{self.key}_{column}"


def parse_iou(settings):
    from math import isfinite

    try:
        first, second = settings["channels"]
        threshold = float(settings["threshold"])
        legacy = "intensity_channels" not in settings and "metrics" not in settings
        old_source = settings.get("intensity")
        intensity = tuple(dict.fromkeys(settings.get(
            "intensity_channels", [] if old_source is None else [old_source])))
        metrics = tuple(dict.fromkeys(settings.get("metrics", ["mean"] if old_source is not None else [])))
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("Choose two predicted channels and an IoU threshold from 0 to 1.") from exc
    if (any(type(ch) is not int or ch < 0 for ch in (first, second)) or first == second
            or not isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("Choose distinct predicted channels and an IoU threshold from 0 to 1.")
    if any(ch != "own" and (type(ch) is not int or ch < 0) for ch in intensity):
        raise ValueError("Choose valid original intensity channels for the IoU report.")
    if any(key not in METRICS for key in metrics):
        raise ValueError("Choose supported measurements for the IoU report.")
    needs_intensity = any(METRICS[key][2] for key in metrics)
    if needs_intensity and not intensity:
        raise ValueError("Choose one or more original channels for the selected intensity measurements.")
    return IoUReport((first, second) if legacy else tuple(sorted((first, second))),
                     threshold, intensity if needs_intensity else (), metrics, legacy)


def load_iou_reports(records):
    if not records:
        return []
    if isinstance(records, dict):
        return [parse_iou(records)]
    if not isinstance(records, list) or not all(isinstance(item, dict) for item in records):
        raise ValueError("The saved IoU reports are invalid.")
    reports = [parse_iou(item) for item in records]
    if len({tuple(sorted(item.channels)) for item in reports}) != len(reports):
        raise ValueError("Each IoU channel pair can have one report.")
    if any(item.legacy_name for item in reports):
        raise ValueError("Multiple IoU reports require a measurement list for each pair.")
    return reports


def iou_input_channels(report):
    masks = set(report.channels)
    original = {spec.intensity_channel for ch in masks for spec in report.measurements_for(ch)
                if spec.intensity_channel is not None}
    return masks, original
