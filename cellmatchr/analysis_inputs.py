"""Project-local inputs and review eligibility for the Analysis page."""

from __future__ import annotations

import os
from pathlib import Path, PureWindowsPath
import re
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

if __package__:
    from .channel_checks import blocked_samples
    from .file_paths import filesystem_path, prediction_channel, read_tiff, write_json_atomically
    from .roi_mask_matching import roi_mask_files, roi_match_candidates
    from .roi_review import cached_roi_ids, index_review_region, roi_review_complete
    from .slide_roi_preview import DRAWN_MASK_NAME, IMPORTED_CROP, is_drawn_slide_crop, slide_crop_mask, slide_crop_xywh, slide_roi_for_sample
    from .validation_state import get_change_state, saved_review_rows
else:
    from channel_checks import blocked_samples
    from file_paths import filesystem_path, prediction_channel, read_tiff, write_json_atomically
    from roi_mask_matching import roi_mask_files, roi_match_candidates
    from roi_review import cached_roi_ids, index_review_region, roi_review_complete
    from slide_roi_preview import DRAWN_MASK_NAME, IMPORTED_CROP, is_drawn_slide_crop, slide_crop_mask, slide_crop_xywh, slide_roi_for_sample
    from validation_state import get_change_state, saved_review_rows


IMPORTS_FOLDER = "Analysis_Inputs"
TISSUE_MASK_PREFIX = ".analysis_tissue"
DRAWN_MASK_MISSING = ".analysis_drawn_roi_missing"
VALIDATION_FOLDER = "ROI Validation Results"


def sample_output_subfolder(base, primary, run_name):
    return base if primary else f"{base}__{run_name or 'Imported'}"


def image_channel_files(sample):
    """Index the split images without opening them. Never guess between duplicate channels."""
    predicted, original = set(), {}
    with os.scandir(filesystem_path(sample)) as files:
        for entry in files:
            name = entry.name.lower()
            if name.startswith(".") or not name.endswith(".tif") or not entry.is_file():
                continue
            raw = re.search(r"_split_ch(\d+)\.tif$", name)
            if raw:
                channel = int(raw[1])
                original[channel] = entry.path if channel not in original else None
            elif not any(word in name for word in ("coverage", "combined", "debug", "unfiltered")):
                channel = prediction_channel(name)
                if channel is not None:
                    predicted.add(channel)
    return predicted, original


def image_channels(sample):
    predicted, original = image_channel_files(sample)
    return predicted, set(original)


def image_folders(run):
    if not run or not os.path.isdir(filesystem_path(run)):
        return []
    blocked = blocked_samples(run)
    with os.scandir(filesystem_path(run)) as entries:
        return sorted(entry.path for entry in entries
                      if entry.name not in blocked and not entry.name.startswith((".", "DEBUG"))
                      and entry.is_dir())


def imported_runs(project, records):
    if not project or not isinstance(records, list):
        return []
    imports = Path(project).resolve() / IMPORTS_FOLDER
    result = []
    for item in records:
        if not isinstance(item, dict):
            continue
        key = item.get("folder")
        if (not isinstance(key, str) or key in ("", ".", "..") or Path(key).name != key
                or PureWindowsPath(key).name != key or ":" in key):
            continue
        root = imports / key / "Segmentation"
        if root.is_dir() and root.resolve().is_relative_to(imports.resolve()):
            result.append((str(item.get("name") or key), str(root)))
    return result


def analysis_samples(project, primary, records):
    roots = [(Path(project).name if project else "Current project", primary)]
    roots.extend(imported_runs(project, records))
    seen = set()
    samples = []
    for title, run in roots:
        for path in image_folders(run):
            canonical = os.path.normcase(os.path.realpath(path))
            if canonical not in seen:
                seen.add(canonical)
                samples.append((title, path, run == primary))
    return samples


def saved_label_names(samples, cancelled=None):
    """Read historical review labels without opening or hashing the image files."""
    names = {}
    for path, channel in samples:
        if cancelled is not None and cancelled():
            break
        try:
            rows = saved_review_rows(path, channel)
        except (OSError, ValueError):
            continue
        for row in rows.values():
            word = row["Decision"].strip()
            if word and word.upper() != "ARTIFACT":
                names.setdefault(word.upper(), word)
    return names


def image_review_scope(sample, channels):
    """Return the largest area reviewed on every predicted channel."""
    folder = Path(sample) / VALIDATION_FOLDER
    if not channels:
        return None
    scope = "whole"
    for ch in channels:
        state = get_change_state(sample, ch, verify_hash=False)["status"]
        if state == "unknown":
            return None
        if state != "pending" and ((folder / f"_validation_complete_ch{ch}").is_file()
                                   or (len(channels) == 1 and (folder / "_validation_complete").is_file())):
            continue
        if not roi_review_complete(sample, ch):
            return None
        scope = "roi"
    return scope


def fully_reviewed(sample, channels, *, within_roi=False):
    scope = image_review_scope(sample, channels)
    return scope == "whole" or (within_roi and scope == "roi")


def _publish_import(project, name, populate):
    root = Path(project) / IMPORTS_FOLDER
    root.mkdir(parents=True, exist_ok=True)
    key = re.sub(r"[^\w.-]+", "_", name).strip("._")[:45] or "Imported"
    key = f"{key}_{uuid4().hex[:8]}"
    with TemporaryDirectory(prefix=".preparing-", dir=root) as scratch:
        staged = Path(scratch) / key
        run = staged / "Segmentation"
        run.mkdir(parents=True)
        count = populate(run)
        if not count:
            raise ValueError("The selected source contains no usable prediction masks.")
        staged.rename(root / key)
    return {"name": name, "folder": key}


def import_project_run(project, source_run, name, tissue_folder="", choices=None):
    source = Path(source_run).resolve()
    masks = roi_mask_files(tissue_folder)
    choices = choices or {}

    def populate(run):
        count = 0
        for path in image_folders(source):
            if not image_channels(path)[0]:
                continue
            sample = Path(path)
            target = run / sample.name
            target.mkdir()
            for item in sample.iterdir():
                lower = item.name.lower()
                if (item.is_file() and lower.endswith(".tif")
                        and (prediction_channel(lower) is not None or re.search(r"_split_ch\d+\.tif$", lower))
                        and not lower.startswith(".")
                        and not any(text in lower for text in ("debug", "unfiltered", "coverage", "combined"))):
                    shutil.copy2(filesystem_path(item), filesystem_path(target / item.name))
            review = sample / VALIDATION_FOLDER
            if review.is_dir():
                # Copy the decision records and completion markers used by analysis.
                review_target = target / VALIDATION_FOLDER
                review_target.mkdir()
                for item in review.iterdir():
                    if item.is_file() and (item.suffix in (".tsv", ".json") or item.name.startswith("_validation_complete")):
                        shutil.copy2(filesystem_path(item), filesystem_path(review_target / item.name))
            tissue, candidates = roi_match_candidates(sample.name, masks)
            tissue = tissue or next((p for p in candidates if Path(p).name == choices.get(sample.name)), None)
            drawn = slide_roi_for_sample(sample.name, run=source)
            if drawn:
                import tifffile

                prediction = next(p for p in target.iterdir() if prediction_channel(p.name) is not None)
                with tifffile.TiffFile(filesystem_path(prediction)) as tif:
                    shape = tif.series[0].shape
                clipped, _ = slide_crop_mask(drawn, shape)
                tifffile.imwrite(filesystem_path(target / DRAWN_MASK_NAME), clipped.astype("uint8"))
                write_json_atomically(target / IMPORTED_CROP, slide_crop_xywh(drawn, shape))
                # The imported ROI is a new, full-resolution TIFF. Bind its
                # review index to the copy, independently of the source project.
                for ch in image_channels(sample)[0]:
                    if cached_roi_ids(sample, ch) is not None:
                        prediction = sorted(p for p in target.iterdir() if prediction_channel(p.name) == ch)[-1]
                        index_review_region(target, ch, prediction, read_tiff(prediction))
            elif is_drawn_slide_crop(sample.name):
                (target / DRAWN_MASK_MISSING).touch()
            if tissue and drawn and Path(tissue).resolve() == Path(drawn).resolve():
                tissue = None
            if tissue:
                shutil.copy2(filesystem_path(tissue), filesystem_path(target / (TISSUE_MASK_PREFIX + Path(tissue).suffix.lower())))
            count += 1
        return count

    record = _publish_import(project, name, populate)
    record["source_run"] = str(source)
    return record


def _read_original_channels(path):
    import tifffile

    with tifffile.TiffFile(filesystem_path(path)) as source:
        series = source.series[0]
        axes, image = series.axes, series.asarray()
    if axes == "YX":
        return image[None, ...]
    if axes in ("CYX", "SYX"):
        return image
    if axes in ("YXC", "YXS"):
        return image.transpose(2, 0, 1)
    raise ValueError(f"{Path(path).name} is not a 2-D TIFF or a channel stack (axes {axes}).")


def _read_object_mask(path, shape, binary):
    import numpy as np
    from skimage.draw import polygon
    from skimage.measure import label

    suffix = Path(path).suffix.lower()
    if suffix in (".roi", ".zip"):
        from roifile import roiread
        rois = roiread(filesystem_path(path))
        labels = np.zeros(shape, np.uint32)
        for number, roi in enumerate(rois if isinstance(rois, list) else [rois], 1):
            coords = roi.coordinates()
            if coords is None or len(coords) < 3:
                raise ValueError(f"{Path(path).name} contains a region without a polygon boundary.")
            rows, cols = polygon(coords[:, 1], coords[:, 0], shape=shape)
            if np.any(labels[rows, cols]):
                raise ValueError(f"{Path(path).name} has overlapping ROI outlines. Export a non-overlapping label TIFF.")
            labels[rows, cols] = number
        return labels
    labels = read_tiff(path)
    if labels.shape != shape or labels.dtype.kind not in "uib" or np.any(labels < 0):
        raise ValueError(f"{Path(path).name} must be a non-negative 2-D mask matching its original image.")
    if binary:
        return label(labels > 0, connectivity=2).astype(np.uint32)
    return labels.astype(np.uint32) if labels.dtype.kind == "b" else labels


def import_external_images(project, pairs, *, binary, mask_channel):
    import tifffile

    def populate(run):
        used = set()
        for image, mask, tissue in pairs:
            name = Path(image).stem
            key = name.casefold()
            if key in used or name.startswith((".", "DEBUG")):
                raise ValueError(f"Use distinct image names without a leading dot or DEBUG prefix: {name}")
            used.add(key)
            channels = _read_original_channels(image)
            if not 0 <= mask_channel < len(channels):
                raise ValueError(f"{name} has no Channel {mask_channel}.")
            labels = _read_object_mask(mask, channels.shape[-2:], binary)
            sample = run / name
            sample.mkdir()
            for channel, pixels in enumerate(channels):
                tifffile.imwrite(filesystem_path(sample / f"{name}_split_ch{channel}.tif"), pixels)
            tifffile.imwrite(filesystem_path(sample / f"{name}_predict_original_ch{mask_channel}_imported.tif"), labels)
            if tissue:
                if Path(tissue).suffix.lower() in (".tif", ".tiff") and read_tiff(tissue).shape != labels.shape:
                    raise ValueError(f"The tissue mask for {name} must match the image dimensions.")
                shutil.copy2(filesystem_path(tissue), filesystem_path(sample / (TISSUE_MASK_PREFIX + Path(tissue).suffix.lower())))
        return len(used)

    return _publish_import(project, "External masks", populate)


def imported_tissue_mask(sample):
    return next((str(path) for path in sorted(Path(sample).glob(TISSUE_MASK_PREFIX + ".*"))
                 if path.is_file()), None)
