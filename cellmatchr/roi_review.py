"""Keep the slide review scope separate from the whole-image completion marker."""

import hashlib
import json
import os
from pathlib import Path

if __package__:
    from .file_paths import filesystem_path, write_json_atomically
    from .roi_mask_matching import OVERVIEW_MASK_SUFFIXES
    from .slide_roi_preview import (DRAWN_MASK_NAME, _crop_vertices, is_drawn_slide_crop,
                                    slide_review_ids, slide_roi_for_sample)
    from .validation_state import VALIDATION_FOLDER, saved_review_rows
else:
    from file_paths import filesystem_path, write_json_atomically
    from roi_mask_matching import OVERVIEW_MASK_SUFFIXES
    from slide_roi_preview import (DRAWN_MASK_NAME, _crop_vertices, is_drawn_slide_crop,
                                   slide_review_ids, slide_roi_for_sample)
    from validation_state import VALIDATION_FOLDER, saved_review_rows


def has_review_region(sample):
    sample = Path(sample)
    return is_drawn_slide_crop(sample.name) or (sample / DRAWN_MASK_NAME).is_file()


def _region_path(sample):
    sample = Path(sample)
    imported = sample / DRAWN_MASK_NAME
    if imported.is_file():
        return imported
    path = slide_roi_for_sample(sample.name, run=sample.parent)
    if not path:
        raise ValueError("The drawn ROI is missing or ambiguous. Restore the matching slide ROI mask.")
    return path


def _index_path(sample, channel):
    return Path(sample) / VALIDATION_FOLDER / f"review_roi_ch{channel}.json"


def _signature(mask, region):
    def stamp(path):
        stat = os.stat(filesystem_path(path))
        return [Path(path).name, stat.st_size, stat.st_mtime_ns]

    signature = [stamp(mask), stamp(region)]
    if str(region).lower().endswith(OVERVIEW_MASK_SUFFIXES):
        # The old converter stored the drawing and scale separately from the TIFF.
        vertices = _crop_vertices(region, (1, 1))
        signature.append(hashlib.sha256(vertices.tobytes()).hexdigest() if vertices is not None else None)
    return signature


def index_review_region(sample, channel, mask, labels):
    """Compute eligibility from the open prediction without altering any labels."""
    region = _region_path(sample)
    signature = _signature(mask, region)
    ids = slide_review_ids(labels, region)
    if _signature(mask, region) != signature:
        raise ValueError("The slide ROI or prediction changed. Reopen this image.")
    write_json_atomically(_index_path(sample, channel), {"inputs": signature, "ids": sorted(ids)})
    return ids


def cached_roi_ids(sample, channel, mask=None):
    """Read the per-channel index without opening full-sized images in folder lists."""
    path = _index_path(sample, channel)
    if not os.path.isfile(filesystem_path(path)):
        return None
    try:
        with open(filesystem_path(path), encoding="utf-8") as stream:
            record = json.load(stream)
        if mask is None:
            if __package__:
                from .roi_editor import _find_mask
            else:
                from roi_editor import _find_mask
            mask = _find_mask(str(sample), channel)
        if mask and record["inputs"] == _signature(mask, _region_path(sample)):
            ids = record["ids"]
            if isinstance(ids, list) and all(type(i) is int and i > 0 for i in ids):
                return set(ids)
    except (KeyError, OSError, TypeError, ValueError):
        pass
    return None


def roi_review_complete(sample, channel, mask=None):
    """Pending outside cells are safe only for operations restricted to this ROI."""
    ids = cached_roi_ids(sample, channel, mask)
    return bool(ids) and ids.issubset(saved_review_rows(sample, channel))
