"""Completion records for individual prediction TIFFs in a segmentation pass."""

import os
import stat

import tifffile

from .file_paths import filesystem_path
from .validation_state import has_mask_review_work


def prediction_mask_path(folder, sample, channel, preprocess):
    return filesystem_path(os.path.join(
        folder, sample, f"{sample}_predict_original_ch{channel}_{preprocess}_tile2048.tif"))


def _checkpoint(path, shape, info):
    return {"file": os.path.basename(path), "shape": list(shape),
            "size_bytes": info.st_size, "mtime_ns": info.st_mtime_ns}


def record_prediction(path, shape):
    """Record the saved mask after its channel and any QC exports finish."""
    info = os.stat(path)
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError(f"Prediction TIFF did not save a mask: {path}")
    return _checkpoint(path, shape, info)


def prediction_is_current(path, checkpoint):
    if not checkpoint or checkpoint.get("file") != os.path.basename(path):
        return False
    try:
        info = os.stat(path)
    except FileNotFoundError:
        return False
    return (stat.S_ISREG(info.st_mode) and info.st_size > 0
            and info.st_size == checkpoint.get("size_bytes")
            and info.st_mtime_ns == checkpoint.get("mtime_ns"))


def _storage_matches(series, shape, size):
    return (tuple(series.shape) == tuple(shape) and series.dtype.kind in "uib"
            and all(offset + count <= size for page in series.pages
                    for offset, count in zip(page.dataoffsets, page.databytecounts)))


def verify_written_prediction(path, expected_shape):
    """Check the new TIFF layout before replacing a prediction."""
    size = os.path.getsize(path)
    with tifffile.TiffFile(path) as mask:
        if not _storage_matches(mask.series[0], expected_shape, size):
            raise ValueError(f"Prediction TIFF is incomplete or has the wrong dimensions: {path}")


def _readable_prediction(path, expected_shape):
    """Verify the old or changed mask once before trusting it for resume."""
    info = os.stat(path)
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        return None
    with tifffile.TiffFile(path) as mask:
        series = mask.series[0]
        if not _storage_matches(series, expected_shape, info.st_size):
            return None
        pixels = series.asarray()
        if pixels.dtype.kind == "i" and pixels.min() < 0:
            return None
    checkpoint = _checkpoint(path, expected_shape, info)
    if not prediction_is_current(path, checkpoint):
        raise RuntimeError(f"Prediction changed while checking it: {path}")
    return checkpoint


def recover_prediction(path, raw_path, channel, checkpoint, *, legacy):
    """Return a trusted checkpoint, or leave the channel eligible to rerun."""
    if prediction_is_current(path, checkpoint):
        return checkpoint

    reviewed = has_mask_review_work(path, channel)
    if legacy or checkpoint or reviewed:
        try:
            if checkpoint:
                shape = checkpoint["shape"]
            else:
                with tifffile.TiffFile(filesystem_path(raw_path)) as raw:
                    shape = raw.series[0].shape
            if len(shape) == 2:
                recovered = _readable_prediction(path, shape)
                if recovered:
                    return recovered
        except PermissionError:
            raise
        except (OSError, ValueError, IndexError, KeyError):
            pass
    if reviewed:
        raise ValueError(
            f"Channel {channel} has saved review work and its prediction could not be verified. "
            "Restore a valid prediction or use a new segmentation run to preserve the review."
        )
    return None
