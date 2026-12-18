"""Find and draw the scan region associated with a converted image."""

import json
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFilter, ImageOps

if __package__:
    from .file_paths import read_tiff
    from .roi_mask_matching import FULLRES_MASK_SUFFIXES, SLIDE_MASK_SUFFIXES, roi_mask_files, roi_match_candidates
    from .slide_signal import read_run_progress
else:
    from file_paths import read_tiff
    from roi_mask_matching import FULLRES_MASK_SUFFIXES, SLIDE_MASK_SUFFIXES, roi_mask_files, roi_match_candidates
    from slide_signal import read_run_progress

MASK_FOLDER = "DONOTDELETE-MASK_FOR_VSI"


def is_drawn_slide_crop(sample):
    """Identify a converter export that represents a named drawn region."""
    return re.search(r"_slice\d+_roi\d+_FULLRES(?:_|$)", sample, re.IGNORECASE) is not None


def slide_roi_for_sample(sample, *, run=None, source=None):
    """Use the exact paired region. Older runs can match a unique export."""
    if source:
        folder = Path(source).parent
        exporter = folder.parent if folder.name == "exports" else folder
        folders = [exporter / MASK_FOLDER]
    elif run:
        run = Path(run)
        inputs = read_run_progress(run).get("input_sources")
        converter = inputs.get("converter_run") if isinstance(inputs, dict) else None
        if converter == "":
            return None
        if isinstance(converter, str) and converter and Path(converter).name == converter:
            folders = [run.parent / converter / MASK_FOLDER]
        else:
            folders = [path / MASK_FOLDER for path in run.parent.glob("VSI_Converted_TIFF*")]
    else:
        return None
    masks = [mask for folder in folders for mask in roi_mask_files(folder)
             if mask.lower().endswith(SLIDE_MASK_SUFFIXES)]
    match, _ = roi_match_candidates(sample, masks)
    return match


def _crop_vertices(path, size):
    """Map the saved polygon into the exact bounding crop used by the exporter."""
    import numpy as np

    mask_path = Path(path)
    vector_path = mask_path.with_name(mask_path.name.rsplit("_mask_", 1)[0] + "_overview.geojson")
    try:
        with vector_path.open(encoding="utf-8") as source:
            feature = json.load(source)["features"][0]
        properties = feature["properties"]
        base, scene = properties["vsi_base"], int(properties["slice_one_indexed"])
        if Path(base).name != base:
            raise ValueError("Invalid slide name")
        meta = mask_path.parent.parent / "intermediate_files" / f"{base}_slice{scene:02d}_overview_meta.json"
        with meta.open(encoding="utf-8") as source:
            geometry = json.load(source)
        scale = float(geometry["scale_overview_per_full"])
        vertices = np.asarray(feature["geometry"]["coordinates"][0], dtype=float)
        if scale <= 0 or vertices.ndim != 2 or vertices.shape[1] != 2 or not np.isfinite(vertices).all():
            raise ValueError("Invalid slide coordinates")
        overview_limit = np.asarray(geometry["overview_size_wh"]) - 1
        full_limit = np.asarray(geometry["full_size_wh"]) - 1
        start = np.clip(np.floor(np.clip(np.floor(vertices.min(axis=0)), 0, overview_limit) / scale),
                        0, full_limit)
        end = np.clip(np.ceil(np.clip(np.ceil(vertices.max(axis=0)), 0, overview_limit) / scale),
                      0, full_limit)
        return (vertices / scale - start) * np.asarray(size) / (end - start + 1)
    except (OSError, ValueError, TypeError, IndexError, KeyError):
        return None


def slide_crop_mask(path, shape):
    """Return the filled region in crop coordinates and its alignment method."""
    import numpy as np

    if str(path).lower().endswith(FULLRES_MASK_SUFFIXES):
        mask = read_tiff(path)
        if mask.shape != tuple(shape):
            raise ValueError(f"Full-resolution slide ROI {mask.shape} does not match crop {tuple(shape)}.")
        return mask > 0, "full-resolution mask"

    from skimage.draw import polygon

    size = (shape[1], shape[0])
    vertices = _crop_vertices(path, size)
    if vertices is not None:
        mask = np.zeros(shape, dtype=bool)
        rr, cc = polygon(vertices[:, 1], vertices[:, 0], shape=shape)
        mask[rr, cc] = True
        return mask, "saved polygon"
    mask = _cropped_overview_mask(path, size)
    if mask is None:
        raise ValueError("The saved slide ROI mask is empty.")
    return np.asarray(mask) > 0, "overview-mask fallback"


def _cropped_overview_mask(path, size):
    import numpy as np

    mask = Image.fromarray((read_tiff(path) > 0).astype(np.uint8) * 255)
    bounds = mask.getbbox()
    return mask.crop(bounds).resize(size, Image.Resampling.NEAREST) if bounds else None


def slide_outline(path, size):
    """Rasterize the boundary in cropped-image coordinates for a preview."""
    import numpy as np

    vertices = _crop_vertices(path, size)
    if vertices is not None:
        display = np.clip(vertices, 0, np.asarray(size) - 1)
        outline = Image.new("1", size)
        ImageDraw.Draw(outline).line([tuple(point) for point in display], fill=1, width=2)
        return np.asarray(outline)

    if str(path).lower().endswith(FULLRES_MASK_SUFFIXES):
        # Without the vector file, retain the crop margins in the preview.
        mask = Image.fromarray(read_tiff(path)).resize(size, Image.Resampling.NEAREST)
    else:
        mask = _cropped_overview_mask(path, size)
        if mask is None:
            return None
    padded = ImageOps.expand(mask, border=2, fill=0)
    eroded = padded.filter(ImageFilter.MinFilter(5)).crop((2, 2, size[0] + 2, size[1] + 2))
    outline = (np.asarray(mask) > 0) & (np.asarray(eroded) == 0)
    return outline


def overlay_slide_outline(image, path):
    if not path:
        return image
    outline = slide_outline(path, image.size)
    if outline is None:
        return image
    image = image.convert("RGB")
    image.paste((56, 228, 237), mask=Image.fromarray(outline))
    return image
