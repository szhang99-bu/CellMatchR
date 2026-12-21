"""Find and draw the scan region associated with a converted image."""

import json
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFilter, ImageOps

if __package__:
    from .file_paths import filesystem_path, read_tiff
    from .roi_mask_matching import FULLRES_MASK_SUFFIXES, SLIDE_MASK_SUFFIXES, roi_mask_files, roi_match_candidates
    from .slide_signal import read_run_progress
else:
    from file_paths import filesystem_path, read_tiff
    from roi_mask_matching import FULLRES_MASK_SUFFIXES, SLIDE_MASK_SUFFIXES, roi_mask_files, roi_match_candidates
    from slide_signal import read_run_progress

MASK_FOLDER = "DONOTDELETE-MASK_FOR_VSI"
IMPORTED_CROP = ".analysis_slide_crop.json"
DRAWN_MASK_NAME = ".analysis_drawn_roi.tif"


def is_drawn_slide_crop(sample):
    """Identify a converter export that represents a named drawn region."""
    return re.search(r"_slice\d+_roi\d+_FULLRES(?:_|$)", sample, re.IGNORECASE) is not None


def _mask_folders(run, source=None):
    if source:
        folder = Path(source).parent
        exporter = folder.parent if folder.name == "exports" else folder
        return [exporter / MASK_FOLDER]
    if run:
        run = Path(run)
        inputs = read_run_progress(run).get("input_sources")
        converter = inputs.get("converter_run") if isinstance(inputs, dict) else None
        if converter == "":
            return []
        if isinstance(converter, str) and converter and Path(converter).name == converter:
            return [run.parent / converter / MASK_FOLDER]
        return [path / MASK_FOLDER for path in run.parent.glob("VSI_Converted_TIFF*")]
    return []


def slide_roi_for_sample(sample, *, run=None, source=None):
    """Use the exact paired region. Older runs can match a unique export."""
    folders = _mask_folders(run, source)
    masks = [mask for folder in folders for mask in roi_mask_files(folder)
             if mask.lower().endswith(SLIDE_MASK_SUFFIXES)]
    match, _ = roi_match_candidates(sample, masks)
    return match


def slide_vector_for_sample(sample, run):
    """Coordinates still apply in whole-image mode, independently of any clipping mask."""
    prefix = re.sub(r"(_slice\d+_roi\d+)_FULLRES(?=_|$)", r"\1", sample, count=1, flags=re.I)
    candidates = [Path(filesystem_path(folder / f"{prefix}_overview.geojson")) for folder in _mask_folders(run)]
    matches = [path for path in candidates if path.is_file()]
    return matches[0] if len(matches) == 1 else None


def _slide_feature(path):
    mask = Path(path)
    vector = mask if mask.suffix == ".geojson" else mask.with_name(
        mask.name.rsplit("_mask_", 1)[0] + "_overview.geojson")
    with open(filesystem_path(vector), encoding="utf-8") as source:
        return json.load(source)["features"][0]


def _polygon_geometry(path, feature):
    """Reproduce the converter's two rounds of outward rounding and clipping."""
    import numpy as np

    properties = feature["properties"]
    base, scene = properties["vsi_base"], int(properties["slice_one_indexed"])
    if Path(base).name != base or scene < 1:
        raise ValueError("Invalid slide name or scene")
    meta = Path(path).parent.parent / "intermediate_files" / f"{base}_slice{scene:02d}_overview_meta.json"
    with open(filesystem_path(meta), encoding="utf-8") as source:
        geometry = json.load(source)
    scale = float(geometry["scale_overview_per_full"])
    vertices = np.asarray(feature["geometry"]["coordinates"][0], dtype=float)
    if (not np.isfinite(scale) or scale <= 0 or vertices.ndim != 2 or vertices.shape[1] != 2
            or len(vertices) < 3 or not np.isfinite(vertices).all()):
        raise ValueError("Invalid slide coordinates")
    for key in ("overview_size_wh", "full_size_wh"):
        if len(geometry[key]) != 2 or any(type(v) is not int or v < 1 for v in geometry[key]):
            raise ValueError("Invalid slide dimensions")
    overview_limit = np.asarray(geometry["overview_size_wh"]) - 1
    full_limit = np.asarray(geometry["full_size_wh"]) - 1
    start = np.clip(np.floor(np.clip(np.floor(vertices.min(axis=0)), 0, overview_limit) / scale),
                    0, full_limit)
    end = np.clip(np.ceil(np.clip(np.ceil(vertices.max(axis=0)), 0, overview_limit) / scale),
                  0, full_limit)
    return vertices / scale, start, end - start + 1


def slide_crop_xywh(path, shape):
    """Return a verified full-resolution crop, never infer its origin from stained pixels."""
    if not path:
        return None
    try:
        if Path(path).name == IMPORTED_CROP:
            with open(filesystem_path(path), encoding="utf-8") as source:
                crop = json.load(source)
        else:
            feature = _slide_feature(path)
            props = feature["properties"]
            if "fullres_crop_xywh" in props:
                crop = props["fullres_crop_xywh"]
            else:
                _, start, extent = _polygon_geometry(path, feature)
                crop = [int(v) for v in (*start, *extent)]
        if not isinstance(crop, list) or len(crop) != 4 or any(type(v) is not int or v < 0 for v in crop):
            return None
        x, y, w, h = crop
        return (x, y, w, h) if (h, w) == tuple(shape) and w > 0 and h > 0 else None
    except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError):
        return None


def _crop_vertices(path, size):
    """Map the saved polygon into the exact bounding crop used by the exporter."""
    import numpy as np

    try:
        vertices, start, extent = _polygon_geometry(path, _slide_feature(path))
        return (vertices - start) * np.asarray(size) / extent
    except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError):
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


def slide_review_ids(labels, path):
    """Select whole cells by actual pixel contact, including polygon edges."""
    import numpy as np
    import tifffile
    from skimage.measure import points_in_poly

    height, width = labels.shape
    inside = set()
    if str(path).lower().endswith(FULLRES_MASK_SUFFIXES) or Path(path).name == DRAWN_MASK_NAME:
        # Native exports are compressed strips. Decode one at a time so a
        # large slide does not need another full-image mask in memory.
        with tifffile.TiffFile(filesystem_path(path)) as tif:
            if tif.series[0].shape != labels.shape:
                raise ValueError(f"Full-resolution slide ROI {tif.series[0].shape} "
                                 f"does not match crop {labels.shape}.")
            nonempty = False
            for pixels, (_, _, y, x, _), _ in tif.pages[0].segments(maxworkers=1):
                if pixels is None:
                    raise ValueError("The slide ROI has an unreadable strip.")
                region = pixels[0, :, :, 0]
                strip = labels[y:y + region.shape[0], x:x + region.shape[1]]
                # TIFF edge tiles may be padded beyond the image dimensions.
                region = region[:strip.shape[0], :strip.shape[1]] > 0
                if region.any():
                    nonempty = True
                    inside.update(np.unique(strip[region & (strip > 0)]).tolist())
            if not nonempty:
                raise ValueError("The saved slide ROI mask is empty.")
        return inside

    vertices = _crop_vertices(path, (width, height))
    if vertices is None:
        region, _ = slide_crop_mask(path, labels.shape)
        if not region.any():
            raise ValueError("The saved slide ROI mask is empty.")

    # A whole-slide polygon can contain hundreds of millions of pixels. Only
    # test labeled pixels and bound the temporary coordinate arrays by strip.
    rows = max(1, 1_000_000 // width)
    for start in range(0, height, rows):
        strip = labels[start:start + rows]
        y, x = np.nonzero(strip)
        if not len(x):
            continue
        if vertices is None:
            keep = region[start + y, x]
        else:
            keep = points_in_poly(np.column_stack((x, start + y)), vertices)
        inside.update(np.unique(strip[y[keep], x[keep]]).tolist())
    return inside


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

    if str(path).lower().endswith(FULLRES_MASK_SUFFIXES) or Path(path).name == DRAWN_MASK_NAME:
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


def overlay_slide_outline(image, path, *, cache=None):
    if not path:
        return image
    key = (path, image.size)
    if cache is not None and key in cache:
        outline = cache[key]
    else:
        outline = slide_outline(path, image.size)
        if cache is not None:
            cache[key] = outline
    if outline is None:
        return image
    image = image.convert("RGB")
    image.paste((56, 228, 237), mask=Image.fromarray(outline))
    return image
