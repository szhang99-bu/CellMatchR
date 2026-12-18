"""Resolve ROI mask names consistently in the launcher and analysis script."""

import os
import re
import unicodedata

if __package__:
    from .file_paths import filesystem_path, is_appledouble_sidecar
else:
    from file_paths import filesystem_path, is_appledouble_sidecar


FULLRES_MASK_SUFFIXES = ("_mask_fullres.tif", "_mask_fullres.tiff")
OVERVIEW_MASK_SUFFIXES = ("_mask_overview.tif", "_mask_overview.tiff")
SLIDE_MASK_SUFFIXES = FULLRES_MASK_SUFFIXES + OVERVIEW_MASK_SUFFIXES


def normalize_name_for_matching(name):
    name = unicodedata.normalize("NFC", os.path.basename(name)).casefold()
    # Sample names can contain meaningful dots. Strip only known extensions.
    name = re.sub(r"\.(roi|zip|tif|tiff|czi|lif|nd2|oib|oif|png)$", "", name)
    name = re.sub(r"_predict_original_ch\d+(?:_.*)?$", "", name)
    # Keep the existing meaning of "_mask_FULLRES" on unrelated external images.
    if name.endswith("_mask_fullres") and re.search(r"_slice\d+_roi\d+_", name):
        name = name.removesuffix("_mask_fullres")
    else:
        name = re.sub(r"(?:_mask_overview|_vertices_overview_yx|_overview|_split_ch\d+)$", "", name)
    name = re.sub(r"(^|_)fullres(?=_|$)", "_", name)
    return re.sub(r"_+", "_", name).strip("_")


def roi_mask_files(folder):
    if not folder or not os.path.isdir(filesystem_path(folder)):
        return []
    with os.scandir(filesystem_path(folder)) as entries:
        masks = sorted(entry.path for entry in entries if not is_appledouble_sidecar(entry.name)
                       and entry.is_file()
                       and entry.name.lower().endswith((".tif", ".tiff", ".roi")))
    # A hand-drawn export also keeps its overview for older readers. Only hide
    # the paired preview, never a possible match from a different slide or run.
    if os.path.basename(os.path.normpath(folder)) == "DONOTDELETE-MASK_FOR_VSI":
        native = {path.rsplit("_mask_", 1)[0] for path in masks
                  if path.endswith(FULLRES_MASK_SUFFIXES)}
        masks = [path for path in masks if not (
            path.endswith(OVERVIEW_MASK_SUFFIXES) and path.rsplit("_mask_", 1)[0] in native)]
    return masks


def roi_match_candidates(sample, mask_files):
    """Return the automatic match or a list of choices needing confirmation."""
    name = normalize_name_for_matching(sample)
    if not name:
        return None, []
    named = [(path, normalize_name_for_matching(path)) for path in mask_files]
    exact = [path for path, key in named if key == name]
    if exact:
        return (exact[0], []) if len(exact) == 1 else (None, exact)

    # Older manual masks may have a prefix or suffix. Offer token-aligned
    # candidates for review, so e.g. Mouse10 cannot be used for Mouse1.
    def contains(outer, inner):
        return bool(inner and re.search(
            rf"(?<![^\W_]){re.escape(inner)}(?![^\W_])", outer))

    return None, [path for path, key in named if contains(key, name) or contains(name, key)]


def roi_choice_context(run, folder):
    return [os.path.normcase(os.path.realpath(path)) for path in (run, folder)]


def roi_mask_plane(shape, axes):
    """Select the same 2D plane for metadata checks and pixel loading."""
    if len(shape) == 2:
        return (slice(None), slice(None))
    if len(shape) == 3:
        if axes[-2:] == "YX":
            return (0, slice(None), slice(None))
        if axes[:2] == "YX":
            return (slice(None), slice(None), 0)
        if shape[0] <= shape[-1]:
            return (0, slice(None), slice(None))
        return (slice(None), slice(None), 0)
    raise ValueError("The TIFF ROI mask must contain a two-dimensional image.")


def roi_mask_shape(path):
    if os.path.splitext(path)[1].lower() == ".roi":
        return None
    import tifffile
    with tifffile.TiffFile(filesystem_path(path)) as source:
        series = source.series[0]
        plane = roi_mask_plane(series.shape, series.axes)
        return tuple(size for size, index in zip(series.shape, plane) if isinstance(index, slice))


def roi_preview_alignment(path, mask_shape, image_shape):
    if mask_shape is None or mask_shape == tuple(image_shape):
        return "pixel"
    if (os.path.basename(os.path.dirname(path)) == "DONOTDELETE-MASK_FOR_VSI"
            and re.search(r"_slice\d+_roi\d+.*_mask_overview\.tiff?$", path, re.IGNORECASE)):
        return "overview"
    return "fit_image"


def roi_choice_record(mask_path, image_path, shape, alignment):
    def stamp(path):
        info = os.stat(filesystem_path(path))
        return [info.st_size, info.st_mtime_ns]
    return {"path": os.path.abspath(mask_path), "alignment": alignment,
            "shape": list(shape), "mask_stamp": stamp(mask_path), "image_stamp": stamp(image_path)}


def saved_roi_alignment(choice, mask_path, image_path, shape):
    """Only allow the reviewed transform for the same mask and image files."""
    if not isinstance(choice, dict):
        return None
    alignment = choice.get("alignment")
    if alignment not in ("pixel", "fit_image", "overview"):
        return None
    try:
        if choice == roi_choice_record(mask_path, image_path, shape, alignment):
            return alignment
    except OSError:
        pass
    return None


def chosen_roi_path(choice):
    if not isinstance(choice, dict):
        return None
    path = choice.get("path")
    if (isinstance(path, str) and os.path.isabs(path)
            and os.path.splitext(path)[1].lower() in (".tif", ".tiff", ".roi")):
        return path
    return None
