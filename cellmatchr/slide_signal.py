"""Distinguish one brightfield measurement from its RGB display components."""

import json
import os
import stat
from pathlib import Path

if __package__:
    from .file_paths import filesystem_path
else:
    from file_paths import filesystem_path


def is_brightfield(settings):
    return (settings.get("input_type") == "vsi"
            and settings.get("slide_signal_type") == "brightfield")


def read_run_progress(run):
    if run:
        progress = os.path.join(run, "_run_progress.json")
        try:
            with open(filesystem_path(progress), encoding="utf-8") as source:
                record = json.load(source)
            if isinstance(record, dict):
                return record
        except (OSError, ValueError, TypeError):
            pass
    return {}


def run_is_brightfield(run, settings=None):
    return _record_is_brightfield(read_run_progress(run), settings)


def _record_is_brightfield(record, settings):
    identity = record.get("run_identity")
    if isinstance(identity, dict) and identity:
        return identity.get("slide_signal_type") == "brightfield"
    return is_brightfield(settings or {})


def preview_is_brightfield(record, settings):
    """Recognize older brightfield previews without overriding explicit fluorescence."""
    identity = record.get("run_identity")
    return _record_is_brightfield(record, settings) or (
        isinstance(identity, dict) and identity.get("slide_signal_type") is None
        and identity.get("preprocess") == "brightfield_invert")


def brightfield_source(sample, project, input_folder, sources):
    """Find the recorded color TIFF, or a unique exact filename for older runs."""
    converter = sources.get("converter_run")
    if converter == "":
        return None
    if isinstance(converter, str) and converter:
        if Path(converter).name != converter or not (
                converter == "VSI_Converted_TIFF" or converter.startswith("VSI_Converted_TIFF_")):
            return None
        folder = project / converter
        roots = [folder / "exports", folder]
    else:
        roots = [Path(input_folder).expanduser()] if input_folder else []
        if "samples" not in sources:
            for folder in project.glob("VSI_Converted_TIFF*"):
                roots.extend((folder / "exports", folder))

    size = None
    if "samples" in sources:
        samples = sources.get("samples")
        if not isinstance(samples, list):
            return None
        records = [item for item in samples
                   if isinstance(item, dict) and item.get("sample_name") == sample]
        if len(records) != 1 or records[0].get("scene_index") is not None:
            return None
        relative = records[0].get("path")
        if not isinstance(relative, str) or not relative:
            return None
        path = Path(relative)
        if path.anchor or ".." in path.parts or path.suffix.lower() not in (".tif", ".tiff"):
            return None
        names = [path]
        files = sources.get("files")
        if isinstance(files, list):
            size = next((item.get("size_bytes") for item in files
                         if isinstance(item, dict) and item.get("path") == relative), None)
    else:
        names = [Path(f"{sample}{ext}") for ext in (".tif", ".tiff", ".TIF", ".TIFF")]

    matches = {}
    for root in roots:
        for name in names:
            try:
                candidate = Path(filesystem_path(root / name))
                info = candidate.stat()
                if stat.S_ISREG(info.st_mode) and (size is None or info.st_size == size):
                    path = candidate.resolve()
                    identity = (info.st_dev, info.st_ino) if info.st_ino else path
                    matches.setdefault(identity, path)
            except OSError:
                continue
    return next(iter(matches.values())) if len(matches) == 1 else None
