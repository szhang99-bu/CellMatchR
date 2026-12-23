"""Saved segmentation settings and safe management of project run folders."""

from contextlib import contextmanager
import json
import os
import re
from uuid import uuid4

from .config import DEFAULT_CONFIG, MODEL_PROFILE_KEYS, SEGMENTATION_CHECKPOINT_KEYS, recorded_channel_models
from .file_paths import filesystem_path, write_json_atomically


SETTINGS_KEYS = tuple(dict.fromkeys((
    "input_type", "slide_signal_type", "seg_channels", "seg_backend",
    *(key for fields in MODEL_PROFILE_KEYS.values() for key in fields),
    "seg_per_channel_models_enabled", "seg_per_channel_models",
    "seg_min_object_size", "seg_max_object_size", "seg_max_ratio",
    "seg_raw_mean_min", "seg_raw_mean_max",
    "seg_per_channel_filters_enabled", "seg_per_channel_filters",
    "seg_tile_h", "seg_tile_w", "seg_halo_h", "seg_halo_w",
    "seg_test_run", "seg_skip_subdirs",
)))
FILTER_TYPES = {"min_size": int, "max_size": int, "max_ratio": float,
                "min_intensity": float, "max_intensity": float}


def _json_record(folder, filename):
    try:
        with open(filesystem_path(os.path.join(folder, filename)), encoding="utf-8") as source:
            data = json.load(source)
    except FileNotFoundError:
        return None
    if not isinstance(data, dict):
        raise ValueError(f"Invalid segmentation record: {filename}")
    return data


def run_progress(folder):
    return _json_record(folder, "_run_progress.json")


def _settings_filename(group):
    return ("_segmentation_settings.json" if group is None
            else f"_segmentation_settings_model_group_{group}.json")


def saved_run_settings(folder, group=None):
    record = _json_record(folder, _settings_filename(group))
    # Older v1 records only supported built-in micro-SAM2 models.
    if record and isinstance(record.get("settings"), dict):
        record["settings"].setdefault("seg_microsam2_model_path", "")
    if record is not None and (record.get("version") != 1
                               or not isinstance(record.get("settings"), dict)
                               or set(SETTINGS_KEYS) - record["settings"].keys()):
        raise ValueError("This run's saved segmentation settings could not be read.")
    return record


def _model_settings(profile):
    settings = {}
    for key, value in profile.items():
        default = DEFAULT_CONFIG[key]
        if isinstance(default, float):
            value = float(value)
        elif key.endswith("_path") and value:
            value = os.path.abspath(value)
        settings[key] = value
    return settings


def prediction_settings(config):
    settings = {key: config.get(key, DEFAULT_CONFIG[key]) for key in SETTINGS_KEYS}
    settings.update(_model_settings({key: settings[key] for fields in MODEL_PROFILE_KEYS.values()
                                    for key in fields if key != "seg_backend"}))
    settings["seg_channels"] = ",".join(part.strip() for part in str(settings["seg_channels"]).split(",")
                                        if part.strip())
    settings["seg_per_channel_models"] = {
        str(channel): _model_settings(profile)
        for channel, profile in recorded_channel_models(settings["seg_per_channel_models"]).items()
    }
    raw_filters = settings["seg_per_channel_filters"]
    if isinstance(raw_filters, str):
        raw_filters = json.loads(raw_filters or "{}")
    settings["seg_per_channel_filters"] = json.dumps(
        {str(channel): {key: FILTER_TYPES[key](value) for key, value in bounds.items()
                        if key in FILTER_TYPES} for channel, bounds in raw_filters.items()},
        sort_keys=True,
    )
    return settings


def _saved_source(input_folder, project):
    if project:
        try:
            relative = os.path.relpath(os.path.abspath(input_folder), os.path.abspath(project))
        except ValueError:  # Different drives on Windows.
            pass
        else:
            if relative != os.pardir and not relative.startswith(os.pardir + os.sep):
                return {"path": relative.replace(os.sep, "/"), "relative": True}
    return {"path": os.path.abspath(input_folder), "relative": False}


def check_run_settings(folder, settings, *, resume, allow_legacy=False, group=None):
    record = saved_run_settings(folder, group)
    if record is None:
        if resume and not allow_legacy:
            raise ValueError("This older run has no complete settings record. Check its original "
                             "settings and confirm before resuming (--confirm-legacy-settings).")
        return
    if not resume:
        raise ValueError("This folder already has saved segmentation settings. Continue it or choose a new folder.")
    different = [key.removeprefix("seg_").replace("_", " ") for key in SETTINGS_KEYS
                 if record["settings"][key] != settings[key]]
    if different:
        raise ValueError("Saved segmentation settings differ (" + ", ".join(different) +
                         "). Restore this run's settings or start a new run.")


def save_run_settings(folder, settings, input_folder, project, *, resume, group=None):
    record = saved_run_settings(folder, group)
    if record is not None:
        return record
    parent = saved_run_settings(folder) if group is not None else None
    # All model passes inherit the run's generation behavior, even if a
    # later pass had not started when an older run was interrupted.
    per_channel_minimum = (parent.get("microsam_per_channel_min_size", False)
                           if parent is not None else not resume)
    os.makedirs(filesystem_path(folder), exist_ok=True)
    record = {
        "version": 1, "settings": settings, "source": _saved_source(input_folder, project),
        "legacy_confirmed": resume,
        "microsam_per_channel_min_size": per_channel_minimum,
    }
    write_json_atomically(os.path.join(folder, _settings_filename(group)), record)
    return record


def legacy_model_settings(identity):
    """Restore only model and channel settings known from an older run."""
    if not identity:
        return {}
    settings = {"seg_channels": ",".join(map(str, identity["channels"])),
                "slide_signal_type": "fluorescence"}
    backend = identity["backend"]
    if backend == "per_channel":
        return {**settings, "seg_per_channel_models_enabled": True,
                "seg_per_channel_models": identity["channel_models"]}
    settings.update(seg_backend=backend, seg_per_channel_models_enabled=False)
    if identity.get("slide_signal_type") == "brightfield":
        settings.update(input_type="vsi", slide_signal_type="brightfield")
    prep_key = "seg_microsam2_preprocess_mode" if backend == "microsam2" else "seg_preprocess_mode"
    settings[prep_key] = identity["preprocess"]
    if backend == "microsam2" and settings[prep_key] in ("native_rgb", "native_channel"):
        settings[prep_key] = "native"
    model_key = {"microsam": "seg_model_type", "microsam2": "seg_microsam2_model",
                 "cellpose": "seg_cellpose_variant"}.get(backend)
    path_key = SEGMENTATION_CHECKPOINT_KEYS.get(backend)
    if model_key:
        settings[model_key] = identity["model"]
    if path_key:
        settings[path_key] = identity.get("custom_model", "")
    return settings


def next_run_number(names):
    numbers = [int(match[1]) for name in names
               if (match := re.fullmatch(r"Segmentation_(\d+)(?:_.*)?", name))]
    return max([len(names), *numbers]) + 1


def numbered_run_name(number, suffix=""):
    suffix = "_".join(suffix.strip().split())
    if len(suffix) > 80 or (suffix and not re.fullmatch(r"[\w.-]+", suffix)) or suffix.endswith("."):
        raise ValueError("Use up to 80 letters, numbers, dots, hyphens, underscores, or spaces. "
                         "The name must end with a letter, number, hyphen, or underscore.")
    name = "Segmentation" if number == 1 else f"Segmentation_{number}"
    return f"{name}_{suffix}" if suffix else name


def run_display_name(name):
    if name == "Segmentation":
        return "Segmentation #1"
    match = re.fullmatch(r"Segmentation_(\d+)(?:_(.+))?", name)
    if not match:
        return name
    suffix = f" · {match[2]}" if match[2] else ""
    return f"Segmentation #{match[1]}{suffix}"


@contextmanager
def segmentation_run_lock(folder, group=None):
    from filelock import FileLock, Timeout

    # Keep the lock next to the run so archiving can move the whole folder
    # while holding the same lock used by the segmentation worker.
    suffix = "" if group is None else f".group-{group}"
    path = filesystem_path(f"{os.path.realpath(folder)}{suffix}.lock")
    project, name = os.path.split(path)
    lock = FileLock(os.path.join(project, "." + name), timeout=0)
    try:
        lock.acquire()
    except Timeout as error:
        raise ValueError("This segmentation run is already in use.") from error
    try:
        yield
    finally:
        lock.release()


def archive_unfinished_run(project, name, expected_progress, *, trash=True):
    """Move an explicitly selected run aside while retaining its files."""
    if not re.fullmatch(r"Segmentation(?:_[^/\\]+)?", name):
        raise ValueError("Choose a segmentation run inside this project.")
    folder = os.path.join(project, name)
    if os.path.islink(folder):
        raise ValueError("This run is linked. Move it from its original location.")
    with segmentation_run_lock(folder):
        return _move_unfinished_run(project, folder, name, expected_progress, trash)


def _move_unfinished_run(project, folder, name, expected_progress, trash):
    if (os.path.islink(folder) or os.path.dirname(os.path.realpath(folder)) != os.path.realpath(project)
            or expected_progress.get("finished") is not False
            or run_progress(folder) != expected_progress):
        raise ValueError("The unfinished run changed. Reopen Step 3 and check its status before removing it.")
    if trash:
        try:
            from send2trash import send2trash
            send2trash(folder)
        except (ImportError, OSError):
            # A network share may not provide a system Trash. Move within
            # the project instead so the run can still be recovered.
            pass
        else:
            return f"{name} moved to the system Trash."
    archive = os.path.join(project, "Archived Segmentation Runs")
    if os.path.islink(archive):
        raise ValueError("The archive folder points outside the project.")
    os.makedirs(filesystem_path(archive), exist_ok=True)
    target = os.path.join(archive, name)
    if os.path.lexists(filesystem_path(target)):
        target += f"_{uuid4().hex[:8]}"
    os.rename(filesystem_path(folder), filesystem_path(target))
    return target
