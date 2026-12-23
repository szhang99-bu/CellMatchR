"""Train StarDist in the current environment or its isolated prediction runtime."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import tifffile

if __package__:
    from . import stardist_runtime as runtime
    from .file_paths import filesystem_path, read_tiff, write_json_atomically
    from .training_history import save_history
else:
    # The isolated interpreter has StarDist and TensorFlow, without CellMatchR.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import stardist_runtime as runtime
    from file_paths import filesystem_path, read_tiff, write_json_atomically
    from training_history import save_history


def train_stardist(train_pairs, val_pairs, output, epochs, base_model, advanced):
    try:
        from stardist.models import StarDist2D
    except (ImportError, OSError):
        pass
    else:
        return _train(StarDist2D, train_pairs, val_pairs, output, epochs, base_model, advanced)

    python = runtime._runtime()
    request = [train_pairs, val_pairs, output, epochs, base_model, advanced]
    with subprocess.Popen([str(python), "-I", "-u", str(Path(__file__).resolve())],
                          stdin=subprocess.PIPE, env=runtime._worker_environment()) as child:
        child.stdin.write((json.dumps(request, default=str) + "\n").encode("utf-8"))
        child.stdin.flush()
        # Keep the pipe open so even a forcibly terminated parent stops training.
        code = child.wait()
    if code:
        raise RuntimeError(f"StarDist training exited with code {code}. Check the log above.")
    return str(output / "cellmatchr_stardist")


def _watch_parent():
    fd = sys.stdin.fileno()
    if os.name == "nt":
        # A blocking Windows pipe read can stall StarDist's imports when
        # another thread checks stdin. Poll for a broken pipe without reading.
        import _winapi
        import msvcrt
        import time

        pipe = msvcrt.get_osfhandle(fd)
        while True:
            try:
                _winapi.PeekNamedPipe(pipe, 0)
            except OSError:
                os._exit(1)
            time.sleep(0.25)
    elif not os.read(fd, 1):
        os._exit(1)


def _stardist_labels(path, patch_size, region):
    """Keep slide-wide IDs distinct when StarDist casts its ray targets to uint16."""
    try:
        labels = tifffile.memmap(filesystem_path(path), mode="r")
    except ValueError:
        labels = read_tiff(path)
    limit = np.iinfo(np.uint16).max
    ids = None
    if labels.max() > limit:
        ids = np.unique(labels)
        ids = ids[ids > 0]
        if len(ids) > limit:
            raise ValueError("StarDist supports at most 65,535 objects per tile. "
                             "Use a smaller project tile size.")
    elif labels.shape == patch_size:
        return labels

    # Only staged tiles need new IDs. Preserve zero for background and padding.
    prepared = tifffile.memmap(filesystem_path(str(path) + ".padded.tif"),
                               shape=patch_size, dtype=np.uint16)
    if ids is None:
        prepared[region] = labels
    else:
        foreground = labels > 0
        prepared[region][foreground] = np.searchsorted(ids, labels[foreground]) + 1
    return prepared


def _train(StarDist2D, train_pairs, val_pairs, output, epochs, base_model, advanced):
    seed = os.environ.get("CELLMATCHR_TRAINING_SEED")
    if seed:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(int(seed))
    if base_model and Path(base_model).is_dir():
        source = Path(base_model)
        pretrained = StarDist2D(None, name=source.name, basedir=str(source.parent))
    elif not base_model or base_model == runtime.BUILTIN_MODEL:
        # Match prediction's Windows-safe loader for the built-in checkpoint.
        pretrained = runtime._load_stardist(StarDist2D, "")
    else:
        pretrained = StarDist2D.from_pretrained(base_model)
    settings = advanced or {}
    config = copy.deepcopy(pretrained.config)
    if "learning_rate" in settings:
        config.train_learning_rate = settings["learning_rate"]
    unique_pairs = list(dict.fromkeys(train_pairs + val_pairs))
    shapes = {}
    for image, _ in unique_pairs:
        with tifffile.TiffFile(filesystem_path(image)) as tif:
            shapes[image] = tif.series[0].shape
    # StarDist requires a single patch shape divisible by its network's strides.
    border = config.train_completion_crop if config.train_shape_completion else 0
    divisors = pretrained._axes_div_by("YX")
    largest_tile = (max(axis) for axis in zip(*shapes.values()))
    config.train_patch_size = tuple(
        ((size + divisor - 1) // divisor) * divisor + 2 * border
        for size, divisor in zip(largest_tile, divisors))
    config.train_batch_size = settings.get("batch_size", 1)
    patch_pixels = int(np.prod(config.train_patch_size))
    # StarDist assembles its entire loss-validation batch in memory at once.
    config.train_n_val_patches = min(len(val_pairs), max(1, (4 * 1024**2) // patch_pixels))
    prepared = {}
    for image, labels in unique_pairs:
        h, w = shapes[image]
        region = (slice(border, border + h), slice(border, border + w))
        normalized = tifffile.memmap(filesystem_path(image + ".float.tif"),
                                     shape=config.train_patch_size, dtype=np.float32)
        normalized[region] = read_tiff(image) / np.float32(255)
        prepared[image] = (normalized, _stardist_labels(labels, config.train_patch_size, region))
    x_train, y_train = zip(*(prepared[image] for image, _ in train_pairs))
    x_val, y_val = zip(*(prepared[image] for image, _ in val_pairs))
    if "loss" in settings:
        config.train_dist_loss = settings["loss"]
    # StarDist writes config.json at construction, before train() overrides.
    config.train_epochs = epochs
    config.train_steps_per_epoch = max(1, math.ceil(len(x_train) / config.train_batch_size))
    trained = StarDist2D(config, name="cellmatchr_stardist",
                         basedir=str(output))
    trained.keras_model.set_weights(pretrained.keras_model.get_weights())
    history = trained.train(x_train, y_train, validation_data=(x_val, y_val),
                            epochs=epochs, steps_per_epoch=config.train_steps_per_epoch)
    if isinstance(getattr(history, "history", None), dict):
        save_history(output, history.history)
    destination = output / "cellmatchr_stardist"
    destination.mkdir(exist_ok=True)
    write_json_atomically(destination / "thresholds.json", {
        "prob": float(pretrained.thresholds.prob), "nms": float(pretrained.thresholds.nms)})
    return str(destination)


if __name__ == "__main__":
    train, val, output, epochs, base_model, advanced = json.loads(sys.stdin.buffer.readline())
    threading.Thread(target=_watch_parent, daemon=True).start()
    from stardist.models import StarDist2D

    _train(StarDist2D, list(map(tuple, train)), list(map(tuple, val)),
           Path(output), epochs, base_model, advanced)
