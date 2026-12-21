"""Background image previews for the retraining library and Analysis."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import tifffile
from PIL import Image

from .slide_roi_preview import overlay_slide_outline, slide_roi_for_sample
from .slide_signal import brightfield_source, preview_is_brightfield, read_run_progress, run_is_brightfield


CHANNEL_COLORS = {
    "blue": (0.33, 0.56, 1.0),
    "green": (0.22, 1.0, 0.40),
    "red": (1.0, 0.31, 0.36),
    "purple": (0.80, 0.42, 1.0),
    "cyan": (0.22, 0.95, 1.0),
    "yellow": (1.0, 0.85, 0.30),
}
DEFAULT_COLORS = ("blue", "green", "red", "purple", "cyan", "yellow")


def gallery_manifest(sources, present=(), *, limit_to_roi=True):
    """List previews using saved review markers, before full training checks."""
    from .retraining import _review_complete, example_id
    from .roi_editor import _find_mask
    from .roi_review import roi_review_complete
    from .validation_state import get_change_state, get_validation_tsv_path

    seen = set(present)
    items = []
    for source in sources:
        project = Path(source["project"]).expanduser().resolve()
        run = source["seg_run"]
        channel = int(source["channel"])
        title = source.get("name") or project.name
        folder = project / run
        if Path(run).name != run or not run.startswith("Segmentation") or folder.is_symlink():
            raise ValueError(f"Invalid training run: {run}")
        for sample in sorted(folder.iterdir()):
            if not sample.is_dir() or sample.name.startswith((".", "DEBUG")):
                continue
            key = example_id(str(project), run, channel, sample.name)
            if key in seen or not any(path.suffix.lower() in (".tif", ".tiff") and path.is_file()
                                      for path in sample.iterdir()):
                continue
            seen.add(key)
            mask = _find_mask(str(sample), channel)
            whole = (
                mask is not None and _review_complete(sample, channel)
                and get_change_state(str(sample), channel, mask, verify_hash=False)["status"]
                in ("current", "legacy")
                and get_validation_tsv_path(str(sample), channel) is not None
            )
            roi_only = mask is not None and not whole and roi_review_complete(sample, channel, mask)
            verified = whole or (limit_to_roi and roi_only)
            items.append({
                "key": key, "sample": sample.name, "project": str(project),
                "roi_only": roi_only,
                "project_name": title, "seg_run": run, "channel": channel,
                "folder": str(sample), "label_counts": {}, "mask": mask, "verified": verified,
                "final_count": 0, "original_count": 0, "incorrect_count": 0,
            })
    return items


def unavailable_gallery_samples(sources, examples, skipped, *, limit_to_roi=True):
    """Show every segmented sample while keeping training eligibility separate."""
    unavailable = gallery_manifest(sources, (item["key"] for item in examples), limit_to_roi=limit_to_roi)
    reasons = {note.rpartition(": ")[0]: note.rpartition(": ")[2] for note in skipped}
    for item in unavailable:
        prefix = (f"{item['project_name']} / {item['seg_run']} / ch{item['channel']}: "
                  f"{item['sample']}")
        reason = reasons.get(prefix, "No reviewed mask is available for this channel.")
        item["unavailable"] = reason
        if "no saved label" in reason or "mask changes need review" in reason:
            item["verified"] = False
    return unavailable


def project_preview_settings(project: str, active_project: str = "",
                             active_config: dict | None = None, *,
                             run: str = "") -> tuple[dict[int, str], bool]:
    """Use each source project's own visible colors and brightfield choice."""
    if (active_project and
            os.path.normcase(os.path.realpath(project)) ==
            os.path.normcase(os.path.realpath(active_project))):
        settings = active_config or {}
    else:
        try:
            with (Path(project) / "cellmatchr_project.json").open(encoding="utf-8") as source:
                settings = json.load(source)
        except (OSError, ValueError, TypeError):
            settings = {}
    if not isinstance(settings, dict):
        settings = {}
    raw_colors = settings.get("val_channel_colors", "")
    names = raw_colors.split(",") if isinstance(raw_colors, str) else raw_colors
    colors = {index: name.strip() for index, name in enumerate(names)
              if isinstance(name, str) and name.strip()} if isinstance(names, (list, tuple)) else {}
    brightfield = run_is_brightfield(os.path.join(project, run) if run else "", settings)
    return colors, brightfield


def _channel_number(path: Path) -> int:
    match = re.search(r"_split_ch(\d+)\.tif{1,2}$", path.name, re.IGNORECASE)
    return int(match.group(1)) if match else -1


def _small_array(path: Path, max_side: int) -> np.ndarray:
    """Read a sparse grid from a TIFF, avoiding full allocation when possible."""
    with tifffile.TiffFile(str(path)) as tif:
        shape = tif.series[0].shape
        if len(shape) != 2:
            raise ValueError(f"Expected a split 2D channel: {path}")
        stride = max(1, int(np.ceil(max(shape) / max_side)))
        try:
            array = tifffile.memmap(str(path), mode="r")
            return np.asarray(array[::stride, ::stride])
        except (OSError, ValueError, TypeError):
            pass
        try:
            import zarr
            store = tif.series[0].aszarr()
            try:
                array = zarr.open(store, mode="r")
                return np.asarray(array[::stride, ::stride])
            finally:
                store.close()
        except (ImportError, OSError, ValueError, TypeError, AttributeError):
            expanded_bytes = int(np.prod(shape)) * np.dtype(tif.series[0].dtype).itemsize
            if expanded_bytes > 256 * 1024 * 1024:
                raise ValueError("This compressed image needs more than 256 MB to decode for preview.")
            return np.asarray(tif.asarray()[::stride, ::stride])


def _brightfield_color(folder, split, record, settings):
    """Use a verified original TIFF only for display. The saved split holds intensities."""
    from .file_paths import filesystem_path
    from .slide_tiff import read_slide_preview

    sources = record.get("input_sources", {})
    if not isinstance(sources, dict):
        return None
    try:
        source = brightfield_source(folder.name, folder.parent.parent,
                                    settings.get("input_root_folder"), sources)
        if source:
            with tifffile.TiffFile(filesystem_path(split)) as tif:
                shape = tif.series[0].shape
            pixels = read_slide_preview(source, brightfield=True, expected_shape=shape)
            if pixels.ndim == 3:
                return Image.fromarray(pixels)
    except (OSError, ValueError, TypeError, IndexError, ImportError, RuntimeError):
        # Moved projects may retain only their measurement TIFFs.
        pass
    return None


def split_previews(files, cancelled, *, size=None, sample=None, primary=True, settings=None):
    """Read saved channels in ID order and resize them before returning them to Tk."""
    from .file_paths import filesystem_path
    from .slide_roi_preview import DRAWN_MASK_NAME, is_drawn_slide_crop

    outline = None
    outline_cache = {}
    brightfield = False
    if sample and not cancelled():
        folder = Path(sample)
        if primary and 0 in files:
            record = read_run_progress(folder.parent)
            brightfield = preview_is_brightfield(record, settings)
            if brightfield:
                files = {0: files[0]}
        if primary and is_drawn_slide_crop(folder.name):
            outline = slide_roi_for_sample(folder.name, run=folder.parent)
        elif not primary:
            imported = folder / DRAWN_MASK_NAME
            if imported.is_file():
                outline = imported

    for channel, path in sorted(files.items()):
        if cancelled():
            return
        if path is None:
            yield channel, None, "Multiple images found for this channel."
            continue
        try:
            image = _brightfield_color(folder, path, record, settings or {}) if brightfield else None
            message = ""
            if image is None:
                if brightfield:
                    message = "Original colour unavailable. Showing the grayscale measurement channel."
                pixels = _small_array(Path(filesystem_path(path)), 1200).astype(np.float32)
                if cancelled():
                    return
                finite = pixels[np.isfinite(pixels)]
                if not finite.size:
                    raise ValueError("No finite pixels.")
                lo, hi = np.percentile(finite, (1, 99.5))
                if hi <= lo:
                    lo, hi = finite.min(), finite.max()
                if hi <= lo:
                    yield channel, None, f"Uniform image (value {lo:g})"
                    continue
                scaled = np.clip((pixels - lo) / (hi - lo), 0, 1)
                image = Image.fromarray(np.uint8(np.nan_to_num(scaled) * 255))
            if cancelled():
                return
            if size:
                image.thumbnail(size, Image.Resampling.LANCZOS)
            if outline:
                image = overlay_slide_outline(image, outline, cache=outline_cache)
        except Exception as exc:
            yield channel, None, f"Preview unavailable\n{exc}"
        else:
            yield channel, image, message


def composite_preview(sample_dir: str, size: tuple[int, int] = (340, 230),
                      color_names: dict[int, str] | None = None,
                      brightfield: bool = False, roi_path=None) -> Image.Image:
    """Overlay all split channels with their display colors, without masks."""
    paths = sorted((path for path in Path(sample_dir).iterdir()
                    if not path.name.startswith(".") and _channel_number(path) >= 0),
                   key=_channel_number)
    if not paths:
        raise FileNotFoundError(f"No split channels in {sample_dir}")
    channels = []
    max_side = max(size) * 2
    for path in paths:
        image = _small_array(path, max_side)
        lo, hi = np.percentile(image, (1, 99.7))
        scaled = np.clip((image.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)
        channels.append((_channel_number(path), scaled))
    h = min(item.shape[0] for _, item in channels)
    w = min(item.shape[1] for _, item in channels)
    if brightfield and len(channels) == 1:
        gray = np.uint8(channels[0][1][:h, :w] * 255)
        preview = Image.fromarray(gray).convert("RGB")
        preview.thumbnail(size, Image.Resampling.LANCZOS)
        return overlay_slide_outline(preview, roi_path)
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    for position, (number, image) in enumerate(channels):
        name = (color_names or {}).get(number, DEFAULT_COLORS[position % len(DEFAULT_COLORS)])
        rgb += image[:h, :w, None] * CHANNEL_COLORS.get(name.lower(), CHANNEL_COLORS["blue"])
    rgb = np.uint8(np.clip(rgb, 0, 1) * 255)
    preview = Image.fromarray(rgb, "RGB")
    preview.thumbnail(size, Image.Resampling.LANCZOS)
    return overlay_slide_outline(preview, roi_path)


PAGE_SIZE = 8


class GalleryJob:
    """Run one replaceable read task. Only the Tk thread touches widgets."""

    def __init__(self, owner):
        self.root = owner.winfo_toplevel()
        self._stop = None
        owner.bind("<Destroy>", self.cancel, add="+")

    def cancel(self, _event=None):
        if self._stop is not None:
            self._stop.set()

    def start(self, load, receive, failed):
        """Stream results from load(cancelled) and discard superseded work."""
        from queue import Empty, SimpleQueue
        from threading import Event, Thread

        self.cancel()
        self._stop = stop = Event()
        results = SimpleQueue()

        def worker():
            try:
                for value in load(stop.is_set):
                    if stop.is_set():
                        return
                    results.put(("item", value))
            except Exception as exc:
                results.put(("error", str(exc)))
            finally:
                results.put(("done", None))

        def poll():
            if stop.is_set():
                return
            try:
                kind, value = results.get_nowait()
            except Empty:
                self.root.after(40, poll)
                return
            if kind == "item":
                receive(value)
                self.root.after(5, poll)
            elif kind == "error":
                failed(value)

        Thread(target=worker, daemon=True).start()
        self.root.after(20, poll)


def scan_library(sources, limit_to_roi):
    """Return only gallery metadata. Training rechecks the original masks and IDs."""
    from .retraining import collect_source_examples

    examples, skipped, unfinished = collect_source_examples(
        sources, with_review_status=True, limit_training_to_roi=limit_to_roi)
    unavailable = unavailable_gallery_samples(sources, examples, skipped, limit_to_roi=limit_to_roi)
    for item in examples:
        item["folder"] = os.path.dirname(item["mask"])
        item["can_reserve_patch"] = bool(item["rejected_ids"] or
                                         (item["erased_prediction_ids"] and item["prediction_baseline"]))
        item["label_counts"] = {word: len(ids) for word, ids in item.pop("label_ids").items()}
        for key in ("accepted_ids", "validated_ids", "rejected_ids", "manual_added_ids", "erased_prediction_ids"):
            del item[key]
        item["verified"] = item["review_level"] == "cell_labels"
    return examples, unavailable, skipped, unfinished


def read_library(sources, limit_to_roi, cancelled):
    """Isolate CPU-heavy full-resolution polygon and mask checks from Tk."""
    import subprocess
    import sys

    yield "listing", gallery_manifest(sources, limit_to_roi=limit_to_roi)
    if cancelled():
        return
    request = json.dumps([sources, limit_to_roi]).encode("ascii")
    with subprocess.Popen(
        [sys.executable, "-m", "cellmatchr.training_gallery"],
        cwd=Path(__file__).resolve().parents[1],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    ) as process:
        while True:
            try:
                output, errors = process.communicate(request, timeout=0.25)
                break
            except subprocess.TimeoutExpired:
                request = None
                if cancelled():
                    process.terminate()
                    process.communicate()
                    return
        if process.returncode:
            message = errors.decode("utf-8", errors="replace").strip()
            raise RuntimeError(message.splitlines()[-1] if message else "Training image check failed.")
        yield "checked", json.loads(output)


def _review_overlay(image, item):
    """Trace reviewed objects on a thumbnail without copying the full label array."""
    from .retraining import _decisions
    from .validation_state import get_validation_tsv_path

    path = get_validation_tsv_path(item["folder"], item["channel"])
    if not path:
        raise ValueError("No saved review for this channel")
    labels = _small_array(Path(item["mask"]), 680)
    decisions = _decisions(path)
    keep = [key for key, value in decisions.items() if value and value != "ARTIFACT"]
    valid = np.isin(labels, keep)
    # Compare neighbouring labels so touching objects keep distinct outlines.
    interior = np.pad(labels, 1)
    edge = valid & ((labels != interior[:-2, 1:-1]) | (labels != interior[2:, 1:-1])
                    | (labels != interior[1:-1, :-2]) | (labels != interior[1:-1, 2:]))
    outline = Image.fromarray(edge.astype(np.uint8) * 255).resize(image.size, Image.Resampling.BOX)
    image.paste((71, 255, 153), mask=outline.point(lambda value: min(value * 2, 255)))


def page_previews(items, config, cancelled):
    """Read only this page, a single preview at a time."""
    settings = {}
    for item in items:
        if cancelled():
            return
        key = item["project"], item["seg_run"]
        try:
            if key not in settings:
                settings[key] = project_preview_settings(
                    item["project"], config.get("project_output_folder", ""), config,
                    run=item["seg_run"])
            colors, brightfield = settings[key]
            roi_path = slide_roi_for_sample(item["sample"], run=os.path.join(*key))
            image = composite_preview(item["folder"], color_names=colors,
                                      brightfield=brightfield, roi_path=roi_path)
            if item["verified"]:
                try:
                    _review_overlay(image, item)
                except (OSError, ValueError, TypeError, RuntimeError) as exc:
                    yield item["key"], image, f"Mask preview unavailable: {exc}"
                    continue
            else:
                # Dim even single-channel brightfield previews without changing source pixels.
                image = image.convert("L").point(lambda value: 36 + value * 0.55)
            yield item["key"], image, ""
        except (OSError, ValueError, ImportError, RuntimeError, TypeError, IndexError) as exc:
            yield item["key"], None, str(exc)


if __name__ == "__main__":
    import sys

    json.dump(scan_library(*json.load(sys.stdin)), sys.stdout)
