"""Whole-image repair of legacy manual additions on the native Bulk Review canvas."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid
from typing import NamedTuple
from zipfile import ZipFile

import numpy as np

if __package__:
    from .file_paths import read_tiff
    from .roi_editor import (BRUSH_COLOURS, RoiEditorApp, _logged_editor_ids,
                             _merge_additions, _prediction_baseline_path, _preserve_prediction_baseline,
                             _previous_editor_ids)
    from .validation_state import finalize_if_ready, repair_id_history, save_edited_mask
else:
    from file_paths import read_tiff
    from roi_editor import (BRUSH_COLOURS, RoiEditorApp, _logged_editor_ids,
                            _merge_additions, _prediction_baseline_path, _preserve_prediction_baseline,
                            _previous_editor_ids)
    from validation_state import finalize_if_ready, repair_id_history, save_edited_mask


GUIDE_COLOR = "#326bff"
PREDICTION_COLOR = "#00893c"
REPAIR_COLOR = "#ef892f"
UNKNOWN_COLOR = "#bdc4ce"


class _SavedObjects(NamedTuple):
    guides: set[int]
    predictions: set[int] | None
    repairs: set[int]
    other: set[int]


def _saved_objects(sample, channel, mask):
    present = set(map(int, np.unique(mask))) - {0}
    manual = _logged_editor_ids(sample["path"], channel, "additions")
    deleted = _logged_editor_ids(sample["path"], channel, "deletions")
    repaired, retired = repair_id_history(sample["path"], channel)
    live = present - deleted - retired
    repairs = live & repaired
    guides = (live & manual) - repairs
    predictions = None
    baseline = Path(_prediction_baseline_path(sample["mask"], channel))
    if baseline.is_file():
        prediction = read_tiff(baseline)
        if prediction.shape != mask.shape:
            raise ValueError("The preserved prediction and active mask have different dimensions.")
        baseline_ids = set(map(int, np.unique(prediction)))
        guides |= live - baseline_ids - repairs
        predictions = (live & baseline_ids) - guides - repairs
    other = present - guides - repairs - (predictions or set())
    return _SavedObjects(guides, predictions, repairs, other)


def original_additions(sample, channel, mask):
    return _saved_objects(sample, channel, mask).guides


def _has_original_additions(sample, channel):
    # Untouched fields have neither source of provenance. Avoid opening their
    # scanner TIFFs. For edited fields, verify IDs against the active mask.
    log = Path(sample["path"], f"_manual_additions_ch{channel}.tsv")
    baseline = Path(_prediction_baseline_path(sample["mask"], channel))
    if not log.is_file() and not baseline.is_file():
        return False
    try:
        return bool(original_additions(sample, channel, read_tiff(sample["mask"])))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not check saved additions in {sample['name']}: {exc}") from exc


def _guide_outline(mask, guide):
    """One-pixel inner edges, including contacts between distinct manual labels."""
    edge = guide.copy()
    center = mask[1:-1, 1:-1]
    interior = ((center == mask[:-2, 1:-1]) & (center == mask[2:, 1:-1]) &
                (center == mask[1:-1, :-2]) & (center == mask[1:-1, 2:]))
    edge[1:-1, 1:-1] &= ~interior
    return edge


def _overlay_preview(values, stride):
    """Pool instead of sampling so small objects and single-pixel edges survive."""
    if stride == 1:
        return values
    result = values[::stride, ::stride].copy()
    for y in range(stride):
        for x in range(stride):
            if y == x == 0:
                continue
            part = values[y::stride, x::stride]
            dest = result[:part.shape[0], :part.shape[1]]
            np.maximum(dest, part, out=dest)
    return result


def _manual_guide_levels(mask, guide):
    """Hollow original additions with a two-tone line only at shared pixel edges."""
    display = _guide_outline(mask, guide).astype(np.uint8)
    # Work in strips to bound scratch memory on stitched slides. The lower and
    # right neighbours include the next strip so its first row keeps the seam.
    for top in range(0, mask.shape[0], 256):
        bottom = min(top + 256, mask.shape[0])
        row = slice(top, bottom)
        above = slice(top, min(bottom, mask.shape[0] - 1))
        below = slice(top + 1, min(bottom + 1, mask.shape[0]))
        vertical = guide[row, :-1] & guide[row, 1:] & (mask[row, :-1] != mask[row, 1:])
        horizontal = guide[above] & guide[below] & (mask[above] != mask[below])
        # A dark pixel wins at junctions. Touching a corner alone shares no edge.
        np.maximum(display[row, 1:], vertical * np.uint8(2), out=display[row, 1:])
        np.maximum(display[below], horizontal * np.uint8(2), out=display[below])
        display[row, :-1][vertical] = 3
        display[above][horizontal] = 3
    levels = [display]
    while max(levels[-1].shape) > 512:
        levels.append(_overlay_preview(levels[-1], 2))
    return levels


def archive_originals(sample, channel, ids):
    # The TIFF remains inside a ZIP. No mask finder, trainer or reviewer reads
    # this directory. Copying the compressed source also preserves every pixel.
    folder = Path(sample["path"]) / ".roi_repair_archive"
    folder.mkdir(exist_ok=True)
    final = folder / f"channel-{channel}-{uuid.uuid4().hex}.zip"
    partial = final.with_suffix(".partial")
    try:
        with ZipFile(partial, "x", allowZip64=True) as archive:
            archive.write(sample["mask"], "mask-before-repair.tif")
            additions_log = Path(sample["path"], f"_manual_additions_ch{channel}.tsv")
            if additions_log.is_file():
                archive.write(additions_log, "manual-additions-before-repair.tsv")
            archive.writestr("original-ids.json", json.dumps({
                "image": sample["name"], "channel": channel,
                "source_mask": Path(sample["mask"]).name, "archived_roi_ids": sorted(ids),
            }, indent=2))
        os.replace(partial, final)
    finally:
        partial.unlink(missing_ok=True)
    return final


class AddedROIReview(RoiEditorApp):
    REGION_OUTLINE_RGBA = (116, 121, 134, 235)

    def __init__(self, run, channel, start_field=None):
        super().__init__(run, channel)
        self._start_field = start_field
        self._guide_layer = None

    def _load_sample(self, idx):
        limits = None
        if self._raw_lyr is not None:
            raw = self._raw_lyr
            limits = raw.contrast_limits_range, raw.contrast_limits, raw.gamma
        super()._load_sample(idx)
        if limits is not None:
            self._raw_lyr.contrast_limits_range, self._raw_lyr.contrast_limits, self._raw_lyr.gamma = limits
        self._show_guides()
        self.viewer.layers.selection.active = self._raw_lyr

    def _show_guides(self):
        from napari.utils.colormaps import DirectLabelColormap
        mask = self._active_mask
        groups = _saved_objects(self.samples[self.idx], self.channel, mask)
        self._groups = groups
        self._guide_ids = groups.guides
        guide = np.isin(mask, list(groups.guides))
        protected = (mask != 0) & ~guide
        self._add_lyr.existing_labels = protected
        # Priority 3 preserves tiny predictions even in a mixed overview pixel.
        classes = protected.astype(np.uint8)
        if groups.repairs:
            classes[np.isin(mask, list(groups.repairs))] = 2
        if groups.predictions:
            classes[np.isin(mask, list(groups.predictions))] = 3
        self._mask_lyr.name = "Protected saved objects"
        self._mask_lyr.data = _overlay_preview(classes, self._scale)
        self._mask_lyr.colormap = DirectLabelColormap(color_dict={
            None: "transparent", 1: UNKNOWN_COLOR, 2: REPAIR_COLOR, 3: PREDICTION_COLOR})
        if __package__:
            from .native_brush import NativeGridLabels
        else:
            from native_brush import NativeGridLabels
        levels = _manual_guide_levels(mask, guide)
        # Recreate on a field change: its native shape and number of pyramid
        # levels may differ. Restore the user's visibility and active tool.
        previous = self._guide_layer
        selected = self.viewer.layers.selection.active
        visible = previous is None or previous.visible
        if previous is not None:
            self.viewer.layers.remove(previous)
        self._guide_layer = NativeGridLabels.from_levels(
            levels, name="Manual additions (outlines)", opacity=0.95,
            visible=visible, colormap=DirectLabelColormap(color_dict={
                None: "transparent", 1: GUIDE_COLOR, 2: "#ffffff", 3: "#17121d"}))
        self._guide_layer.editable = False
        self.viewer.add_layer(self._guide_layer)
        self.viewer.layers.move(self.viewer.layers.index(self._guide_layer), self.viewer.layers.index(self._add_lyr))
        if selected is not previous and selected is not None:
            self.viewer.layers.selection.active = selected
        self._add_lyr.name = "New objects"
        self._add_lyr.colormap = DirectLabelColormap(color_dict={
            None: "yellow", 0: "transparent", **{key: colour for key, colour, _, _ in BRUSH_COLOURS}})
        if self._erase_lyr in self.viewer.layers:
            self.viewer.layers.remove(self._erase_lyr)

    def _save_batch(self, hide):
        sample = self.samples[self.idx]
        old = self._active_mask
        strokes = self._add_lyr.native
        if self._mask_stamp(sample["mask"]) != self._loaded_mask_stamp:
            raise RuntimeError("The mask changed in another window. Reopen this image.")
        if not hide and np.isin(old[strokes != 0], list(self._guide_ids)).any():
            raise ValueError("Some new strokes overlap original additions. To keep both active, move the strokes apart. To keep the full new shapes, choose Archive originals.")
        retire = self._guide_ids if hide else set()
        new, _, ids = _merge_additions(old, strokes, _previous_editor_ids(sample["path"], self.channel), retire)
        if not ids and not retire:
            return set(), None
        if not Path(_prediction_baseline_path(sample["mask"], self.channel)).is_file():
            repaired, _ = repair_id_history(sample["path"], self.channel)
            known = np.where(np.isin(old, list(self._guide_ids | repaired)), 0, old)
            _preserve_prediction_baseline(sample["mask"], self.channel, known_predictions=known)
            del known
        else:
            _preserve_prediction_baseline(sample["mask"], self.channel)
        active_log = Path(sample["path"], f"_manual_additions_ch{self.channel}.tsv")
        with tempfile.TemporaryDirectory(prefix=".repair_stage_", dir=sample["path"]) as temp:
            log = Path(temp, "additions.tsv")
            if active_log.is_file():
                with active_log.open(newline="", encoding="utf-8-sig") as source, log.open("w", newline="", encoding="utf-8") as out:
                    reader = csv.reader(source, delimiter="\t")
                    writer = csv.writer(out, delimiter="\t", lineterminator="\n")
                    header = next(reader, None)
                    if header:
                        column = header.index("label_id")
                        writer.writerow(header)
                        for row in reader:
                            if len(row) <= column or not row[column].strip().isdigit() or int(row[column]) not in retire:
                                writer.writerow(row)
            if log.exists() and not log.stat().st_size:
                log.unlink()
            self._record_added_rois(sample, new, ids, strokes, log_path=log)
            archive = archive_originals(sample, self.channel, retire) if retire else None
            state = save_edited_mask(sample["mask"], self.channel, old, new, repair_added=ids,
                                     repair_retired=retire, expected_stamp=self._loaded_mask_stamp,
                                     repair_log=log if log.is_file() else None)
        self._loaded_mask_stamp = self._mask_stamp(sample["mask"])
        self._active_mask = new
        self._guide_ids = self._guide_ids - retire
        self._add_lyr.reset_canvas(new.shape)
        if state["status"] == "pending" and not state["pending_ids"]:
            finalize_if_ready(sample["path"], self.channel, sample["mask"])
        return ids, archive

    def _choose_archive(self):
        from qtpy.QtWidgets import QMessageBox
        if not self._guide_ids:
            return False
        prompt = QMessageBox(self._save_btn)
        prompt.setWindowTitle("Hide original additions?")
        prompt.setText(f"Archive all {len(self._guide_ids)} original additions in this image?")
        detail = "Archived objects leave the active mask. A ZIP in the image’s .roi_repair_archive folder keeps the exact original pixels for manual recovery."
        if not self._add_lyr.native.any():
            detail = "No new objects have been drawn. " + detail
        prompt.setInformativeText(detail)
        hide = prompt.addButton("Archive originals", QMessageBox.AcceptRole)
        keep = prompt.addButton("Keep originals active", QMessageBox.ActionRole)
        cancel = prompt.addButton(QMessageBox.Cancel)
        prompt.setDefaultButton(cancel)
        prompt.setEscapeButton(cancel)
        prompt.exec_()
        if prompt.clickedButton() is hide:
            return True
        if prompt.clickedButton() is keep:
            return False
        return None

    def _save_and_next(self):
        if not self._save_btn.isEnabled():
            return
        hide = self._choose_archive()
        if hide is None:
            return
        try:
            ids, archived = self._save_batch(hide)
        except (ValueError, RuntimeError, OverflowError, OSError) as exc:
            self._set_status(str(exc), "#ffca65")
            return
        if self.idx + 1 < len(self.samples):
            self._go(self.idx + 1, discard=True)
        else:
            self._show_guides()
            self._update_navigation()
        message = f"Saved {len(ids)} new object(s)."
        if archived:
            message += " Originals archived in .roi_repair_archive."
        self._set_status(message)

    def _go(self, idx, discard=False):
        from qtpy.QtWidgets import QMessageBox
        if not 0 <= idx < len(self.samples):
            return
        if not discard and self._add_lyr.native.any():
            if QMessageBox.question(self._save_btn, "Leave image?", "Discard the unsaved drawings on this image?",
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        self.idx = idx
        self._load_sample(idx)
        self._update_navigation()
        self._set_status("")

    def _update_navigation(self):
        self._sample_lbl.setText(self.samples[self.idx]["name"].replace("_", "_\u200b"))
        self._prog_lbl.setText(f"Image {self.idx + 1} of {len(self.samples)}")
        groups = self._groups
        rows = [(GUIDE_COLOR, "□", "Blue outlines", f"Earlier manual additions ({len(groups.guides)})")]
        if groups.guides:
            rows.append(("#e4e4eb", "━", "Black/white line", "Shared edge of two blue ROIs"))
        if groups.predictions is not None:
            rows.append((PREDICTION_COLOR, "■", "Green", f"Retained model predictions ({len(groups.predictions)})"))
        if groups.repairs:
            rows.append((REPAIR_COLOR, "■", "Orange", f"Previously saved redraws ({len(groups.repairs)})"))
        if groups.other:
            rows.append((UNKNOWN_COLOR, "■", "Gray", f"Other saved objects, origin unverified ({len(groups.other)})"))
        if self._region_lyr is not None:
            region_color = "#%02x%02x%02x" % self.REGION_OUTLINE_RGBA[:3]
            rows.append((region_color, "━", "Gray line", "Slide-region boundary"))
        self._legend.setText("<br>".join(
            f'<span style="color:{colour}">{symbol} <b>{name}</b></span> · {meaning}'
            for colour, symbol, name, meaning in rows))
        self.previous.setEnabled(self.idx > 0)
        self._skip_btn.setEnabled(self.idx + 1 < len(self.samples))
        self._save_btn.setText("Save image and next (Enter)" if self._skip_btn.isEnabled() else "Save image (Enter)")

    def _review_new(self):
        if self._add_lyr.native.any():
            self._set_status("Save the current drawings before starting Individual Review.", "#ffca65")
            return
        try:
            subprocess.Popen([sys.executable, str(Path(__file__).with_name("validator.py")),
                              "--repair-run", str(self.seg_folder), "--repair-channel", str(self.channel)])
        except OSError as exc:
            self._set_status(str(exc))
            return
        self.viewer.close()

    def _build_dock(self):
        from qtpy.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget
        panel = QWidget()
        panel.setMaximumWidth(320)
        layout = QVBoxLayout(panel)
        self._sample_lbl, self._prog_lbl = QLabel(), QLabel()
        self._sample_lbl.setWordWrap(True)
        layout.addWidget(self._sample_lbl)
        layout.addWidget(self._prog_lbl)
        self._legend = QLabel()
        self._legend.setAccessibleName("Object color legend")
        self._legend.setWordWrap(True)
        layout.addWidget(self._legend)
        note = QLabel(
            "Draw over the blue outlines. Filled saved objects are protected.\n"
            "Right-drag to pan, or hold Shift and left-drag."
        )
        note.setWordWrap(True)
        layout.addWidget(note)
        self._add_btn = QPushButton("Draw new objects")
        self._add_btn.setCheckable(True)
        self._add_btn.setMinimumHeight(42)
        self._add_btn.clicked.connect(lambda: self._set_brush_colour(self._add_lyr.selected_label or 1))
        layout.addWidget(self._add_btn)
        colours = QHBoxLayout()
        layout.addWidget(QLabel("New drawings · brush colors"))
        for key, _, hex_colour, name in BRUSH_COLOURS:
            button = QPushButton(name)
            button.setStyleSheet(f"color: {hex_colour}")
            button.setToolTip("Use different colours for touching cells")
            button.clicked.connect(lambda checked=False, value=key: self._set_brush_colour(value))
            colours.addWidget(button)
            self._colour_btns[key] = button
        layout.addLayout(colours)
        erase = QPushButton("Erase new strokes")
        def erase_draft():
            self.viewer.layers.selection.active = self._add_lyr
            self._add_lyr.mode = "erase"
        erase.clicked.connect(erase_draft)
        layout.addWidget(erase)
        for text, action in (("Show manual outlines", lambda on: setattr(self._guide_layer, "visible", on)),
                             ("Autofill in enclosed shape", self._set_autofill_enclosed)):
            check = QCheckBox(text)
            check.setChecked(True)
            check.toggled.connect(action)
            layout.addWidget(check)
        self._save_btn = QPushButton()
        self._save_btn.clicked.connect(self._save_and_next)
        layout.addWidget(self._save_btn)
        self.previous, self._skip_btn = QPushButton("Previous image"), QPushButton("Skip image")
        self.previous.clicked.connect(lambda: self._go(self.idx - 1))
        self._skip_btn.clicked.connect(lambda: self._go(self.idx + 1))
        layout.addWidget(self.previous)
        layout.addWidget(self._skip_btn)
        review = QPushButton("Review new objects individually")
        review.clicked.connect(self._review_new)
        layout.addWidget(review)
        self._status_lbl = QLabel()
        self._status_lbl.setWordWrap(True)
        layout.addWidget(self._status_lbl)
        layout.addStretch()
        self._update_navigation()
        return panel

    def run(self):
        from napari.qt import get_qapp
        from qtpy.QtWidgets import QMessageBox
        # This scan runs in the separate review process, before creating a canvas.
        get_qapp()
        try:
            self.samples = [sample for sample in self.samples
                            if _has_original_additions(sample, self.channel)]
        except (OSError, ValueError) as exc:
            QMessageBox.critical(None, "Could not check added objects", str(exc))
            return
        if not self.samples:
            QMessageBox.information(
                None, "No added objects to review",
                f"No saved Bulk Review additions were found to redraw in this project "
                f"({Path(self.seg_folder).name}, channel {self.channel}).\n\n"
                "Please complete Bulk Review and save your added objects first.")
            return
        self.idx = next((i for i, s in enumerate(self.samples) if s["name"] == self._start_field), 0)

        import napari
        from qtpy.QtCore import Qt
        from qtpy.QtGui import QKeySequence, QShortcut
        self.viewer = napari.Viewer(title="CellMatchR — Rebuild added ROIs")
        self._load_sample(self.idx)
        dock = self.viewer.window.add_dock_widget(self._build_dock(), name="Rebuild added ROIs", area="right")
        self.viewer.window._qt_window.resizeDocks([dock], [285], Qt.Horizontal)
        self._setup_canvas_pan()
        for key in (Qt.Key_Return, Qt.Key_Enter):
            shortcut = QShortcut(QKeySequence(key), self.viewer.window._qt_window)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(self._save_and_next)
        napari.run()
