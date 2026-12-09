"""Whole-image repair of legacy manual additions on the native Bulk Review canvas."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid
from zipfile import ZipFile

import numpy as np

if __package__:
    from .file_paths import read_tiff
    from .roi_editor import (BRUSH_COLOURS, RoiEditorApp, _downsample, _logged_editor_ids,
                             _merge_additions, _prediction_baseline_path, _preserve_prediction_baseline,
                             _previous_editor_ids)
    from .validation_state import finalize_if_ready, repair_id_history, save_edited_mask
else:
    from file_paths import read_tiff
    from roi_editor import (BRUSH_COLOURS, RoiEditorApp, _downsample, _logged_editor_ids,
                            _merge_additions, _prediction_baseline_path, _preserve_prediction_baseline,
                            _previous_editor_ids)
    from validation_state import finalize_if_ready, repair_id_history, save_edited_mask


def original_additions(sample, channel, mask):
    present = set(map(int, np.unique(mask))) - {0}
    ids = _logged_editor_ids(sample["path"], channel, "additions")
    baseline = Path(_prediction_baseline_path(sample["mask"], channel))
    if baseline.is_file():
        prediction = read_tiff(baseline)
        if prediction.shape != mask.shape:
            raise ValueError("The preserved prediction and active mask have different dimensions.")
        ids |= present.difference(np.unique(prediction))
    repaired, retired = repair_id_history(sample["path"], channel)
    return (present & ids) - repaired - retired - _logged_editor_ids(sample["path"], channel, "deletions")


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
    def __init__(self, run, channel, start_field=None):
        super().__init__(run, channel)
        self.idx = next((i for i, s in enumerate(self.samples) if s["name"] == start_field), 0)
        self._guide_layer = None

    def _load_sample(self, idx):
        limits = None
        if self._raw_lyr is not None:
            raw = self._raw_lyr
            limits = raw.contrast_limits_range, raw.contrast_limits, raw.gamma
        super()._load_sample(idx)
        if limits is not None:
            self._raw_lyr.contrast_limits_range, self._raw_lyr.contrast_limits, self._raw_lyr.gamma = limits
        self._guide_ids = original_additions(self.samples[idx], self.channel, self._active_mask)
        self._show_guides()
        self.viewer.layers.selection.active = self._raw_lyr

    def _show_guides(self):
        from napari.utils.colormaps import DirectLabelColormap
        guide = np.isin(self._active_mask, list(self._guide_ids))
        self._add_lyr.existing_labels = (self._active_mask != 0) & ~guide
        preview = _downsample(guide, self._scale)
        other = (_downsample(self._active_mask, self._scale) != 0) & ~preview
        self._mask_lyr.name = "Protected objects"
        self._mask_lyr.data = other.astype(np.uint8)
        self._mask_lyr.colormap = DirectLabelColormap(color_dict={None: "transparent", 1: "violet"})
        if self._guide_layer is None:
            self._guide_layer = self.viewer.add_labels(
                preview.astype(np.uint8), name="Original additions (guides)", opacity=0.42,
                colormap=DirectLabelColormap(color_dict={None: "transparent", 1: "orange"}))
            self._guide_layer.editable = False
            self.viewer.layers.move(self.viewer.layers.index(self._guide_layer), self.viewer.layers.index(self._add_lyr))
        else:
            self._guide_layer.data = preview.astype(np.uint8)
        self._guide_layer.scale = (self._scale,) * 2
        self._add_lyr.name = "New objects"
        self._add_lyr.colormap = DirectLabelColormap(color_dict={
            None: "cyan", 0: "transparent", **{key: colour for key, colour, _, _ in BRUSH_COLOURS}})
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
        self._prog_lbl.setText(f"Image {self.idx + 1} of {len(self.samples)} · {len(self._guide_ids)} original additions")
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
        note = QLabel("Orange shapes are guides. Paint over them to create new cells. Violet objects are protected.")
        note.setWordWrap(True)
        layout.addWidget(note)
        self._add_btn = QPushButton("Draw new objects")
        self._add_btn.setCheckable(True)
        self._add_btn.setMinimumHeight(42)
        self._add_btn.clicked.connect(lambda: self._set_brush_colour(self._add_lyr.selected_label or 1))
        layout.addWidget(self._add_btn)
        colours = QHBoxLayout()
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
        for text, action in (("Show original guides", lambda on: setattr(self._guide_layer, "visible", on)),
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
        import napari
        from qtpy.QtCore import Qt
        from qtpy.QtGui import QKeySequence, QShortcut
        self.viewer = napari.Viewer(title="CellMatchR — Rebuild added ROIs")
        self._load_sample(self.idx)
        dock = self.viewer.window.add_dock_widget(self._build_dock(), name="Rebuild added ROIs", area="right")
        self.viewer.window._qt_window.resizeDocks([dock], [285], Qt.Horizontal)
        self._setup_right_click_pan()
        for key in (Qt.Key_Return, Qt.Key_Enter):
            shortcut = QShortcut(QKeySequence(key), self.viewer.window._qt_window)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(self._save_and_next)
        napari.run()
