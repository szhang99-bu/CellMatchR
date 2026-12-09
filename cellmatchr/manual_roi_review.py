"""Redraw previously added cells over their original image and a read-only outline."""

from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from skimage.segmentation import find_boundaries

if __package__:
    from .cell_mask_editor import merge_cell_crop
    from .file_paths import read_tiff
    from .roi_editor import (RoiEditorApp, _brightfield_source, _logged_editor_ids,
                             _prediction_baseline_path, _preserve_prediction_baseline)
    from .slide_tiff import TiffSlide
    from .validation_state import save_edited_mask
else:
    from cell_mask_editor import merge_cell_crop
    from file_paths import read_tiff
    from roi_editor import (RoiEditorApp, _brightfield_source, _logged_editor_ids,
                            _prediction_baseline_path, _preserve_prediction_baseline)
    from slide_tiff import TiffSlide
    from validation_state import save_edited_mask


def _review_region(top, left, bottom, right, shape):
    """Frame the complete ROI with at least 512 source pixels per axis if available."""
    margin = max(bottom - top + 1, right - left + 1)
    region = []
    for first, last, limit in zip((top, left), (bottom, right), shape):
        span = min(limit, max(512, last - first + 1 + 2 * margin))
        start = min(max(0, (first + last + 1 - span) // 2), limit - span)
        region.append(slice(start, start + span))
    return tuple(region)


def _neighbor_overlay(crop, target):
    """Shade every protected pixel, including the shared borders of adjacent labels."""
    occupied = (crop != 0) & ~target
    overlay = occupied.astype(np.uint8)
    overlay[occupied & find_boundaries(crop, mode="inner")] = 2
    adjacent = binary_dilation(target, structure=np.ones((3, 3), bool)) & occupied
    return overlay, np.unique(crop[adjacent])


def addition_regions(mask, sample, channel):
    """Index live additions from the log or the preserved pre-edit prediction."""
    ids = _logged_editor_ids(sample["path"], channel, "additions")
    baseline = Path(_prediction_baseline_path(sample["mask"], channel))
    if baseline.is_file():
        predicted = read_tiff(baseline)
        if predicted.shape != mask.shape:
            raise ValueError("The saved prediction and current mask have different dimensions.")
        ids.update(set(np.unique(mask)) - set(np.unique(predicted)))
    ids -= _logged_editor_ids(sample["path"], channel, "deletions")
    ids = np.array(sorted(int(i) for i in ids if 0 < i <= np.iinfo(np.uint32).max), dtype=np.uint32)
    if not ids.size:
        return []
    # Reduce by compact queue index, so a sparse, high historical label ID
    # does not allocate a huge region table. Never trust old logged boxes.
    height, width = mask.shape
    top = np.full(ids.size, height)
    left = np.full(ids.size, width)
    bottom = np.full(ids.size, -1)
    right = np.full(ids.size, -1)
    for start in range(0, height, 256):
        stripe = mask[start:start + 256]
        y, x = np.nonzero(stripe)
        labels = stripe[y, x]
        index = np.minimum(np.searchsorted(ids, labels), ids.size - 1)
        keep = ids[index] == labels
        group, y, x = index[keep], y[keep] + start, x[keep]
        np.minimum.at(top, group, y)
        np.minimum.at(left, group, x)
        np.maximum.at(bottom, group, y)
        np.maximum.at(right, group, x)
    result = []
    for i in np.flatnonzero(bottom >= 0):
        region = _review_region(top[i], left[i], bottom[i], right[i], mask.shape)
        result.append((int(ids[i]), region))
    return result


class AddedROIReview:
    def __init__(self, run, channel):
        self.source = RoiEditorApp(run, channel)
        self.channel = channel
        self.field_index = -1
        self.entries = []
        self.index = 0
        self.sample = None
        self.mask = None
        self.slide = None
        self.image = None
        self.brush = None
        self.finished = False

    def _close_slide(self):
        if self.slide is not None:
            self.slide.close()
            self.slide = None

    def _next_field(self):
        self._close_slide()
        self.entries = []
        self.mask = None
        while self.field_index + 1 < len(self.source.samples):
            self.field_index += 1
            self.sample = self.source.samples[self.field_index]
            path = self.sample["mask"]
            stamp = RoiEditorApp._mask_stamp(path)
            mask = read_tiff(path)
            if mask.ndim != 2 or mask.dtype.kind not in "uib":
                raise ValueError("Redraw review needs a 2-D label mask.")
            entries = addition_regions(mask, self.sample, self.channel)
            if RoiEditorApp._mask_stamp(path) != stamp:
                raise RuntimeError("The mask changed while opening it. Reopen redraw review.")
            if not entries:
                continue
            self.entries, self.mask, self.stamp = entries, mask, stamp
            self.index = 0
            self._open_image()
            return True
        return False

    def _open_image(self):
        if self.source._brightfield:
            color = _brightfield_source(self.sample["name"], self.source._project_folder,
                                        self.source._input_folder, self.source._input_sources)
            if color:
                self.slide = TiffSlide(color)
                scene = self.slide.get_scene(0)
                if scene.size == self.mask.shape[::-1] and scene.num_channels in (3, 4):
                    return
                self._close_slide()
        self.slide = TiffSlide(self.sample["raw"])
        scene = self.slide.get_scene(0)
        if scene.size != self.mask.shape[::-1] or scene.num_channels != 1:
            raise ValueError("The image and mask must share the same native pixel grid.")

    def _save(self, edited):
        roi_id, region = self.entries[self.index]
        path = self.sample["mask"]
        if RoiEditorApp._mask_stamp(path) != self.stamp:
            raise RuntimeError("The mask changed in another window. Reopen redraw review before saving.")
        if not edited.any():
            raise ValueError("Draw a replacement or choose Keep original.")
        old_crop = self.mask[region]
        replacement = merge_cell_crop(old_crop, roi_id, edited)
        if np.array_equal(old_crop, replacement):
            return
        updated = self.mask.copy()
        updated[region] = replacement
        _preserve_prediction_baseline(path, self.channel)
        save_edited_mask(path, self.channel, self.mask, updated)
        self.mask = updated
        rows, cols = np.nonzero(replacement == roi_id)
        y, x = region
        self.entries[self.index] = (roi_id, _review_region(
            y.start + rows.min(), x.start + cols.min(), y.start + rows.max(),
            x.start + cols.max(), updated.shape,
        ))
        self.stamp = RoiEditorApp._mask_stamp(path)

    def _show_image(self, pixels):
        # Keeping the layer also keeps its contrast slider range, gamma and
        # auto-contrast setting as the reviewer moves between native crops.
        previous = self.image
        for layer in tuple(self.viewer.layers):
            if layer is not previous:
                self.viewer.layers.remove(layer)
        rgb = pixels.ndim == 3
        if previous is not None and previous.rgb == rgb:
            previous.data = pixels
            return
        # Some brightfield fields only have the split grayscale channel.
        # Napari fixes RGB mode at construction, so transfer the display here.
        settings = {}
        if previous is not None:
            settings = {key: getattr(previous, key) for key in (
                "contrast_limits", "gamma", "opacity", "colormap", "blending", "interpolation2d",
            )}
            self.viewer.layers.remove(previous)
        self.image = self.viewer.add_image(pixels, rgb=rgb, name="Original image", **settings)
        if previous is not None:
            self.image.contrast_limits_range = previous.contrast_limits_range

    def _edit_current(self):
        self.viewer.layers.selection.active = self.brush
        self.brush.selected_label = 1
        self.brush.mode = "paint"
        self.viewer.window._qt_viewer.canvas.native.setFocus()
        self.status.setText("Draw the replacement in cyan. Enter saves and goes to the next ROI.")

    def _update_piece_warning(self, event=None):
        count = self.brush.separate_filled_objects()
        self.piece_warning.setVisible(count > 1)
        return count

    def _confirm_pieces(self, count):
        from qtpy.QtWidgets import QMessageBox
        roi_id, _ = self.entries[self.index]
        dialog = QMessageBox(self.edit_button)
        dialog.setIcon(QMessageBox.Warning)
        dialog.setWindowTitle("Disconnected replacement")
        dialog.setText(f"Save the {count} separately filled objects together as ROI {roi_id} and go to the next object?")
        stay = dialog.addButton("Continue editing", QMessageBox.RejectRole)
        save = dialog.addButton("Save as one ROI", QMessageBox.AcceptRole)
        dialog.setDefaultButton(stay)
        dialog.setEscapeButton(stay)
        dialog.exec_()
        return dialog.clickedButton() is save

    def _save_and_next(self):
        if self.finished:
            return
        count = self._update_piece_warning()
        if count > 1 and not self._confirm_pieces(count):
            return
        self._advance(replace=self.brush.native.any())

    def _show_object(self):
        if __package__:
            from .native_brush import ReviewBrushLabels
        else:
            from native_brush import ReviewBrushLabels
        from napari.utils.colormaps import DirectLabelColormap

        roi_id, region = self.entries[self.index]
        y, x = region
        rect = (x.start, y.start, x.stop - x.start, y.stop - y.start)
        pixels = self.slide.get_scene(0).read_block(rect)
        if pixels.ndim == 3:
            pixels = pixels[..., :3] if pixels.shape[2] > 1 else pixels[..., 0]
        crop = self.mask[region]
        if pixels.shape[:2] != crop.shape:
            raise ValueError("The image and mask crops have different dimensions.")
        outline = crop == roi_id
        boundary = (outline & ~binary_erosion(outline, border_value=0)).astype(np.uint8)
        neighbors, touching = _neighbor_overlay(crop, outline)
        size = self.brush.brush_size if self.brush is not None else 3
        self._show_image(pixels)
        self.neighbor_guide = self.viewer.add_labels(
            neighbors, name="Other saved ROIs", opacity=1,
            colormap=DirectLabelColormap(color_dict={
                None: "transparent", 1: (0.68, 0.52, 1, 0.24), 2: (0.73, 0.59, 1, 0.90),
            }),
        )
        self.neighbor_guide.editable = False
        self.neighbor_guide.visible = self.show_neighbors.isChecked()
        guide = self.viewer.add_labels(
            boundary, name="Previous outline", opacity=0.95,
            colormap=DirectLabelColormap(color_dict={None: "transparent", 1: "orange"}),
        )
        guide.editable = False
        guide.visible = self.show_outline.isChecked()
        self.guide = guide
        self.brush = ReviewBrushLabels(crop.shape, np.uint8, name="Replacement",
                                       autofill_enclosed=self.autofill.isChecked(), opacity=0.65)
        self.brush.existing_labels = neighbors
        self.viewer.add_layer(self.brush)
        self.brush.colormap = DirectLabelColormap(color_dict={0: "transparent", None: "cyan", 1: "cyan"})
        self.brush.brush_size = size
        self.brush.selected_label = 1
        self.brush.events.paint.connect(self._update_piece_warning)
        self.brush.events.history_replayed.connect(self._update_piece_warning)
        self.viewer.layers.selection.active = self.image
        self.piece_warning.hide()
        self.viewer.reset_view()
        self.picker.blockSignals(True)
        if self.picker.property("sample") != self.sample["path"]:
            self.picker.clear()
            self.picker.addItems([str(key) for key, _ in self.entries])
            self.picker.setProperty("sample", self.sample["path"])
        self.picker.setCurrentIndex(self.index)
        self.picker.blockSignals(False)
        self.progress.setText(f"{self.sample['name']}\nROI {roi_id} · {self.index+1} of {len(self.entries)} additions in this image")
        self.touching.setText("Touching saved ROIs: " + ", ".join(map(str, touching)))
        self.touching.setVisible(bool(touching.size))
        self.status.setText("Adjust the image on the left. Enter keeps the original if the replacement is empty.")

    def _jump(self, index):
        if index == self.index or self.finished:
            return
        if self.brush.native.any():
            from qtpy.QtWidgets import QMessageBox
            answer = QMessageBox.question(self.picker, "Switch ROI?",
                                          "Discard the current drawing and switch ROI?",
                                          QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if answer != QMessageBox.Yes:
                self.picker.blockSignals(True)
                self.picker.setCurrentIndex(self.index)
                self.picker.blockSignals(False)
                return
        self.index = index
        self._display_next()

    def _advance(self, replace):
        if self.finished:
            return
        if replace:
            try:
                self._save(self.brush.native != 0)
            except (ValueError, RuntimeError, OSError) as exc:
                self.status.setText(str(exc))
                return
        self.index += 1
        self._display_next()

    def _display_next(self):
        try:
            if self.index < len(self.entries) or self._next_field():
                self._show_object()
                return
            message = ("Review complete." if self.brush is not None else
                       "No surviving manual additions could be identified for this channel. "
                       "Older projects need an additions log or a preserved prediction mask.")
        except (OSError, ValueError, RuntimeError) as exc:
            message = f"Could not open the next ROI: {exc}"
        self.finished = True
        self._close_slide()
        self.viewer.layers.clear()
        self.progress.setText(message)
        self.touching.clear()
        self.status.clear()
        self.piece_warning.hide()
        self.edit_button.setEnabled(False)
        self.replace_button.setEnabled(False)
        self.keep_button.setEnabled(False)
        self.picker.setEnabled(False)

    def run(self):
        import napari
        from qtpy.QtCore import Qt
        from qtpy.QtGui import QKeySequence, QShortcut
        from qtpy.QtWidgets import QCheckBox, QComboBox, QLabel, QPushButton, QVBoxLayout, QWidget
        self.viewer = napari.Viewer(title="Bulk Review — Redraw manually added ROIs")
        self.source.viewer = self.viewer
        self.source._setup_right_click_pan()
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.progress = QLabel()
        self.progress.setWordWrap(True)
        layout.addWidget(self.progress)
        layout.addWidget(QLabel("Go to added ROI"))
        self.picker = QComboBox()
        self.picker.setAccessibleName("Go to added ROI")
        self.picker.activated.connect(self._jump)
        layout.addWidget(self.picker)
        self.edit_button = QPushButton("Edit the current object")
        self.edit_button.setMinimumHeight(44)
        self.edit_button.setStyleSheet("QPushButton { font-weight: bold; font-size: 14px; }")
        self.edit_button.clicked.connect(self._edit_current)
        layout.addWidget(self.edit_button)
        self.show_outline = QCheckBox("Show previous outline (orange)")
        self.show_outline.setChecked(True)
        self.show_outline.toggled.connect(lambda on: setattr(self.guide, "visible", on) if self.brush else None)
        layout.addWidget(self.show_outline)
        self.show_neighbors = QCheckBox("Show other saved ROIs (violet)")
        self.show_neighbors.setChecked(True)
        self.show_neighbors.toggled.connect(lambda on: setattr(self.neighbor_guide, "visible", on) if self.brush else None)
        self.show_neighbors.setToolTip("Painting and autofill always protect these saved objects.")
        layout.addWidget(self.show_neighbors)
        self.touching = QLabel()
        self.touching.setWordWrap(True)
        layout.addWidget(self.touching)
        self.autofill = QCheckBox("Autofill in enclosed shape")
        self.autofill.setChecked(True)
        self.autofill.toggled.connect(lambda on: setattr(self.brush, "autofill_enclosed", on) if self.brush else None)
        layout.addWidget(self.autofill)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.piece_warning = QLabel(
            "You have filled a separate second object. Have you finished reviewing the current object? "
            "Undo the extra fill, or join the pieces if they belong to the same object."
        )
        self.piece_warning.setWordWrap(True)
        self.piece_warning.setStyleSheet("color: #ffca65; font-weight: bold;")
        self.piece_warning.hide()
        layout.addWidget(self.piece_warning)
        self.replace_button = QPushButton("Save and next (Enter)")
        self.replace_button.clicked.connect(self._save_and_next)
        layout.addWidget(self.replace_button)
        self.keep_button = QPushButton("Keep original and next")
        self.keep_button.clicked.connect(lambda: self._advance(False))
        layout.addWidget(self.keep_button)
        close = QPushButton("Close")
        close.clicked.connect(self.viewer.close)
        layout.addWidget(close)
        layout.addStretch()
        self.viewer.window.add_dock_widget(panel, name="Review added ROIs", area="right")
        for key in (Qt.Key_Return, Qt.Key_Enter):
            shortcut = QShortcut(QKeySequence(key), self.viewer.window._qt_window)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(self._save_and_next)
        try:
            self._display_next()
            napari.run()
        finally:
            self._close_slide()
