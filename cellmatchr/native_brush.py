"""2-D napari brush with a native label raster and bounded display textures.

The first pyramid level is the only editable data. Small, max-pooled levels
make a thin mark visible in a whole-slide overview. They never enter a TIFF.
"""

import numpy as np
from napari.layers import Labels
from napari.utils.events import Event
from napari.layers._multiscale_data import MultiScaleData
from napari.layers.labels._labels_mouse_bindings import draw, pick
from scipy.ndimage import binary_fill_holes


class BrushPyramid(MultiScaleData):
    """Napari addresses display levels by integer, native edit pixels by tuple."""

    def __getitem__(self, key):
        if isinstance(key, tuple):
            return self._data[0][key]
        return super().__getitem__(key)


def new_pyramid(shape, dtype):
    levels = [np.zeros(shape, dtype=dtype)]
    while max(levels[-1].shape) > 512:
        levels.append(
            np.zeros(tuple((n + 1) // 2 for n in levels[-1].shape), dtype=dtype)
        )
    return BrushPyramid(levels)


def left_draw(layer, event):
    if event.button != 1:
        return
    if not (layer.autofill_enclosed and layer.mode == "paint" and layer.selected_label):
        yield from draw(layer, event)
        return
    layer._blocked_outline = []
    layer._outline_label = layer.selected_label
    layer._thin_path = [] if layer.brush_size == 1 else None
    try:
        yield from draw(layer, event)
    finally:
        layer._blocked_outline = None
        layer._outline_label = None
        layer._thin_path = None


def _outline_window(canvas, label, rows, cols):
    """Include the adjoining same-colour boundary, even across several drags."""
    h, w = canvas.shape
    top, left = max(0, int(rows.min()) - 1), max(0, int(cols.min()) - 1)
    bottom, right = min(h, int(rows.max()) + 2), min(w, int(cols.max()) + 2)
    while True:
        region = canvas[top:bottom, left:right]
        dy, dx = region.shape
        bounds = (
            max(0, top - dy) if top and (region[0] == label).any() else top,
            max(0, left - dx) if left and (region[:, 0] == label).any() else left,
            min(h, bottom + dy)
            if bottom < h and (region[-1] == label).any()
            else bottom,
            min(w, right + dx)
            if right < w and (region[:, -1] == label).any()
            else right,
        )
        if bounds == (top, left, bottom, right):
            return np.s_[top:bottom, left:right]
        top, left, bottom, right = bounds


def _add_thin_loop_interior(inside, points, wall):
    """A one-pixel diagonal seals a passage only where the pen crossed it."""
    valid = ((points >= 0) & (points < wall.shape)).all(axis=1)
    valid[valid] = wall[tuple(points[valid].T)]
    if valid.sum() < 4:
        return
    origin = points[valid].min(axis=0)
    size = points[valid].max(axis=0) - origin + 1
    # Double the coordinate grid to distinguish genuine diagonal segments
    # from the two loose tips of an open stroke that only meet at a corner.
    fine = np.zeros(2 * size + 1, dtype=bool)
    local = 2 * (points - origin) + 1
    fine[tuple(local[valid].T)] = True
    adjacent = (
        valid[:-1] & valid[1:] & (np.abs(np.diff(points, axis=0)) <= 1).all(axis=1)
    )
    midpoints = (local[:-1][adjacent] + local[1:][adjacent]) // 2
    fine[tuple(midpoints.T)] = True
    interior = (binary_fill_holes(fine) & ~fine)[1::2, 1::2]
    box = tuple(slice(a, a + n) for a, n in zip(origin, size))
    inside[box] |= interior


def pick_native(layer, event):
    if event.button == 1:
        _, layer.selected_label = layer._get_value(layer.world_to_data(event.position))


class NativeBrushLabels(Labels):
    # Bulk Review edits 2-D masks. Use napari's actual brush footprint, mouse
    # interpolation, normal paint/erase/fill controls and per-stroke history.
    def __init__(self, shape, dtype, *, autofill_enclosed=False, **kwargs):
        self.autofill_enclosed = autofill_enclosed
        self.existing_labels = None
        self.removed_ids = set()
        self._covered_edits = {}
        self.on_edit = None
        self._blocked_outline = None
        self._outline_label = None
        self._thin_path = None
        self._dirty_box = None
        super().__init__(new_pyramid(shape, dtype), multiscale=True, **kwargs)
        self.events.add(history_replayed=Event)
        self._drag_modes = dict(self._drag_modes)
        for mode, callback in self._drag_modes.items():
            if callback is draw:
                self._drag_modes[mode] = left_draw
            elif callback is pick:
                self._drag_modes[mode] = pick_native

    @property
    def _type_string(self):
        return "labels"

    def _ensure_int_labels(self, data):
        if isinstance(data, BrushPyramid):
            return data
        return super()._ensure_int_labels(data)

    @property
    def downsample_factors(self):
        # Ceil-divided pyramid shapes still have exactly 2x pixel spacing,
        # including on odd-sized images.
        factors = 2.0 ** np.arange(len(self.data))
        return np.repeat(factors[:, None], 2, axis=1)

    def _update_slice_response(self, response):
        # A pooled pixel is centered over its contributing native pixels.
        # At native zoom the correction is exactly zero.
        transform = response.tile_to_data
        transform.translate = transform.translate + (transform.scale - 1) / 2
        super()._update_slice_response(response)

    def _reset_editable(self):
        self.editable = self._slice_input.ndisplay == 2

    @property
    def native(self):
        return self.data[0]

    def paint(self, coord, new_label, refresh=True):
        # Nearest pixel, with a translation-invariant tie break at a half pixel.
        # Banker's rounding would move the identical stroke when a tile starts
        # at an odd row or column.
        center = np.floor(np.asarray(coord) + 0.5).astype(np.intp)
        if self._thin_path is not None:
            point = tuple(center)
            if not self._thin_path or self._thin_path[-1] != point:
                self._thin_path.append(point)
        super().paint(center, new_label, refresh)

    def _commit_staged_history(self):
        label = self._outline_label
        if label and (self._staged_history or self._blocked_outline) and self.autofill_enclosed:
            self._fill_enclosed(label)
        super()._commit_staged_history()

    def _fill_enclosed(self, label):
        atoms = self._staged_history
        if any(not np.isscalar(value) or value != label for _, _, value in atoms):
            return
        # Use the actual path across an occupied cell to test enclosure, but
        # keep those path pixels out of both the edit raster and undo history.
        segments = [indices for indices, _, _ in atoms] + (self._blocked_outline or [])
        rows, cols = (np.concatenate(axis) for axis in zip(*segments))
        box = _outline_window(self.native, label, rows, cols)
        top, left = (axis.start for axis in box)
        wall = self.native[box] == label
        wall[rows - top, cols - left] = True
        possible = binary_fill_holes(wall) & ~wall
        if not possible.any():
            return
        # Let the exterior through a one-pixel gap, including diagonal gaps.
        # Older closed outlines must stay hollow if autofill was off for them.
        neighbours = np.ones((3, 3), dtype=bool)
        inside = binary_fill_holes(wall, structure=neighbours) & ~wall
        if self._thin_path and (possible & ~inside).any():
            path = np.asarray(self._thin_path, dtype=np.intp) - (top, left)
            _add_thin_loop_interior(inside, path, wall)
        if not inside.any():
            return
        wall[rows - top, cols - left] = False
        inside &= ~binary_fill_holes(wall, structure=neighbours)
        inside &= self.native[box] == 0
        yy, xx = np.nonzero(inside)
        if yy.size:
            # Still inside napari's stroke transaction: one Undo restores both
            # the boundary and the fill, and Redo restores the same native pixels.
            self.data_setitem((yy + top, xx + left), label)

    def fill(self, coord, new_label, refresh=True):
        super().fill(np.floor(np.asarray(coord) + 0.5), new_label, refresh)

    def _get_value(self, position):
        row, col = np.floor(np.asarray(position[-2:]) + 0.5).astype(int)
        h, w = self.native.shape
        value = int(self.native[row, col]) if 0 <= row < h and 0 <= col < w else 0
        return (0, value)

    def _mark_dirty(self, indices):
        rows, cols = indices
        box = (
            int(rows.min()),
            int(cols.min()),
            int(rows.max()) + 1,
            int(cols.max()) + 1,
        )
        if self._dirty_box is not None:
            y, x, bottom, right = self._dirty_box
            box = (
                min(y, box[0]),
                min(x, box[1]),
                max(bottom, box[2]),
                max(right, box[3]),
            )
        self._dirty_box = box

    def _occupied(self, indices):
        saved = self.existing_labels[indices]
        if self.removed_ids:
            return (saved != 0) & ~np.isin(saved, list(self.removed_ids))
        return saved != 0

    def set_removed_ids(self, ids):
        """Keep a replacement stroke reversible when the original is restored."""
        restored = self.removed_ids - ids
        self.removed_ids = set(ids)
        if restored:
            painted = np.nonzero(self.native)
            affected = np.isin(self.existing_labels[painted], list(restored))
            coords = tuple(axis[affected] for axis in painted)
            if coords[0].size:
                self._covered_edits.update(zip(zip(*coords), self.native[coords]))
                self.native[coords] = 0
                self._mark_dirty(coords)
        if self._covered_edits:
            coords = tuple(np.asarray(list(self._covered_edits)).T)
            reveal = ~self._occupied(coords)
            visible = tuple(axis[reveal] for axis in coords)
            if visible[0].size:
                self.native[visible] = [self._covered_edits.pop(key) for key in zip(*visible)]
                self._mark_dirty(visible)
        self._partial_labels_refresh()

    def data_setitem(self, indices, value, refresh=True):
        before = self.native[indices]
        changed = before != value
        if self.existing_labels is not None and np.any(value):
            blocked = (np.asarray(value) != 0) & (self._occupied(indices) | (before != 0))
            if self._blocked_outline is not None and np.any(blocked & changed):
                self._blocked_outline.append(tuple(axis[blocked & changed] for axis in indices))
            changed &= ~blocked
        if not np.any(changed):
            return
        indices = tuple(np.asarray(axis)[changed] for axis in indices)
        after = np.asarray(value, dtype=self.native.dtype)
        after = after[changed] if after.ndim else after.item()
        self.native[indices] = after
        self._mark_dirty(indices)
        self._save_history((indices, before[changed], after))
        if self.on_edit is not None:
            self.on_edit(indices, after)
        if refresh:
            self._partial_labels_refresh()

    def _partial_labels_refresh(self):
        if self._dirty_box is None:
            return
        y, x, bottom, right = self._dirty_box
        self._dirty_box = None
        for level in range(1, len(self.data)):
            y, x, bottom, right = y // 2, x // 2, (bottom + 1) // 2, (right + 1) // 2
            source = self.data[level - 1][2 * y : 2 * bottom, 2 * x : 2 * right]
            # Replicate the last row or column for odd image sizes.
            if source.shape[0] % 2 or source.shape[1] % 2:
                source = np.pad(
                    source,
                    ((0, source.shape[0] % 2), (0, source.shape[1] % 2)),
                    mode="edge",
                )
            self.data[level][y:bottom, x:right] = source.reshape(
                bottom - y, 2, right - x, 2
            ).max(axis=(1, 3))
        # Napari crops a multiscale layer to the visible viewport. Let it
        # own the texture lifecycle across camera and sample changes.
        self.refresh(extent=False, thumbnail=False)

    def _load_history(self, before, after, undoing=True):
        if not before:
            return
        item = before.pop()
        after.append(list(reversed(item)))
        for indices, old, new in reversed(item):
            values = old if undoing else new
            self.native[indices] = values
            if self.existing_labels is not None:
                blocked = self._occupied(indices)
                if blocked.any():
                    coords = tuple(axis[blocked] for axis in indices)
                    for key, value in zip(zip(*coords), self.native[coords]):
                        if value:
                            self._covered_edits[key] = value
                        else:
                            self._covered_edits.pop(key, None)
                    self.native[coords] = 0
            self._mark_dirty(indices)
        self._partial_labels_refresh()
        self.events.history_replayed()

    def reset_canvas(self, shape):
        self.removed_ids.clear()
        self._covered_edits.clear()
        self._dirty_box = None
        self._reset_history()
        # Reset the selected display level before changing to a smaller field.
        pyramid = new_pyramid(shape, self.native.dtype)
        self._data_level = self._thumbnail_level = len(pyramid) - 1
        self.corner_pixels = np.array([[0, 0], np.subtract(pyramid[-1].shape, 1)])
        self.data = pyramid
        self.refresh()


class _FillHistoryAtom(tuple):
    """A normal napari paint atom plus the fill provenance changed by this edit."""


class ReviewBrushLabels(NativeBrushLabels):
    """Track completed fills in a redraw draft, independently of its saved paint."""

    def __init__(self, shape, dtype, **kwargs):
        super().__init__(shape, dtype, **kwargs)
        self._fill_ids = np.zeros(shape, dtype=np.uint32)
        self._fill_sequence = 0
        self._current_fill = 0

    def _record_fill(self, action, *args):
        self._fill_sequence += 1
        self._current_fill = self._fill_sequence
        try:
            return action(*args)
        finally:
            self._current_fill = 0

    def _fill_enclosed(self, label):
        # Only the actual interior write gets an ID. An unfinished arc never does.
        self._record_fill(super()._fill_enclosed, label)

    def fill(self, coord, new_label, refresh=True):
        self._record_fill(super().fill, coord, new_label, refresh)

    def _save_history(self, atom):
        indices, _, value = atom
        new_fill = self._current_fill if np.any(value) else 0
        old_fills = self._fill_ids[indices]
        if new_fill or old_fills.any():
            atom = _FillHistoryAtom(atom)
            atom.old_fills = old_fills
            atom.new_fill = new_fill
            self._fill_ids[indices] = new_fill
        super()._save_history(atom)

    def _load_history(self, before, after, undoing=True):
        if before:
            for atom in reversed(before[-1]):
                if isinstance(atom, _FillHistoryAtom):
                    self._fill_ids[atom[0]] = atom.old_fills if undoing else atom.new_fill
        super()._load_history(before, after, undoing)

    def separate_filled_objects(self):
        """Count filled objects, joining pieces of one fill split by a protected ROI."""
        from scipy.ndimage import label
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        marked = self._fill_ids != 0
        fills, fill_index = np.unique(self._fill_ids[marked], return_inverse=True)
        if fills.size < 2:
            return fills.size
        islands, _ = label(self.native, structure=np.ones((3, 3), dtype=bool))
        pieces, piece_index = np.unique(islands[marked], return_inverse=True)
        if pieces.size == 1:
            return 1
        # A fill can span a protected cell, and a drawn bridge can join fills.
        # Both express one intended object. Open strokes alone have no fill ID.
        n = fills.size + pieces.size
        graph = coo_matrix((np.ones(fill_index.size, dtype=bool),
                            (fill_index.ravel(), fills.size + piece_index.ravel())), shape=(n, n))
        return connected_components(graph, directed=False, return_labels=False)
