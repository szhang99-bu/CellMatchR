"""Regressions for the same physical stroke across display sizes and history."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import tifffile
from napari.layers import Labels

from cellmatchr.native_brush import NativeBrushLabels, left_draw
from cellmatchr.roi_editor import RoiEditorApp, _display_scale, _grid_segments, _merge_additions


class NativeBrushTests(unittest.TestCase):
    def edit_session(self):
        from qtpy.QtCore import QObject

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name) / "Segmentation"
        folder = root / "image"
        folder.mkdir(parents=True)
        mask = np.zeros((113, 121), np.uint32)
        mask[15:30, 15:30] = 1
        mask[15:30, 50:65] = 2
        tifffile.imwrite(folder / "image_split_ch0.tif", mask.astype(np.uint16))
        tifffile.imwrite(folder / "image_predict_original_ch0_method.tif", mask)
        editor = RoiEditorApp(str(root), 0)
        editor.viewer = Mock()
        editor.viewer.add_image.return_value.rgb = False
        editor.viewer.window._qt_viewer.canvas.native = QObject()
        editor.viewer.add_labels.return_value.data = mask
        editor._load_sample(0)
        editor._setup_canvas_pan()
        editor._select_eraser()
        return editor

    def test_undo_and_redo_follow_real_strokes_across_tools(self):
        from qtpy.QtCore import Qt, QEvent
        from qtpy.QtGui import QKeyEvent

        editor = self.edit_session()
        canvas = editor.viewer.window._qt_viewer.canvas.native

        def send(modifiers, key=Qt.Key_Z, kind=QEvent.KeyPress):
            event = QKeyEvent(kind, key, modifiers)
            return editor._canvas_pan_filter.eventFilter(canvas, event)

        self.stroke(editor._erase_lyr, [(20, 20)])
        self.stroke(editor._erase_lyr, [(25, 25)])
        self.stroke(editor._erase_lyr, [(70, 70)])
        self.assertEqual(editor._erase_ids, {1})
        self.assertEqual(len(editor._undo_steps), 1)
        editor._select_add_brush()
        self.assertFalse(send(Qt.AltModifier))
        self.assertTrue(send(Qt.ControlModifier, kind=QEvent.ShortcutOverride))
        self.assertEqual(editor._erase_ids, {1})
        self.assertTrue(send(Qt.ControlModifier))
        self.assertEqual(editor._erase_ids, set())
        np.testing.assert_array_equal(editor._mask_lyr.data, editor._active_mask)
        self.assertTrue(send(Qt.ControlModifier | Qt.ShiftModifier))
        self.assertEqual(editor._erase_ids, {1})
        self.stroke(editor._add_lyr, [(21, 21)])
        editor._select_eraser()
        self.assertTrue(send(Qt.ControlModifier))
        self.assertFalse(editor._add_lyr.native.any())
        self.assertEqual(editor._erase_ids, {1})
        self.assertTrue(send(Qt.MetaModifier if sys.platform == "darwin" else Qt.ControlModifier))
        self.assertEqual(editor._erase_ids, set())
        self.assertTrue(send(Qt.ControlModifier, Qt.Key_Y))
        self.assertTrue(send(Qt.ControlModifier, Qt.Key_Y))
        self.assertTrue(editor._add_lyr.native[21, 21])
        self.assertTrue(send(Qt.ControlModifier))
        self.stroke(editor._erase_lyr, [(21, 55)])
        editor._redo_edit()
        self.assertFalse(editor._add_lyr.native.any())
        self.assertEqual(editor._erase_ids, {1, 2})

    def test_removal_undo_is_per_drag_and_cannot_escape_save_or_image_change(self):
        editor = self.edit_session()
        self.stroke(editor._erase_lyr, [(20, 20), (20, 55)])
        self.assertEqual(editor._erase_ids, {1, 2})
        editor._undo_edit()
        self.assertFalse(editor._erase_ids)
        self.assertTrue(editor._save_current())
        folder = Path(editor.samples[0]["mask"]).parent
        self.assertFalse((folder / "_manual_deletions_ch0.tsv").exists())
        editor._load_sample(0)
        editor._redo_edit()
        self.assertFalse(editor._erase_ids)
        self.stroke(editor._erase_lyr, [(20, 20)])
        self.assertTrue(editor._save_current())
        self.assertFalse(editor._undo_steps)
        editor._undo_edit()
        self.assertEqual(set(np.unique(editor._mask_lyr.data)), {0, 2})
        self.assertEqual(len((folder / "_manual_deletions_ch0.tsv").read_text().splitlines()), 2)

    def test_plain_tab_cycles_the_bulk_palette_on_the_canvas(self):
        from qtpy.QtCore import QEvent, QObject, Qt
        from qtpy.QtGui import QKeyEvent

        canvas = QObject()
        editor = RoiEditorApp.__new__(RoiEditorApp)
        editor.viewer = SimpleNamespace(
            window=SimpleNamespace(_qt_viewer=SimpleNamespace(canvas=SimpleNamespace(native=canvas))),
            layers=SimpleNamespace(selection=SimpleNamespace(active=None)),
        )
        editor._add_lyr = SimpleNamespace(selected_label=1)
        editor._erase_lyr = object()
        editor._add_btn = editor._erase_btn = editor._tool_hint = None
        editor._colour_btns = {label: Mock() for label in (1, 2, 3)}
        for label, button in editor._colour_btns.items():
            button.click.side_effect = lambda lv=label: editor._set_brush_colour(lv)
        editor._setup_canvas_pan()

        def send(kind=QEvent.KeyPress, mods=Qt.NoModifier, repeat=False):
            event = QKeyEvent(kind, Qt.Key_Tab, mods, "", repeat)
            return editor._canvas_pan_filter.eventFilter(canvas, event)

        self.assertTrue(send(QEvent.ShortcutOverride))
        self.assertFalse(send(mods=Qt.ControlModifier))
        self.assertFalse(send(mods=Qt.ShiftModifier))
        self.assertTrue(send(repeat=True))
        self.assertEqual(editor._add_lyr.selected_label, 1)
        for expected in (2, 3, 1):
            self.assertTrue(send())
            self.assertEqual(editor._add_lyr.selected_label, expected)
            self.assertIs(editor.viewer.layers.selection.active, editor._add_lyr)
            for label, button in editor._colour_btns.items():
                button.setChecked.assert_called_with(label == expected)

    def test_grid_divides_native_pixel_edges_even_on_large_rectangular_images(self):
        vertical, horizontal = _grid_segments(4201, 907, 5, 5)
        self.assertEqual(vertical.shape, (8, 2))
        self.assertEqual(horizontal.shape, (8, 2))
        np.testing.assert_allclose(vertical[:2], [[180.9, -.5], [180.9, 4200.5]], atol=.001)
        np.testing.assert_allclose(horizontal[-2:], [[-.5, 3360.3], [906.5, 3360.3]], atol=.001)
        for axis in _grid_segments(80000, 120000, 100, 100):
            self.assertEqual(axis.shape, (198, 2))

    def test_grid_columns_and_rows_are_independent(self):
        vertical, horizontal = _grid_segments(300, 800, columns=8, rows=3)
        self.assertEqual(vertical.shape, (14, 2))
        self.assertEqual(horizontal.shape, (4, 2))
        np.testing.assert_array_equal(vertical[::2, 0], np.arange(100, 800, 100) - .5)
        np.testing.assert_array_equal(horizontal[::2, 1], [99.5, 199.5])
        np.testing.assert_array_equal(_grid_segments(300, 800, 8, 100)[0], vertical)
        np.testing.assert_array_equal(_grid_segments(300, 800, 2, 3)[1], horizontal)

    def test_review_pan_consumes_right_and_shift_left_gestures_only(self):
        from qtpy.QtCore import QEvent, QObject, QPointF, Qt
        from qtpy.QtGui import QMouseEvent

        canvas = QObject()
        viewer = SimpleNamespace(
            window=SimpleNamespace(_qt_viewer=SimpleNamespace(canvas=SimpleNamespace(native=canvas))),
            camera=SimpleNamespace(center=(0, 100, 200), zoom=2),
        )
        editor = RoiEditorApp.__new__(RoiEditorApp)
        editor.viewer = viewer
        editor._setup_canvas_pan()

        def send(kind, x, y, button, buttons, mods):
            event = QMouseEvent(kind, QPointF(x, y), button, buttons, mods)
            return editor._canvas_pan_filter.eventFilter(canvas, event)

        for button, mods in ((Qt.RightButton, Qt.NoModifier), (Qt.LeftButton, Qt.ShiftModifier)):
            viewer.camera.center = (0, 100, 200)
            self.assertTrue(send(QEvent.MouseButtonPress, 10, 15, button, button, mods))
            self.assertTrue(send(QEvent.MouseMove, 22, 7, Qt.NoButton, button, mods))
            self.assertEqual(viewer.camera.center, (0, 104, 194))
            self.assertTrue(send(QEvent.MouseMove, 30, 11, Qt.NoButton, button, Qt.NoModifier))
            self.assertTrue(send(QEvent.MouseButtonRelease, 30, 11, button, Qt.NoButton, Qt.NoModifier))
            self.assertEqual(viewer.camera.center, (0, 102, 190))
            self.assertEqual(viewer.camera.zoom, 2)
            self.assertFalse(send(QEvent.MouseButtonPress, 2, 4, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
            self.assertFalse(send(QEvent.MouseMove, 5, 9, Qt.NoButton, Qt.LeftButton, Qt.ShiftModifier))
            self.assertFalse(send(QEvent.MouseButtonRelease, 5, 9, Qt.LeftButton, Qt.NoButton, Qt.NoModifier))

        send(QEvent.MouseButtonPress, 10, 15, Qt.RightButton, Qt.RightButton, Qt.NoModifier)
        editor._canvas_pan_filter.eventFilter(canvas, QEvent(QEvent.FocusOut))
        self.assertFalse(send(QEvent.MouseButtonPress, 2, 4, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))

    def test_preview_downsamples_only_above_4096_on_either_axis(self):
        for h, w, stride in [
            (1024, 1024, 1), (1024, 4096, 1), (4096, 4096, 1),
            (1024, 4097, 2), (4097, 1024, 2), (8988, 8356, 2),
        ]:
            with self.subTest(shape=(h, w)):
                self.assertEqual(_display_scale(h, w), stride)

    def stroke(self, layer, points, button=1):
        event = SimpleNamespace(type="mouse_press", button=button, position=points[0])
        drag = left_draw(layer, event)
        if next(drag, "done") == "done":
            return
        for point in points[1:]:
            event.type, event.position = "mouse_move", point
            next(drag)
        event.type = "mouse_release"
        self.assertEqual(next(drag, "done"), "done")

    def make_brush(self, width=1):
        layer = NativeBrushLabels(
            (113, 121), np.int32, name="test", autofill_enclosed=True
        )
        layer.brush_size = width
        layer.mode = "paint"
        return layer

    def test_closed_loop_undo_redo_and_protected_cells(self):
        layer = self.make_brush()
        layer.native[41, 44] = 2
        layer.existing_labels = np.zeros_like(layer.native)
        layer.existing_labels[41, 45] = 8
        before = layer.native.copy()
        self.stroke(layer, [(25, 20), (25, 70), (60, 70), (60, 20), (25, 20)])
        expected = before.copy()
        expected[25:61, 20:71] = 1
        expected[41, 44:46] = [2, 0]
        np.testing.assert_array_equal(layer.native, expected)
        layer.undo()
        np.testing.assert_array_equal(layer.native, before)
        layer.redo()
        np.testing.assert_array_equal(layer.native, expected)

    def test_single_pixel_exit_and_corner_gap_are_open(self):
        for points, hole in (
            ([(20, 42), (20, 60), (60, 60), (60, 20), (20, 20), (20, 40)], (20, 41)),
            ([(20, 21), (20, 60), (60, 60), (60, 20), (21, 20)], (20, 20)),
            ([(0, 20), (45, 20), (45, 60), (0, 60)], (0, 40)),
        ):
            layer = self.make_brush()
            self.stroke(layer, points)
            self.assertEqual(layer.native[hole], 0)
            self.assertEqual(layer.native[35, 40], 0)

    def test_thin_diagonal_loop_only_fills_when_traced_shut(self):
        start, right, bottom, left = (20, 45), (45, 70), (70, 45), (45, 20)
        for finish, expected in [((22, 43), 0), (start, 1)]:
            layer = self.make_brush()
            self.stroke(layer, [start, right, bottom, left, finish])
            self.assertEqual(layer.native[45, 45], expected)

    def test_only_newly_closed_outline_is_filled(self):
        layer = self.make_brush(3)
        layer.autofill_enclosed = False
        self.stroke(layer, [(32, 32), (32, 40), (40, 40), (40, 32), (32, 32)])
        self.assertEqual(layer.native[36, 36], 0)
        layer.autofill_enclosed = True
        self.stroke(layer, [(20, 20), (20, 60), (60, 60), (60, 20)])
        self.assertEqual(layer.native[50, 50], 0)
        self.stroke(layer, [(60, 20), (20, 20)])
        self.assertEqual(layer.native[50, 50], 1)
        self.assertEqual(layer.native[36, 36], 0)
        layer.undo()
        self.assertEqual(layer.native[50, 50], 0)
        self.assertEqual(layer.native[20, 40], 1)

    def test_turn_off_erase_and_pan(self):
        square = [(22, 22), (22, 64), (64, 64), (64, 22), (22, 22)]
        layer = self.make_brush(5)
        layer.autofill_enclosed = False
        self.stroke(layer, square)
        self.assertEqual(layer.native[43, 43], 0)
        self.assertEqual(layer.native[22, 43], 1)
        layer.autofill_enclosed = True
        layer.mode = "erase"
        self.stroke(layer, square)
        self.assertFalse(layer.native.any())
        layer.mode = "paint"
        self.stroke(layer, square, button=2)
        self.assertFalse(layer.native.any())

    def test_same_native_stroke_across_levels_odd_origin_and_tile_seams(self):
        path = np.array(
            [[499.5, 503.5], [508.5, 510.5], [515.5, 518.5], [508.5, 521.5]]
        )
        native = NativeBrushLabels((609, 603), np.int32, name="tile")
        large = NativeBrushLabels((1033, 4201), np.int32, name="mosaic")
        offset = np.array([101, 2051])
        for layer, delta in ((native, np.zeros(2)), (large, offset)):
            layer.mode = "paint"
            layer.brush_size = 3
            with layer.block_history():
                for a, b in zip(path[:-1], path[1:]):
                    layer._draw(1, a + delta, b + delta)
        expected = native.native.copy()
        self.assertGreater(expected.sum(), 50)
        for level in range(len(large.data)):
            large.data_level = level
            np.testing.assert_array_equal(expected, large.native[101:710, 2051:2654])
        large.undo()
        self.assertFalse(large.native.any())
        large.redo()
        np.testing.assert_array_equal(expected, large.native[101:710, 2051:2654])
        large.reset_canvas((31, 39))
        self.assertEqual(large.native.shape, (31, 39))
        large.undo()
        self.assertFalse(large.native.any())

    def test_brush_and_editing_tools_at_source_grid(self):
        shape = (513, 771)
        source = NativeBrushLabels(shape, np.int32, name="new")
        ref = Labels(np.zeros(shape, dtype=np.int32))
        for layer in (source, ref):
            layer.brush_size = 7
            layer.paint((0, 0), 1)
            layer.paint((512, 770), 2)
            layer.paint_polygon([[28, 29], [38, 24], [30, 40]], 3)
            layer.fill((30, 31), 4)
            layer.preserve_labels = True
            layer.paint((30, 31), 2)
        np.testing.assert_array_equal(source.native, ref.data)
        self.assertEqual(source._get_value((512, 770)), (0, 2))
        source.mode = "erase"
        source.preserve_labels = False
        source.paint((512, 770), 0)
        self.assertEqual(source.native[-1, -1], 0)
        source.undo()
        self.assertEqual(source.native[-1, -1], 2)
        for level in source.data:
            self.assertTrue(level.max() >= 2)

    def test_reopened_legacy_ids_and_external_save_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / "Segmentation"
            sample = run / "legacy"
            sample.mkdir(parents=True)
            raw = np.ones((61, 77), np.uint16)
            mask = np.zeros(raw.shape, np.uint32)
            mask[8:16, 8:16] = 4_000_000_000  # historical square, high valid ID
            tifffile.imwrite(sample / "legacy_split_ch0.tif", raw)
            path = sample / "legacy_predict_original_ch0.tif"
            tifffile.imwrite(path, mask)
            app = RoiEditorApp(str(run), 0)
            app.viewer = Mock()
            app._load_sample(0)
            initial = path.read_bytes()
            self.assertTrue(app._save_current())
            self.assertEqual(initial, path.read_bytes())
            app._add_lyr.brush_size = 1
            app._add_lyr.paint((33, 46), 1)
            self.assertTrue(app._save_current())
            current = tifffile.imread(path)
            self.assertEqual(current[33, 46], 4_000_000_001)
            self.assertEqual(np.count_nonzero(current != mask), 1)
            self.assertTrue(app._save_current())
            app._add_lyr.paint((34, 46), 1)
            newer = path.with_suffix(".new")
            tifffile.imwrite(newer, current)
            os.replace(newer, path)
            self.assertFalse(app._save_current())
            self.assertEqual(app._add_lyr.native[34, 46], 1)
            np.testing.assert_array_equal(tifffile.imread(path), current)

    def test_colour_merge_overlaps_and_exhausted_ids(self):
        old = np.zeros((100, 120), np.uint32)
        old[20:71, 20:71] = 19
        paint = np.zeros_like(old)
        paint[40:43, 12:20] = 1
        paint[42:45, 20:24] = 2
        paint[60, 50] = 2
        result, count, ids = _merge_additions(old, paint, {101})
        self.assertEqual((count, ids), (1, {102}))
        np.testing.assert_array_equal(result[old != 0], old[old != 0])
        np.testing.assert_array_equal(result[paint == 0], old[paint == 0])
        with self.assertRaises(OverflowError):
            _merge_additions(old, paint, {2**32 - 1})

    def test_clipped_strokes_and_enclosure_crossing_a_saved_cell(self):
        layer = self.make_brush()
        old = np.zeros_like(layer.native)
        old[18:40, 40:50] = 7
        layer.existing_labels = old
        self.stroke(layer, [(25, 25), (25, 65), (60, 65), (60, 25), (25, 25)])
        expected = np.zeros_like(old)
        expected[25:61, 25:66] = 1
        expected[old != 0] = 0
        np.testing.assert_array_equal(layer.native, expected)
        layer.undo()
        self.stroke(layer, [(25, 25), (25, 45), (25, 65), (60, 65)])
        self.assertFalse(layer.native[old != 0].any())
        self.assertEqual(layer.native[40, 40], 0)
        self.assertEqual(layer.native[25, 64], 1)
        layer.selected_label = 2
        self.stroke(layer, [(20, 55), (32, 55)])
        self.assertEqual(layer.native[25, 55], 1)
        self.assertEqual(layer.native[26, 55], 2)

    def test_removal_replacement_and_independent_undo_redo(self):
        layer = self.make_brush()
        layer.existing_labels = np.zeros_like(layer.native)
        layer.existing_labels[40:55, 40:55] = 13
        layer.set_removed_ids({13})
        self.stroke(layer, [(47, 32), (47, 60)])
        replacement = layer.native.copy()
        layer.set_removed_ids(set())
        self.assertFalse(layer.native[40:55, 40:55].any())
        layer.undo()
        layer.set_removed_ids({13})
        self.assertFalse(layer.native.any())
        layer.redo()
        np.testing.assert_array_equal(layer.native, replacement)
        layer.set_removed_ids(set())
        layer.set_removed_ids({13})
        np.testing.assert_array_equal(layer.native, replacement)

    def test_save_clips_before_labelling_and_reserves_erased_id(self):
        old = np.zeros((9, 13), np.uint32)
        old[:, 6] = 91
        paint = np.zeros_like(old)
        paint[4, 2:10] = 1
        saved, count, labels = _merge_additions(old, paint)
        self.assertEqual((count, labels), (2, {92, 93}))
        np.testing.assert_array_equal(saved[:, 6], old[:, 6])
        self.assertNotEqual(saved[4, 5], saved[4, 7])
        saved, count, labels = _merge_additions(old, paint, removed_ids={91})
        self.assertEqual((count, labels), (1, {92}))
        np.testing.assert_array_equal(saved == 92, paint != 0)
        self.assertFalse((saved == 91).any())
