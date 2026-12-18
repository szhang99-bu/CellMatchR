"""Connect enabled slide tools to one converter viewer."""

import json
from pathlib import Path
import re
import unicodedata

import numpy as np
from qtpy.QtWidgets import QComboBox, QHBoxLayout, QMessageBox, QPushButton, QWidget

from .file_paths import filesystem_path, write_json_atomically
from .plugin_manager import PluginSession, PluginStore
from .slide_tool_api import SlideScene, SlideToolContext

_COLUMN = "cellmatchr_plugin_roi"
_session = None


def scene_snapshot(app):
    pixels = app.overview.view()
    pixels.flags.writeable = False
    width, height = app.scene.size
    full_pixel_um = None
    try:
        sx, sy = app.scene.resolution  # SlideIO uses meters per full-resolution pixel.
        sizes = (float(sy) * 1e6, float(sx) * 1e6)
        if all(np.isfinite(sizes)) and min(sizes) > 0:
            full_pixel_um = sizes
    except (AttributeError, TypeError, ValueError, RuntimeError):
        pass
    return SlideScene((app.vsi_path, app.scene_id), pixels,
                      (pixels.shape[0] / height, pixels.shape[1] / width),
                      full_pixel_um, app.brightfield)


def _safe_name(value):
    name = unicodedata.normalize("NFC", str(value))
    name = re.sub(r"[<>:\"/\\|?*\x00-\x1f]", "_", name).strip(" .")
    if not name or len(name.encode("utf-8")) > 100:
        raise ValueError("Use a nonempty ROI name of at most 100 UTF-8 bytes.")
    return name


def plugin_roi_sources(layer):
    return list(layer.features[_COLUMN]) if _COLUMN in layer.features else [""] * len(layer.data)


def add_named_rois(app, plugin, key, rois):
    if scene_snapshot(app).key != key:
        raise ValueError("The section changed. Match the current section before adding ROIs.")
    layer = app.shapes
    sources = plugin_roi_sources(layer)
    existing = {(item["plugin"], item["id"]) for item in map(json.loads, filter(None, sources))}
    polygons, names, colors, added = [], [], [], []
    height, width = app.overview.shape[:2]
    for roi in rois:
        if not isinstance(roi.id, str) or not roi.id.strip():
            raise ValueError("Each plugin ROI must have a stable ID.")
        identity = (plugin["id"], roi.id)
        if identity in existing:
            continue
        xy = np.asarray(roi.polygon_yx, dtype=float)
        if (xy.ndim != 2 or xy.shape[1:] != (2,) or len(xy) < 3
                or not np.isfinite(xy).all() or np.any(xy < 0)
                or np.any(xy > (height - 1, width - 1))):
            raise ValueError(f"ROI {roi.name} extends outside the section or has invalid vertices.")
        y, x = xy.T
        if abs(x @ np.roll(y, 1) - y @ np.roll(x, 1)) < 1:
            raise ValueError(f"ROI {roi.name} has no measurable area.")
        color = (app._pick_roi_color(len(sources) + len(polygons)) if roi.color is None
                 else tuple(float(value) for value in roi.color))
        if len(color) != 4 or not all(0 <= value <= 1 for value in color):
            raise ValueError(f"ROI {roi.name} has an invalid RGBA color.")
        names.append(_safe_name(roi.name))
        colors.append(color)
        polygons.append(xy)
        added.append(json.dumps({"plugin": plugin["id"], "version": plugin["version"],
                                 "id": roi.id, "metadata": roi.provenance}, allow_nan=False))
        existing.add(identity)
    if not polygons:
        return 0
    current_names, current_colors = app.roi_names[:], app.roi_colors[:]
    if len(current_names) != len(sources) or len(current_colors) != len(sources):
        raise ValueError("The converter ROI names are out of sync. Refresh the ROI list before adding regions.")
    layer.add(polygons, shape_type="polygon")
    features = layer.features.copy()
    features[_COLUMN] = sources + added
    layer.features = features
    layer.feature_defaults = {_COLUMN: ""}
    app.roi_names = current_names + names
    app.roi_colors = current_colors + colors
    app._sync_roi_ui()
    app._ensure_roi_on_top()
    return len(added)


def write_plugin_exports(app, exports, tag):
    sources = plugin_roi_sources(app.shapes)
    rows = []
    for entry in exports:
        index = entry["roi_idx"]
        if not sources[index]:
            continue
        path = Path(entry["tiff_path"])
        name = app.roi_names[index].strip()
        suffix = f"_{name}" if name else ""
        mask = Path(app.mask_dir) / f"{app._export_base}_slice{app.scene_id + 1:02d}_roi{index + 1:02d}{suffix}_mask_overview.tif"
        origin = json.loads(sources[index])
        rows.append({**origin, "name": name, "image": path.name, "mask": mask.name if Path(filesystem_path(mask)).is_file() else None,
                     "polygon_yx": app._get_polygon_by_index(index).tolist(),
                     "crop_xywh": entry["crop_xywh"]})
    path = Path(app.intermediate_dir) / f"{tag}{app._export_base}_slice{app.scene_id + 1:02d}_plugin_rois.json"
    if rows or Path(filesystem_path(path)).is_file():
        write_json_atomically(path, {"schema": 1, "slide": app.vsi_path, "scene": app.scene_id, "rois": rows})


class SlideTools:
    def __init__(self, app):
        global _session
        self.app = app
        self.tools = {}
        if _session is None:
            _session = PluginSession(PluginStore())
        self.records = _session.records
        if not self.records:
            return
        panel = QWidget(app._tools_panel_ref)
        row = QHBoxLayout(panel)
        self.choice = QComboBox()
        for plugin, record in self.records.items():
            self.choice.addItem(record["name"], plugin)
        button = QPushButton("Open tool")
        button.clicked.connect(self.open_tool)
        row.addWidget(self.choice, 1)
        row.addWidget(button)
        app._tools_panel_ref.layout().insertWidget(0, panel)

    def open_tool(self):
        plugin_id = self.choice.currentData()
        try:
            if plugin_id in self.tools:
                _, dock = self.tools[plugin_id]
                dock.show()
                dock.raise_()
                return
            plugin, factory = _session.factory(plugin_id)
            context = SlideToolContext(self.app.viewer, lambda: scene_snapshot(self.app),
                                       lambda key, rois: add_named_rois(self.app, plugin, key, rois))
            widget = factory(context)
            if not isinstance(widget, QWidget):
                raise ValueError("A slide tool entry point must return a Qt widget.")
            dock = self.app.viewer.window.add_dock_widget(widget, name=f"Plugin · {plugin['name']}", area="right")
            self.tools[plugin_id] = (widget, dock)
            dock.destroyed.connect(lambda *_: self._forget_tool(plugin_id))
        except Exception as error:
            QMessageBox.warning(None, "Could not open slide tool", f"{plugin_id}\n{error}")

    def scene_changed(self):
        for widget, _ in tuple(self.tools.values()):
            callback = getattr(widget, "on_scene_changed", None)
            if callback:
                try:
                    callback()
                except Exception as error:
                    print(f"Slide tool could not reset: {error}", flush=True)

    def _forget_tool(self, plugin_id):
        item = self.tools.pop(plugin_id, None)
        if item is not None:
            widget, _ = item
            try:
                callback = getattr(widget, "on_tool_closed", None)
                if callback:
                    callback()
                widget.deleteLater()
            except Exception as error:
                print(f"Slide tool could not close: {error}", flush=True)
