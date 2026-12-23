"""
roi_editor.py
=============
Napari-based pre-validation ROI editor for CellMatchR.

Opens a napari viewer for every sample in a segmentation folder so you can
paint any cells the model missed before running the validator.  Each
disconnected brush region is automatically treated as a separate ROI.
Press Tab to switch brush colours between touching cells.

Test mode  (--test-mode)
    Does NOT write to the original mask TIF.  Instead:
      • Saves a DEBUG_<mask_name>.tif next to the original
      • Saves a DEBUG_<sample>_review.png with new ROIs highlighted in yellow
      • Prints a before/after ROI count comparison to the terminal
      • Processes only the first image — stops after one test save

Normal mode  (default)
    Saves the edited mask at the existing prediction path for compatibility.
    Before the first edit, keeps an untouched prediction baseline beside it.
    Erased predictions are recorded as ARTIFACT in the deletion log.

Launched from the CellMatchR launcher (Step 4 → "Review Segmented Images").
Can also be run standalone:

    python roi_editor.py --seg-folder /path/to/Segmentation/run --channel 2
    python roi_editor.py --seg-folder /path/to/Segmentation/run --channel 2 --test-mode
"""

import argparse
import csv
import os
import shutil
import sys
import tempfile
from collections import deque
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import find_objects
from skimage.measure import label as connected_components

if __package__:
    from .channel_checks import blocked_samples
    from .config import load_project_config
    from .file_paths import filesystem_path, matching_paths, prediction_channel, read_tiff
    from .slide_signal import brightfield_source, preview_is_brightfield, read_run_progress
    from .slide_tiff import TiffSlide
    from .validation_state import (finalize_if_ready, repair_id_history, save_edited_mask,
                                   prediction_baseline_path as _prediction_baseline_path)
    from .sidecar_input import install_sidecar_controls, pan_viewer_camera
else:
    from channel_checks import blocked_samples
    from config import load_project_config
    from file_paths import filesystem_path, matching_paths, prediction_channel, read_tiff
    from slide_signal import brightfield_source, preview_is_brightfield, read_run_progress
    from slide_tiff import TiffSlide
    from validation_state import (finalize_if_ready, repair_id_history, save_edited_mask,
                                  prediction_baseline_path as _prediction_baseline_path)
    from sidecar_input import install_sidecar_controls, pan_viewer_camera

# Keep confocal fields and mosaics up to this longest side at native resolution.
# Larger fields use a fixed 2x overview. The brush always uses source pixels.
DISPLAY_MAX = 4096


def _display_scale(h: int, w: int) -> int:
    return 1 if max(h, w) <= DISPLAY_MAX else 2


def _grid_segments(height: int, width: int, columns: int, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """Return vertical and horizontal line endpoints on the original image grid."""
    vertical = np.empty((columns - 1, 2, 2), dtype=np.float32)
    horizontal = np.empty((rows - 1, 2, 2), dtype=np.float32)
    vertical[:, :, 0] = np.arange(1, columns)[:, None] * (width / columns)
    vertical[:, :, 1] = (0, height)
    horizontal[:, :, 0] = (0, width)
    horizontal[:, :, 1] = np.arange(1, rows)[:, None] * (height / rows)
    # Integer coordinates are pixel centres. Draw from edge to edge.
    return vertical.reshape(-1, 2) - 0.5, horizontal.reshape(-1, 2) - 0.5


def _downsample(arr: np.ndarray, s: int) -> np.ndarray:
    """Stride-based downsample (nearest-neighbour, no blending — safe for labels)."""
    if s == 1:
        return arr
    return arr[::s, ::s]


# ── File-finding helpers ─────────────────────────────────────────────────────

def _find_raw(sample_dir: str, channel: int) -> str | None:
    for pat in (f"*_split_ch{channel}.tif", f"*_split_ch{channel}.TIF"):
        hits = matching_paths(sample_dir, pat)
        if hits:
            return hits[0]
    return None


def _find_mask(sample_dir: str, channel: int) -> str | None:
    skip = ("coverage", "combined", "debug", "unfiltered")
    for pat in (
        f"*_predict_original_ch{channel}*.tif",
        f"*_predict_original_ch{channel}*.TIF",
    ):
        candidates = [
            p for p in sorted(matching_paths(sample_dir, pat))
            if prediction_channel(p) == channel
            and not any(k in os.path.basename(p).lower() for k in skip)
        ]
        if candidates:
            return candidates[-1]
    return None


def _find_samples(seg_folder: str, channel: int) -> list[dict]:
    blocked = blocked_samples(seg_folder)
    dirs = sorted([
        os.path.join(seg_folder, d)
        for d in os.listdir(seg_folder)
        if os.path.isdir(os.path.join(seg_folder, d))
        and d not in blocked and not d.startswith((".", "DEBUG"))
    ])
    out = []
    for d in dirs:
        raw  = _find_raw(d, channel)
        mask = _find_mask(d, channel)
        if raw and mask:
            out.append({"name": os.path.basename(d), "path": d,
                        "raw": raw, "mask": mask})
    return out


def _read_color_background(path, shape, stride):
    """Keep original color and sample the same pixels as the display mask."""
    slide = TiffSlide(path)
    try:
        scene = slide.get_scene(0)
        if scene.size != (shape[1], shape[0]) or scene.num_channels not in (3, 4):
            return None
        return scene.read_strided(stride)[..., :3]
    finally:
        slide.close()


# ── Core merge logic ─────────────────────────────────────────────────────────

def _merge_additions(existing: np.ndarray, additions: np.ndarray,
                     reserved_ids: set[int] | None = None,
                     removed_ids: set[int] | None = None,
                     ) -> tuple[np.ndarray, int, set[int]]:
    """
    Separate every disconnected painted blob into its own ROI.

    Crucially, this runs connected-components INDEPENDENTLY for each
    label value (colour).  That means two cells painted in different
    colours that are physically touching will always become separate
    ROIs — which is exactly the point of having multiple colours.

    Two cells painted in the SAME colour that are touching will be
    merged into one ROI (user should use a different colour in that case).

    Remove explicitly erased objects first. Clip each colour to available
    pixels before finding components, so a crossing stroke cannot join
    two cells through an occupied region.

    Returns (new_mask, n_added, new_ids).
    """
    if additions.shape != existing.shape:
        raise ValueError("Brush and existing mask must share one native pixel grid")
    new_mask = existing
    if removed_ids:
        new_mask = existing.copy()
        new_mask[np.isin(existing, list(removed_ids))] = 0
    rows = np.flatnonzero(additions.any(axis=1))
    if not len(rows):
        return new_mask, 0, set()
    cols = np.flatnonzero(additions[rows[0]:rows[-1]+1].any(axis=0))
    box = np.s_[rows[0]:rows[-1]+1, cols[0]:cols[-1]+1]
    painted = np.where(new_mask[box] == 0, additions[box], 0)
    if not painted.any():
        return new_mask, 0, set()
    max_id = max(int(existing.max()), max(reserved_ids or {0}))
    new_mask = new_mask.astype(np.uint32, copy=new_mask is existing)
    destination = new_mask[box]
    new_ids = set()
    added = 0
    for value in np.unique(painted):
        if value == 0:
            continue
        components = connected_components(painted == value, connectivity=2)
        for number, bounds in enumerate(find_objects(components), 1):
            nid = max_id + added + 1
            if nid > np.iinfo(np.uint32).max:
                raise OverflowError("No unused object IDs remain in this TIFF")
            destination[bounds][components[bounds] == number] = nid
            new_ids.add(nid)
            added += 1
    return new_mask, added, new_ids


def _remove_touched_objects(mask: np.ndarray, predicted: np.ndarray,
                            erase_strokes: np.ndarray) -> tuple[np.ndarray, set[int]]:
    """Remove complete predicted objects touched by the erase brush."""
    if mask.shape != predicted.shape or mask.shape != erase_strokes.shape:
        raise ValueError("Erase strokes and prediction mask must have the same shape")
    touched = {int(v) for v in np.unique(predicted[erase_strokes > 0]) if v > 0}
    if not touched:
        return mask, set()
    result = mask.copy()
    result[np.isin(result, list(touched))] = 0
    return result, touched


def _preserve_prediction_baseline(mask_path: str, channel: int, *, known_predictions=None) -> str:
    """Copy the prediction once before editing; later edits never replace it."""
    baseline = _prediction_baseline_path(mask_path, channel)
    if os.path.exists(baseline):
        if not os.path.isfile(baseline) or os.path.getsize(baseline) == 0:
            raise OSError(f"Prediction baseline is incomplete: {baseline}")
        return baseline
    fd, staging = tempfile.mkstemp(prefix=".prediction_baseline_", suffix=".tif",
                                   dir=os.path.dirname(mask_path))
    os.close(fd)
    try:
        if known_predictions is None:
            shutil.copy2(mask_path, staging)
        else:
            tifffile.imwrite(filesystem_path(staging), known_predictions, compression="lzw")
        os.replace(staging, baseline)
    finally:
        if os.path.exists(staging):
            os.unlink(staging)
    return baseline


def _logged_editor_ids(sample_dir: str, channel: int, kind: str) -> set[int]:
    """Read added or erased object IDs from current and older editor logs."""
    seen = set()
    path = os.path.join(sample_dir, f"_manual_{kind}_ch{channel}.tsv")
    if not os.path.isfile(path):
        return seen
    with open(path, newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            try:
                seen.add(int(row["label_id"]))
            except (KeyError, TypeError, ValueError):
                continue
    return seen


def _previous_editor_ids(sample_dir: str, channel: int) -> set[int]:
    """Avoid reusing IDs that were already added or marked as artifacts."""
    repaired, retired = repair_id_history(sample_dir, channel)
    return (repaired | retired | _logged_editor_ids(sample_dir, channel, "additions") |
            _logged_editor_ids(sample_dir, channel, "deletions"))


def _model_prediction_mask(mask_path: str, channel: int,
                           current: np.ndarray) -> np.ndarray:
    """Return only still-present model predictions for the removal brush."""
    baseline_path = _prediction_baseline_path(mask_path, channel)
    predicted = (read_tiff(baseline_path) if os.path.isfile(baseline_path)
                 else current)
    if predicted.shape != current.shape:
        raise ValueError("Prediction baseline shape differs from the active mask")
    predicted = predicted.copy()
    added = _logged_editor_ids(os.path.dirname(mask_path), channel, "additions")
    repaired, retired = repair_id_history(os.path.dirname(mask_path), channel)
    added |= repaired | retired
    original_ids = {int(value) for value in np.unique(current) if value > 0} - added
    predicted[~np.isin(predicted, list(original_ids))] = 0
    if added:
        predicted[np.isin(current, list(added))] = 0
    return predicted


# ── Debug PNG ────────────────────────────────────────────────────────────────

def _save_debug_png(raw_path: str,
                    existing: np.ndarray,
                    new_mask: np.ndarray,
                    new_ids: set[int],
                    png_path: str) -> None:
    """
    Save an overlay PNG where:
      • Raw image  → grayscale background
      • Existing ROIs → soft blue-ish tint (semi-transparent)
      • New ROIs   → solid bright yellow (clearly different)
      • Legend in bottom-right corner
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    raw = read_tiff(raw_path).astype(np.float32)
    lo, hi = np.percentile(raw, (1, 99))
    raw_norm = np.clip((raw - lo) / max(hi - lo, 1e-6), 0, 1)

    # Build RGB from grayscale
    rgb = np.stack([raw_norm, raw_norm, raw_norm], axis=-1)

    # Existing ROIs — soft cyan tint
    existing_mask = (existing > 0) & (~np.isin(existing, list(new_ids)))
    rgb[existing_mask] = rgb[existing_mask] * 0.5 + np.array([0.2, 0.6, 0.9]) * 0.5

    # New ROIs — bright yellow
    new_mask_px = np.isin(new_mask, list(new_ids))
    rgb[new_mask_px] = rgb[new_mask_px] * 0.2 + np.array([1.0, 0.95, 0.0]) * 0.8

    fig, ax = plt.subplots(figsize=(14, 10))
    ax.imshow(rgb)
    ax.axis("off")

    n_existing = len(np.unique(existing)) - 1  # subtract background
    n_new      = len(new_ids)

    patches = [
        mpatches.Patch(color=(0.2, 0.6, 0.9),
                       label=f"Existing ROIs  ({n_existing})"),
        mpatches.Patch(color=(1.0, 0.95, 0.0),
                       label=f"New ROIs added  ({n_new})"),
    ]
    ax.legend(handles=patches, loc="lower right", fontsize=11,
              framealpha=0.8, facecolor="#111111",
              labelcolor="white", edgecolor="none")

    fig.suptitle(
        f"ROI Editor — test mode preview\n"
        f"Before: {n_existing} ROIs   →   After: {n_existing + n_new} ROIs   "
        f"(+{n_new} added)",
        fontsize=12, color="white",
    )
    fig.patch.set_facecolor("#1e1e2e")
    fig.tight_layout(pad=0.5)
    fig.savefig(png_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


# ── Brush colour palette ────────────────────────────────────────────────────
# Three visually distinct colours the user can switch between for adjacent cells.
# Each entry:  (label_value, napari_colour_name, hex_for_qt_button, display_name)
BRUSH_COLOURS = [
    (1, "yellow",  "#e6d800", "Yellow"),
    (2, "cyan",    "#00e5e5", "Cyan"),
    (3, "magenta", "#e500e5", "Magenta"),
]


# ── Main application ──────────────────────────────────────────────────────────

class RoiEditorApp:
    """
    Napari viewer with a navigation dock panel.

    Layers
    ------
    Raw Image      — original brightfield color or the split channel (read-only)
    Existing ROIs  — current prediction mask (read-only, for reference)
    Add ROIs here  — empty labels layer the user paints on
    """

    DEFAULT_BRUSH_SIZE = 7
    REGION_OUTLINE_RGBA = (56, 228, 237, 255)

    def __init__(self, seg_folder: str, channel: int, test_mode: bool = False):
        self.seg_folder = seg_folder
        self.channel    = channel
        self.test_mode  = test_mode
        self.samples    = _find_samples(seg_folder, channel)
        self._project_folder = Path(seg_folder).parent
        settings = load_project_config(str(self._project_folder)) or {}
        record = read_run_progress(seg_folder)
        self._brightfield = preview_is_brightfield(record, settings)
        sources = record.get("input_sources")
        self._input_sources = sources if isinstance(sources, dict) else {}
        self._input_folder = settings.get("input_root_folder") or ""
        self.idx        = 0
        self._test_done    = False     # flips True after first test-mode save

        # Per-sample display state (set in _load_sample)
        self._scale     = 1           # display stride for current sample
        self._orig_h    = 0           # full-res height
        self._orig_w    = 0           # full-res width

        # napari layer handles
        self.viewer    = None
        self._raw_lyr  = None
        self._mask_lyr = None
        self._add_lyr  = None
        self._erase_lyr = None
        self._base_display_mask = None
        self._erase_ids = set()
        self._undo_steps = deque()
        self._redo_steps = deque()

        # Qt widgets (set in _build_dock)
        self._prog_lbl   = None
        self._sample_lbl = None
        self._status_lbl = None
        self._save_btn   = None     # stored so we can disable it in test mode
        self._skip_btn   = None     # stored so we can disable after all reviewed
        self._finish_btn = None
        self._colour_btns: dict = {}  # label_value → QPushButton
        self._add_btn = None
        self._tool_hint = None
        self._autofill_enclosed = True
        self._autofill_box = None
        self._erase_btn = None
        self._sidecar_controls = None
        self._grid_lines = None
        self._grid_box = None

    # ── Entry point ──────────────────────────────────────────────────────────

    def run(self) -> None:
        import napari
        title = "CellMatchR — ROI Editor  [TEST MODE]" if self.test_mode \
                else "CellMatchR — ROI Editor"
        print("[roi_editor] Creating napari viewer...")
        self.viewer = napari.Viewer(title=title)
        self.viewer.bind_key("H", self._toggle_prediction_visibility)
        self.viewer.bind_key("T", self._toggle_correction_tool)
        print("[roi_editor] Loading first sample...")
        self._load_sample(self.idx)
        print("[roi_editor] Building dock panel...")
        self.viewer.window.add_dock_widget(
            self._build_dock(), name="Navigation", area="right"
        )
        self._setup_canvas_pan()
        try:
            self._sidecar_controls = install_sidecar_controls(
                self.viewer, self._toggle_correction_tool
            )
        except (ImportError, AttributeError, TypeError, RuntimeError) as exc:
            print(f"[roi_editor] Sidecar controls unavailable: {exc}")
        napari.run()

    def _setup_canvas_pan(self) -> None:
        from qtpy.QtCore import QEvent, QObject, Qt

        viewer = self.viewer
        canvas = viewer.window._qt_viewer.canvas.native
        cycle_colour = self._cycle_brush_colour
        editor = self
        # Qt normally maps Command to Control on macOS. Accept the physical
        # Control key there too. Leave unrelated modifiers to the viewer.
        controls = (Qt.ControlModifier, Qt.MetaModifier) if sys.platform == "darwin" else (Qt.ControlModifier,)
        shifted = tuple(mod | Qt.ShiftModifier for mod in controls)

        class CanvasPanFilter(QObject):
            # Consume the whole gesture before napari's brush or camera receives
            # its press. Releasing Shift early must never paint the tail of a pan.
            button = Qt.NoButton

            def eventFilter(self, watched, event):
                kind = event.type()
                if kind in (QEvent.ShortcutOverride, QEvent.KeyPress):
                    key, mods = event.key(), event.modifiers()
                    undo = key == Qt.Key_Z and mods in controls
                    redo = (key == Qt.Key_Z and mods in shifted) or (key == Qt.Key_Y and mods in controls)
                    if undo or redo:
                        event.accept()
                        if kind == QEvent.KeyPress and not event.isAutoRepeat():
                            if redo:
                                editor._redo_edit()
                            else:
                                editor._undo_edit()
                        return True
                # Qt normally consumes Tab for focus traversal before napari
                # sees it. Intercept only plain Tab on the drawing canvas.
                if (kind in (QEvent.ShortcutOverride, QEvent.KeyPress)
                        and event.key() == Qt.Key_Tab and event.modifiers() == Qt.NoModifier):
                    event.accept()
                    if kind == QEvent.KeyPress and not event.isAutoRepeat():
                        cycle_colour()
                    return True
                if kind in (QEvent.FocusOut, QEvent.Hide, QEvent.UngrabMouse):
                    self.button = Qt.NoButton
                elif kind in (QEvent.MouseButtonPress, QEvent.MouseButtonDblClick):
                    if self.button != Qt.NoButton:
                        return True
                    shift_drag = event.button() == Qt.LeftButton and event.modifiers() == Qt.ShiftModifier
                    if event.button() == Qt.RightButton or shift_drag:
                        self.button = event.button()
                        self.previous = event.pos()
                        return True
                elif kind == QEvent.MouseMove and self.button != Qt.NoButton:
                    if event.buttons() & self.button:
                        current = event.pos()
                        delta = current - self.previous
                        self.previous = current
                        pan_viewer_camera(viewer, delta.x(), delta.y(), flipped=True)
                        return True
                    self.button = Qt.NoButton
                elif kind == QEvent.MouseButtonRelease and self.button != Qt.NoButton:
                    if event.button() == self.button:
                        self.button = Qt.NoButton
                    return True
                return False

        self._canvas_pan_filter = CanvasPanFilter(canvas)
        canvas.installEventFilter(self._canvas_pan_filter)

    # ── Dock widget ──────────────────────────────────────────────────────────

    @staticmethod
    def _shortcut_panel():
        """Keep keyboard, mouse and Sidecar gestures on the same two columns."""
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QFrame, QGridLayout, QLabel

        panel = QFrame()
        panel.setObjectName("roiShortcuts")
        panel.setStyleSheet(
            "#roiShortcuts { background:#20232b; border-radius:6px; }"
            "#roiShortcuts QLabel { background:transparent; color:#e2e6ee; font-size:11px; }"
            "#roiShortcuts QLabel[role=key] { background:#363d49; color:#f2f5fb; "
            "font-weight:bold; border-radius:3px; padding:2px 5px; }"
            "#roiShortcuts QLabel[role=heading] { color:#a7c8fa; font-weight:bold; }"
        )
        grid = QGridLayout(panel)
        grid.setContentsMargins(9, 8, 9, 8)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(3)
        grid.setColumnStretch(1, 1)

        def section(title, rows):
            heading = QLabel(title)
            heading.setProperty("role", "heading")
            grid.addWidget(heading, grid.rowCount() if grid.count() else 0, 0, 1, 2)
            for keys, action in rows:
                row = grid.rowCount()
                shortcut = QLabel(keys)
                shortcut.setProperty("role", "key")
                shortcut.setAlignment(Qt.AlignCenter)
                grid.addWidget(shortcut, row, 0)
                description = QLabel(action)
                description.setWordWrap(True)
                grid.addWidget(description, row, 1)

        # Napari maps Control bindings to Command on macOS.
        mod = "Cmd" if sys.platform == "darwin" else "Ctrl"
        section("Shortcuts", [
            ("T", "Switch Add / Remove"),
            ("Tab", "Next brush colour"),
            ("P", "Paint mode"),
            ("[  /  ]", "Smaller / larger brush"),
            ("H", "Show or hide predictions"),
            (f"{mod}+Z", "Undo add / remove"),
            (f"{mod}+Shift+Z", "Redo add / remove"),
            ("Right-drag\nShift + drag", "Pan the image"),
        ])
        if sys.platform == "darwin":
            section("iPad", [
                ("Double-tap", "Switch tools with Pencil"),
                ("Drag / pinch", "Pan / zoom"),
            ])
        return panel

    def _build_dock(self):
        from qtpy.QtWidgets import (
            QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel, QCheckBox, QSpinBox,
            QSizePolicy, QScrollArea, QFrame,
        )
        from qtpy.QtCore import Qt
        from qtpy.QtGui import QFont

        root = QWidget()
        lay  = QVBoxLayout()
        lay.setSpacing(4)
        root.setLayout(lay)

        # ── Test mode banner ──
        if self.test_mode:
            banner = QLabel("🧪  TEST MODE")
            banner.setAlignment(Qt.AlignCenter)
            banner.setStyleSheet(
                "background:#7c3a00; color:#fab387; font-weight:bold;"
                " font-size:12px; padding:6px; border-radius:4px;"
            )
            lay.addWidget(banner)
            sub = QLabel(
                "Saves to DEBUG_ file only.\n"
                "Processes one image then stops.\n"
                "No changes to original mask."
            )
            sub.setAlignment(Qt.AlignCenter)
            sub.setStyleSheet("color:#fab387; font-size:10px;")
            lay.addWidget(sub)

        # ── Current image ──
        header = QHBoxLayout()
        title = QLabel("ROI Editor")
        title.setFont(QFont("", 13, QFont.Bold))
        header.addWidget(title)
        header.addStretch()
        self._prog_lbl = QLabel()
        self._prog_lbl.setStyleSheet("font-size:11px; font-weight:bold; color:#a7c8fa;")
        header.addWidget(self._prog_lbl)
        lay.addLayout(header)
        class SampleLabel(QLabel):
            """Keep both ends of long slide names visible without widening the dock."""
            def set_sample(self, name):
                self.setToolTip(name)
                self.setText(self.fontMetrics().elidedText(name, Qt.ElideMiddle, self.contentsRect().width()))

            def resizeEvent(self, event):
                super().resizeEvent(event)
                self.set_sample(self.toolTip())

        self._sample_lbl = SampleLabel()
        self._sample_lbl.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self._sample_lbl.setTextFormat(Qt.PlainText)
        self._sample_lbl.setStyleSheet("color:#bec5d1; font-size:11px;")
        lay.addWidget(self._sample_lbl)
        display_tip = QLabel(
            "Adjust <b>contrast limits</b> and <b>gamma</b> on the image layer. "
            "Use consistent contrast limits across images."
        )
        display_tip.setWordWrap(True)
        display_tip.setStyleSheet("font-size:11px; color:#bec5d1;")
        lay.addWidget(display_tip)
        lay.addSpacing(3)

        # Keep the two correction modes visible at the top of the right dock.
        self._add_btn = QPushButton("＋  Add missed cells")
        self._add_btn.setToolTip("Paint a new cell on empty pixels. Use napari’s eraser to edit a new stroke.")
        self._add_btn.setCheckable(True)
        self._add_btn.setChecked(True)
        self._add_btn.setFixedHeight(36)
        self._add_btn.setStyleSheet(
            "QPushButton { background:#285e52; color:white; font-size:12px; "
            "font-weight:bold; border:2px solid transparent; border-radius:5px; }"
            "QPushButton:checked { border-color:#9df5cf; }"
        )
        self._add_btn.clicked.connect(self._select_add_brush)
        lay.addWidget(self._add_btn)

        self._erase_btn = QPushButton("−  Remove saved objects")
        self._erase_btn.setCheckable(True)
        self._erase_btn.setFixedHeight(36)
        self._erase_btn.setToolTip(
            "Touch an existing manual or predicted ROI to remove the whole object. "
            "You can redraw in its place before saving.")
        self._erase_btn.setStyleSheet(
            "QPushButton { background:#9b3546; color:white; font-size:12px; "
            "font-weight:bold; border:2px solid transparent; border-radius:5px; }"
            "QPushButton:checked { border-color:#ffb0bc; }"
        )
        self._erase_btn.clicked.connect(self._select_eraser)
        lay.addWidget(self._erase_btn)

        # ── Colour picker ──
        self._tool_hint = QLabel()
        self._tool_hint.setWordWrap(True)
        self._tool_hint.setStyleSheet("font-size:11px; color:#bec5d1;")
        lay.addSpacing(3)
        lay.addWidget(self._tool_hint)
        self._sync_tool_buttons()

        colour_row = QWidget()
        colour_row_lay = QHBoxLayout()
        colour_row_lay.setContentsMargins(0, 0, 0, 0)
        colour_row_lay.setSpacing(4)
        colour_row.setLayout(colour_row_lay)

        self._colour_btns = {}
        for lv, _napari_name, hex_col, display_name in BRUSH_COLOURS:
            btn = QPushButton(display_name)
            btn.setCheckable(True)
            btn.setChecked(lv == 1)   # yellow selected by default
            btn.setStyleSheet(
                f"QPushButton {{ background:{hex_col}; color:#111; font-weight:bold;"
                f" padding:4px 6px; border-radius:4px; border:2px solid transparent; }}"
                f"QPushButton:checked {{ border:2px solid white; }}"
                f"QPushButton:hover {{ opacity:0.85; }}"
            )
            # Capture lv in default arg to avoid closure issue
            btn.clicked.connect(lambda _, label=lv: self._select_add_brush(label=label))
            colour_row_lay.addWidget(btn)
            self._colour_btns[lv] = btn

        lay.addWidget(colour_row)
        self._autofill_box = QCheckBox("Autofill enclosed shapes")
        self._autofill_box.setChecked(self._autofill_enclosed)
        self._autofill_box.setToolTip(
            "Close an outline and release the brush to fill it. Undo removes the stroke and fill together."
        )
        self._autofill_box.toggled.connect(self._set_autofill_enclosed)
        lay.addWidget(self._autofill_box)

        self._grid_box = QCheckBox("Show dotted grid")
        lay.addWidget(self._grid_box)
        grid_row = QHBoxLayout()
        grid_row.setSpacing(10)
        self._grid_columns = QSpinBox()
        self._grid_rows = QSpinBox()
        for title, field in (("X · Columns", self._grid_columns), ("Y · Rows", self._grid_rows)):
            group = QVBoxLayout()
            group.setSpacing(2)
            label = QLabel(title)
            label.setStyleSheet("font-size:11px; color:#bec5d1;")
            label.setBuddy(field)
            field.setAccessibleName(title)
            field.setRange(2, 100)
            field.setValue(5)
            field.setKeyboardTracking(False)
            field.valueChanged.connect(self._update_grid)
            group.addWidget(label)
            group.addWidget(field)
            grid_row.addLayout(group, 1)
        lay.addLayout(grid_row)
        self._grid_box.toggled.connect(self._update_grid)

        lay.addSpacing(3)
        # On short displays only the reference scrolls. Actions remain reachable.
        shortcuts = QScrollArea()
        shortcuts.setWidgetResizable(True)
        shortcuts.setFrameShape(QFrame.NoFrame)
        shortcuts.setWidget(self._shortcut_panel())
        shortcuts.setMinimumHeight(110)
        shortcuts.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        lay.addWidget(shortcuts)
        self._status_lbl = QLabel()
        self._status_lbl.setWordWrap(True)
        self._status_lbl.setTextFormat(Qt.PlainText)
        self._status_lbl.hide()
        lay.addWidget(self._status_lbl)
        lay.addStretch()

        # ── Buttons ──
        save_label = "Test Save" if self.test_mode else "Save && Next  →"
        self._save_btn = QPushButton(save_label)
        self._save_btn.setStyleSheet(
            "QPushButton { background:#2a7f4f; color:white; font-weight:bold;"
            " padding:6px; border-radius:4px; }"
            "QPushButton:hover { background:#35a264; }"
            "QPushButton:disabled { background:#333; color:#666; }"
        )
        self._save_btn.clicked.connect(self._save_and_next)
        lay.addWidget(self._save_btn)

        if not self.test_mode:
            self._skip_btn = QPushButton("Skip  →")
            self._skip_btn.setStyleSheet(
                "QPushButton { padding:6px; border-radius:4px; }"
                "QPushButton:disabled { background:#333; color:#666; }"
            )
            self._skip_btn.clicked.connect(self._skip)
            prev_btn = QPushButton("←  Previous")
            prev_btn.setStyleSheet("QPushButton { padding:6px; border-radius:4px; }")
            prev_btn.clicked.connect(self._prev)
            navigation = QHBoxLayout()
            navigation.addWidget(prev_btn)
            navigation.addWidget(self._skip_btn)
            lay.addLayout(navigation)

        self._finish_btn = QPushButton("Finish  ✓")
        self._finish_btn.setStyleSheet(
            "QPushButton { background:#444; color:white; padding:6px;"
            " border-radius:4px; }"
            "QPushButton:hover { background:#666; }"
            "QPushButton:disabled { background:#333; color:#888; }"
        )
        self._finish_btn.clicked.connect(self._finish)
        lay.addWidget(self._finish_btn)

        self._refresh_labels()
        return root

    # ── Sample loading ───────────────────────────────────────────────────────

    def _load_background(self, sample, shape):
        if self._brightfield:
            source = brightfield_source(sample["name"], self._project_folder,
                                        self._input_folder, self._input_sources)
            if source:
                try:
                    color = _read_color_background(source, shape, self._scale)
                    if color is not None:
                        return color, True
                except (OSError, ValueError, TypeError, ImportError, RuntimeError) as exc:
                    print(f"[roi_editor] Could not read original brightfield color: {exc}")
            print("[roi_editor] Using the grayscale channel for display.")
        try:
            raw = tifffile.memmap(filesystem_path(sample["raw"]), mode="r")
        except ValueError:
            raw = read_tiff(sample["raw"])
        if raw.shape != shape:
            raise ValueError("Image and mask dimensions differ; cannot align this brush")
        gray = _downsample(raw, self._scale)
        return np.ascontiguousarray(gray, dtype=np.float32), False

    def _show_background(self, image, rgb):
        if rgb:
            name = "Original brightfield (RGB)"
            maximum = np.iinfo(image.dtype).max if image.dtype.kind in "iu" else 1.0
            limits = (0, maximum)
            gamma = 1.0
        else:
            name = "Raw Image"
            low, high = np.percentile(image, (1, 99))
            limits = (low, high if high > low else low + 1)
            gamma = 2.0

        layer = self._raw_lyr
        if layer is not None and layer.rgb == rgb:
            layer.data = image
            layer.contrast_limits = limits
            return
        if layer is not None:
            self.viewer.layers.remove(layer)
        self._raw_lyr = self.viewer.add_image(
            image, name=name, rgb=rgb, contrast_limits=limits, gamma=gamma,
        )
        if layer is not None:
            self.viewer.layers.move(len(self.viewer.layers) - 1, 0)

    def _load_sample(self, idx: int) -> None:
        s   = self.samples[idx]
        print(f"[roi_editor] Loading sample {idx + 1}/{len(self.samples)}: {s['name']}")

        print(f"[roi_editor]   Reading mask...")
        mask_stamp = self._mask_stamp(s["mask"])
        msk = read_tiff(s["mask"])
        if msk.ndim != 2 or msk.dtype.kind not in "uib" or (
            msk.dtype.kind == "i" and msk.min() < 0
        ) or (msk.itemsize > 4 and msk.max() > np.iinfo(np.uint32).max):
            raise ValueError("Bulk Review requires a 2-D nonnegative integer instance mask fitting uint32")

        # ── Compute display scale for this sample ────────────────────
        h, w = msk.shape[:2]
        self._orig_h = h
        self._orig_w = w
        self._scale  = _display_scale(h, w)

        raw_d, is_rgb = self._load_background(s, (h, w))
        msk_d = _downsample(msk, self._scale)
        if __package__:
            from .slide_roi_preview import slide_outline, slide_roi_for_sample
        else:
            from slide_roi_preview import slide_outline, slide_roi_for_sample
        region_path = slide_roi_for_sample(s["name"], run=self.seg_folder)
        region = None
        if region_path:
            try:
                region = slide_outline(region_path, (msk_d.shape[1], msk_d.shape[0]))
            except (OSError, ValueError) as exc:
                print(f"[roi_editor] Could not show the slide ROI: {exc}")
        region_layer = getattr(self, "_region_lyr", None)
        if region_layer is not None:
            self.viewer.layers.remove(region_layer)
        self._region_lyr = None
        if region is not None:
            # RGBA keeps the selected region visible without obscuring the image.
            overlay = np.zeros((*region.shape, 4), dtype=np.uint8)
            overlay[region] = self.REGION_OUTLINE_RGBA
        self._active_mask = msk
        self._base_display_mask = msk_d.copy()
        self._erase_ids = set()
        self._loaded_mask_stamp = mask_stamp

        if self._scale > 1:
            print(f"[roi_editor]   {w}×{h} → display at "
                  f"{raw_d.shape[1]}×{raw_d.shape[0]} (1/{self._scale})")
        else:
            print(f"[roi_editor]   Full resolution ({w}×{h}), no downsampling needed")

        self._show_background(raw_d, is_rgb)
        self._raw_lyr.scale = (self._scale,) * 2
        if self._mask_lyr is None:
            if __package__:
                from .native_brush import NativeBrushLabels
            else:
                from native_brush import NativeBrushLabels
            self._mask_lyr = self.viewer.add_labels(msk_d, name="Existing ROIs", opacity=0.45)
            self._mask_lyr.editable = False
            self._add_lyr = NativeBrushLabels(
                (h, w), np.int32, autofill_enclosed=self._autofill_enclosed,
                name="Add ROIs here", opacity=0.75,
            )
            self._erase_lyr = NativeBrushLabels((h,w), np.uint8, name="Erase whole objects", opacity=0)
            for layer in (self._add_lyr, self._erase_lyr):
                self.viewer.add_layer(layer)
                layer.brush_size = self.DEFAULT_BRUSH_SIZE
                layer.mode = "paint"
            self._add_lyr.color = {lv: name for lv, name, _, _ in BRUSH_COLOURS}
            self._erase_lyr.color = {1:"red"}
            self._erase_lyr.paintable = self._removable_pixels
            self._erase_lyr.on_edit = self._update_erasure_preview
            self._erase_lyr.events.history_replayed.connect(lambda event: self._update_erasure_preview())
            # Keep only the order of the two native histories, never mask copies.
            self._undo_steps = deque(maxlen=self._add_lyr._undo_history.maxlen)
            for layer in (self._add_lyr, self._erase_lyr):
                layer.events.paint.connect(self._record_edit)
                layer.bind_key("Control-Z", self._undo_edit, overwrite=True)
                layer.bind_key("Control-Y", self._redo_edit, overwrite=True)
                layer.bind_key("Control-Shift-Z", self._redo_edit, overwrite=True)
            self.viewer.layers.selection.events.changed.connect(self._sync_tool_buttons)
        else:
            self._mask_lyr.data = msk_d
            self._reset_brushes((h, w))
        self._mask_lyr.scale = (self._scale,) * 2
        self._add_lyr.existing_labels = msk
        self._set_brush_colour(BRUSH_COLOURS[0][0])

        if region is not None:
            self._region_lyr = self.viewer.add_image(overlay, name="Drawn slide region", rgb=True, scale=(self._scale,)*2)
            self.viewer.layers.selection.active = self._add_lyr
        self._update_grid()
        self.viewer.reset_view()

    # ── Button callbacks ─────────────────────────────────────────────────────

    def _update_grid(self, *_):
        if self._grid_box is None:
            return
        if not self._grid_box.isChecked():
            if self._grid_lines is not None:
                self._grid_lines.visible = False
            return
        # Draw in the image scene so pan and zoom follow the tissue. This adds
        # no image-sized buffer, selectable layer, or pixels to the saved mask.
        axes = _grid_segments(self._orig_h, self._orig_w,
                              self._grid_columns.value(), self._grid_rows.value())
        if self._grid_lines is None:
            from vispy.scene.visuals import Line
            from vispy.visuals.filters import Filter
            from vispy.scene import Node
            canvas = self.viewer.window._qt_viewer.canvas
            self._grid_lines = Node(parent=canvas.view.scene)
            self._grid_lines.order = 10_000
            # Space dots in screen pixels at every zoom, with just two vertices
            # per grid line even when the source is a whole-slide image.
            ratio = canvas.native.devicePixelRatioF()
            for axis, points in zip(("y", "x"), axes):
                lines = Line(pos=points, connect="segments", method="gl", width=1.5,
                             color=(1.0, 0.82, 0.36, 0.86), parent=self._grid_lines)
                lines.set_gl_state("translucent", depth_test=False)
                lines.attach(Filter(fcode=f"""
                    void dotted_grid() {{
                        if (mod(gl_FragCoord.{axis} / {ratio:.3f}, 6.0) >= 2.0)
                            discard;
                    }}
                """))
        else:
            for lines, points in zip(self._grid_lines.children, axes):
                lines.set_data(pos=points)
            self._grid_lines.visible = True

    def _toggle_prediction_visibility(self, _viewer=None) -> None:
        if self._mask_lyr is not None:
            self._mask_lyr.visible = not self._mask_lyr.visible

    def _sync_tool_buttons(self, event=None) -> None:
        """Reflect the actual selected napari layer in the correction controls."""
        active = self.viewer.layers.selection.active if self.viewer is not None else None
        if self._add_btn is not None:
            self._add_btn.setChecked(active is self._add_lyr)
        if self._erase_btn is not None:
            self._erase_btn.setChecked(active is self._erase_lyr)
        if self._tool_hint is not None:
            self._tool_hint.setText("Brush any part of a saved ROI to remove it."
                                    if active is self._erase_lyr else
                                    "Use different brush colours for touching cells.")

    def _set_autofill_enclosed(self, enabled: bool) -> None:
        self._autofill_enclosed = enabled
        if self._add_lyr is not None:
            self._add_lyr.autofill_enclosed = enabled

    def _select_add_brush(self, *, label=None) -> None:
        if label is None:
            label = self._add_lyr.selected_label if self._add_lyr is not None else 1
        self._set_brush_colour(label)

    def _cycle_brush_colour(self) -> None:
        """Advance through the same palette as the colour buttons, wrapping at the end."""
        labels = list(self._colour_btns)
        if not labels or self._add_lyr is None:
            return
        current = self._add_lyr.selected_label
        index = labels.index(current) + 1 if current in labels else 0
        self._colour_btns[labels[index % len(labels)]].click()

    def _set_brush_colour(self, label: int) -> None:
        """Switch the active brush label and update button checked states."""
        if self._add_lyr is not None:
            self._add_lyr.selected_label = label
            self._add_lyr.mode = "paint"
            self.viewer.layers.selection.active = self._add_lyr
        for lv, btn in self._colour_btns.items():
            btn.setChecked(lv == label)
        self._sync_tool_buttons()

    def _select_eraser(self) -> None:
        if self._erase_lyr is None:
            return
        self._erase_lyr.selected_label = 1
        self._erase_lyr.mode = "paint"
        self.viewer.layers.selection.active = self._erase_lyr
        for btn in self._colour_btns.values():
            btn.setChecked(False)
        self._sync_tool_buttons()

    def _toggle_correction_tool(self, _viewer=None) -> None:
        """Use the same two tools for T and a Sidecar Pencil double-tap."""
        if self._erase_lyr in self.viewer.layers.selection:
            self._select_add_brush()
        else:
            self._select_eraser()

    @staticmethod
    def _mask_stamp(path):
        info = os.stat(filesystem_path(path))
        return (info.st_size, info.st_mtime_ns, info.st_ino)

    def _update_erasure_preview(self, indices=None, value=None):
        # Hit-test the exact saved label under the brush, including manual ROIs.
        if indices is not None and np.isscalar(value) and value:
            touched = self._active_mask[indices]
            ids = self._erase_ids | {int(v) for v in np.unique(touched) if v}
        else:
            touched = self._active_mask[self._erase_lyr.native != 0]
            ids = {int(v) for v in np.unique(touched) if v}
        if ids == self._erase_ids:
            return
        self._erase_ids = ids
        self._add_lyr.set_removed_ids(ids)
        preview = self._base_display_mask
        if ids:
            preview = np.where(np.isin(preview, list(ids)), 0, preview)
        self._mask_lyr.data = preview
        self._set_status(f"{len(ids)} saved object(s) marked for removal.")

    def _removable_pixels(self, indices):
        # A background hit or another pass over a removed cell must not
        # consume an Undo step or keep that ID deleted after its stroke is undone.
        targets = self._active_mask[indices]
        valid = targets != 0
        if self._erase_ids:
            valid &= ~np.isin(targets, list(self._erase_ids))
        return valid

    def _record_edit(self, event):
        self._undo_steps.append(event.source)
        self._redo_steps.clear()
        other = self._add_lyr if event.source is self._erase_lyr else self._erase_lyr
        other._redo_history.clear()

    def _undo_edit(self, layer=None):
        if self._undo_steps:
            brush = self._undo_steps.pop()
            brush.undo()
            self._redo_steps.append(brush)

    def _redo_edit(self, layer=None):
        if self._redo_steps:
            brush = self._redo_steps.pop()
            brush.redo()
            self._undo_steps.append(brush)

    def _reset_brushes(self, shape):
        self._undo_steps.clear()
        self._redo_steps.clear()
        for layer in (self._add_lyr, self._erase_lyr):
            layer.reset_canvas(shape)

    def _save_and_next(self) -> None:
        saved = self._save_current()
        if not self.test_mode and saved:
            self._advance()

    def _skip(self) -> None:
        self._set_status("Skipped — no changes saved.", colour="#aaaaaa")
        self._advance()

    def _finish(self) -> None:
        if not self._can_finish():
            return
        if self.test_mode or self._auto_save_current():
            self.viewer.close()

    def _can_finish(self) -> bool:
        return self.test_mode or self.idx == len(self.samples) - 1

    def _prev(self) -> None:
        if self.idx > 0:
            # Auto-save any unsaved brush work before leaving this sample
            if not self.test_mode:
                if not self._auto_save_current():
                    return
            self.idx -= 1
            self._load_sample(self.idx)
            self._set_status("")
            self._refresh_labels()
            # Re-enable action buttons in case we came back from "all done" state
            self._set_action_buttons_enabled(True)

    def _advance(self) -> None:
        if self.idx < len(self.samples) - 1:
            self.idx += 1
            self._load_sample(self.idx)
            self._refresh_labels()
        else:
            self._set_status("✓  All images reviewed!", colour="#a6e3a1")
            self._set_action_buttons_enabled(False)

    def _auto_save_current(self) -> bool:
        """
        Silently save any additions the user painted but didn't explicitly save.
        Called before navigating away (Previous).  No-op in test mode.
        """
        if self.test_mode or self._add_lyr is None:
            return True
        if not self._add_lyr.native.any() and not self._erase_lyr.native.any():
            return True   # nothing painted
        return self._save_current()

    def _set_action_buttons_enabled(self, enabled: bool) -> None:
        """Enable or disable the save, skip, and colour-picker buttons."""
        if self._save_btn is not None:
            self._save_btn.setEnabled(enabled)
            if enabled and not self.test_mode:
                self._save_btn.setText("Save && Next  →")
        if self._skip_btn is not None:
            self._skip_btn.setEnabled(enabled)
        if self._erase_btn is not None:
            self._erase_btn.setEnabled(enabled)
        for btn in self._colour_btns.values():
            btn.setEnabled(enabled)

    # ── Save logic ───────────────────────────────────────────────────────────

    def _record_added_rois(self, s: dict, new_mask: np.ndarray, new_ids, painted=None, *, log_path=None) -> None:
        """Record the label IDs of manually-added ROIs (cells the model missed)
        to a TSV next to the prediction mask.  These are kept for a future
        fine-tuning step — they mark false negatives (objects the model should
        have detected but didn't).  Appends one row per added ROI."""
        if not new_ids:
            return
        try:
            import datetime
            sample_dir = os.path.dirname(s["mask"])
            out_path = log_path or os.path.join(sample_dir, f"_manual_additions_ch{self.channel}.tsv")
            write_header = not os.path.exists(out_path)
            ts = datetime.datetime.now().isoformat(timespec="seconds")
            sample_name = s.get("name", os.path.basename(sample_dir))
            ys, xs = np.nonzero(painted if painted is not None else np.isin(new_mask, list(new_ids)))
            labels = new_mask[ys, xs]
            valid = np.isin(labels, list(new_ids))
            ys, xs, labels = ys[valid], xs[valid], labels[valid]
            order = np.argsort(labels, kind="stable")
            ys, xs, labels = ys[order], xs[order], labels[order]
            ids, starts, counts = np.unique(labels, return_index=True, return_counts=True)
            rows = []
            for nid, start, count in zip(ids, starts, counts):
                rr, cc = ys[start:start + count], xs[start:start + count]
                rows.append((int(nid), float(rr.mean()), float(cc.mean()), int(count),
                             int(rr.min()), int(cc.min()), int(rr.max()) + 1, int(cc.max()) + 1))
            with open(out_path, "a") as f:
                if write_header:
                    f.write("label_id\tcentroid_row\tcentroid_col\tarea_px\t"
                            "bbox_min_row\tbbox_min_col\tbbox_max_row\tbbox_max_col\t"
                            "channel\tsample\tsource\tadded_at\n")
                for r in rows:
                    f.write(f"{r[0]}\t{r[1]:.1f}\t{r[2]:.1f}\t{r[3]}\t"
                            f"{r[4]}\t{r[5]}\t{r[6]}\t{r[7]}\t"
                            f"{self.channel}\t{sample_name}\tmanual_missed_cell\t{ts}\n")
            print(f"[roi_editor] Recorded {len(rows)} manually-added ROI id(s) "
                  f"-> {os.path.basename(out_path)}")
        except Exception as exc:
            if log_path is not None:
                raise
            print(f"[roi_editor] WARNING: could not record added ROI ids: {exc}")

    def _record_deleted_rois(self, s: dict, old_mask: np.ndarray,
                             deleted_ids: set[int]) -> None:
        """Keep an ARTIFACT decision for each erased original prediction."""
        if not deleted_ids:
            return
        # Removing an earlier manual annotation is a correction, not a model error.
        manual_ids = _logged_editor_ids(os.path.dirname(s["mask"]), self.channel, "additions")
        deleted_ids = deleted_ids - manual_ids
        if not deleted_ids:
            return
        baseline = _prediction_baseline_path(s["mask"], self.channel)
        if os.path.isfile(baseline):
            original = read_tiff(baseline)
            deleted_ids &= {int(v) for v in np.unique(original[np.isin(old_mask, list(deleted_ids))])}
        if not deleted_ids:
            return
        import datetime
        path = os.path.join(os.path.dirname(s["mask"]),
                            f"_manual_deletions_ch{self.channel}.tsv")
        header = not os.path.exists(path)
        timestamp = datetime.datetime.now().isoformat(timespec="seconds")
        with open(path, "a", encoding="utf-8") as output:
            if header:
                output.write("label_id\tchannel\tsample\treason\tdeleted_at\n")
            for label_id in sorted(deleted_ids):
                if np.any(old_mask == label_id):
                    output.write(f"{label_id}\t{self.channel}\t{s['name']}\t"
                                 f"ARTIFACT\t{timestamp}\n")

    def _save_current(self) -> bool:
        additions = self._add_lyr.native
        if not additions.any() and not self._erase_ids:
            self._set_status("Nothing drawn — skipped.", colour="#aaaaaa")
            return True
        s = self.samples[self.idx]
        if self._mask_stamp(s["mask"]) != self._loaded_mask_stamp:
            self._set_status("Mask changed on disk. Edits are still open; reload before merging.", colour="#f38ba8")
            return False
        existing = self._active_mask
        if additions.shape != existing.shape or self._erase_lyr.native.shape != existing.shape:
            raise ValueError("Brush and active mask must have identical native dimensions")
        reserved_ids = _previous_editor_ids(os.path.dirname(s["mask"]), self.channel)
        deleted_ids = self._erase_ids.copy()
        try:
            new_mask, n_added, new_ids = _merge_additions(existing, additions, reserved_ids, deleted_ids)
        except (ValueError, OverflowError) as exc:
            self._set_status(f"Could not merge brush strokes: {exc}", colour="#f38ba8")
            return False

        if n_added == 0 and not deleted_ids:
            self._set_status(
                "No predicted object was touched and no new cell was drawn.",
                colour="#fab387",
            )
            return True

        if self.test_mode:
            self._test_save(s, existing, new_mask, new_ids, n_added,
                            len(deleted_ids))
        else:
            try:
                self._normal_save(s, existing, new_mask, n_added,
                                  len(deleted_ids))
            except Exception as exc:
                print(f"[roi_editor] ERROR: could not save mask: {exc}")
                self._set_status(f"Could not save mask: {exc}", colour="#f38ba8")
                return False
            self._record_added_rois(s, new_mask, new_ids, additions)
            try:
                self._record_deleted_rois(s, existing, deleted_ids)
            except OSError as exc:
                print(f"[roi_editor] WARNING: mask saved but deletion log failed: {exc}")
        return True

    def _normal_save(self, s: dict, existing: np.ndarray,
                     new_mask: np.ndarray, n_added: int,
                     n_deleted: int = 0) -> None:
        """Preserve the prediction, then update the compatible active mask."""
        _preserve_prediction_baseline(s["mask"], self.channel)
        state = save_edited_mask(s["mask"], self.channel, existing, new_mask)
        if state["status"] == "pending" and not state["pending_ids"]:
            state = finalize_if_ready(os.path.dirname(s["mask"]), self.channel,
                                      s["mask"])
        self._loaded_mask_stamp = self._mask_stamp(s["mask"])
        self._reset_after_save(new_mask)
        pending = len(state["pending_ids"])
        note = f" {pending} cell(s) need validation." if pending else ""
        self._set_status(f"✓  {n_added} added, {n_deleted} saved object(s) removed.{note}",
                         colour="#a6e3a1")

    def _reset_after_save(self, mask):
        self._active_mask = mask
        self._add_lyr.existing_labels = mask
        self._erase_ids = set()
        self._base_display_mask = _downsample(mask, self._scale).copy()
        self._mask_lyr.data = self._base_display_mask
        self._reset_brushes(mask.shape)

    def _test_save(self, s: dict, existing: np.ndarray,
                   new_mask: np.ndarray, new_ids: set[int], n_added: int,
                   n_deleted: int = 0) -> None:
        """
        Test-mode save:
          1. Write DEBUG_ TIF (never touches the original)
          2. Write DEBUG_ PNG with new ROIs in yellow
          3. Print before/after comparison to terminal
          4. Disable the save button (one image only)
        """
        mask_dir  = os.path.dirname(s["mask"])
        mask_base = os.path.basename(s["mask"])
        stem      = os.path.splitext(mask_base)[0]

        debug_tif = filesystem_path(os.path.join(mask_dir, f"DEBUG_{mask_base}"))
        debug_png = filesystem_path(os.path.join(mask_dir, f"DEBUG_{stem}_review.png"))

        # 1. Save DEBUG TIF
        tifffile.imwrite(debug_tif, new_mask.astype(np.uint32), compression="lzw")

        # 2. Save debug PNG
        try:
            _save_debug_png(s["raw"], existing, new_mask, new_ids, debug_png)
        except Exception as exc:
            print(f"[roi_editor] WARNING: could not save debug PNG: {exc}")
            debug_png = "(failed)"

        # 3. Print comparison
        n_before = len(np.unique(existing)) - 1
        n_after  = len(np.unique(new_mask))  - 1
        print()
        print("=" * 55)
        print("  ROI Editor — TEST MODE result")
        print("=" * 55)
        print(f"  Sample        : {s['name']}")
        print(f"  Original ROIs : {n_before}")
        print(f"  After editing : {n_after}  (+{n_added}, -{n_deleted})")
        print(f"  DEBUG TIF     : {debug_tif}")
        print(f"  DEBUG PNG     : {debug_png}")
        print("=" * 55)
        print()

        # 4. Update viewer for visual confirmation (display res), disable save
        self._reset_after_save(new_mask)

        self._set_status(
            f"🧪 Test done: +{n_added}, -{n_deleted} ROI(s)\n"
            f"DEBUG files saved.\nUncheck Test Mode to save for real.",
            colour="#fab387",
        )

        self._test_done = True
        if self._save_btn is not None:
            self._save_btn.setEnabled(False)
            self._save_btn.setText("🧪 Test complete")

    # ── Label helpers ────────────────────────────────────────────────────────

    def _refresh_labels(self) -> None:
        if self._finish_btn is not None:
            can_finish = self._can_finish()
            self._finish_btn.setEnabled(can_finish)
            self._finish_btn.setToolTip("" if can_finish else "Go to the last image to finish.")
        if self._prog_lbl is None:
            return
        n = len(self.samples)
        self._prog_lbl.setText(f"Image {self.idx + 1} of {n}")
        self._sample_lbl.set_sample(self.samples[self.idx]["name"])

    def _set_status(self, text: str, colour: str = "#cdd6f4") -> None:
        if self._status_lbl is None:
            return
        self._status_lbl.setStyleSheet(f"font-size:11px; color:{colour};")
        self._status_lbl.setText(text)
        self._status_lbl.setVisible(bool(text))


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="CellMatchR ROI Editor — add missed cells before validation."
    )
    parser.add_argument("--seg-folder", required=True,
                        help="Segmentation run folder")
    parser.add_argument("--channel", type=int, required=True,
                        help="Channel number (e.g. 2)")
    review_mode = parser.add_mutually_exclusive_group()
    review_mode.add_argument("--redraw-added", action="store_true",
                             help="Rebuild manual additions on the whole image")
    review_mode.add_argument("--test-mode", action="store_true", default=False,
                        help="Test mode: save to DEBUG_ files only, "
                             "process one image, print comparison")
    parser.add_argument("--start-field", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if not os.path.isdir(args.seg_folder):
        sys.exit(f"ERROR: folder not found: {args.seg_folder}")

    if args.redraw_added:
        if __package__:
            from .manual_roi_review import AddedROIReview
        else:
            from manual_roi_review import AddedROIReview
        AddedROIReview(args.seg_folder, args.channel, args.start_field).run()
        return

    editor = RoiEditorApp(args.seg_folder, args.channel, test_mode=args.test_mode)
    if not editor.samples:
        sys.exit(
            f"ERROR: no samples with raw + mask found in:\n"
            f"  {args.seg_folder}  (channel {args.channel})"
        )
    mode_str = " [TEST MODE]" if args.test_mode else ""
    print(f"[roi_editor{mode_str}] {len(editor.samples)} samples — channel {args.channel}")
    editor.run()


if __name__ == "__main__":
    main()
