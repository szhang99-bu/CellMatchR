import os
from collections import Counter, deque
import re
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tkinter as tk
from tkinter import ttk, simpledialog, messagebox, font, filedialog
import numpy as np
import pandas as pd
from skimage.measure import regionprops_table, find_contours
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap

if __package__:
    from .channel_checks import blocked_samples
    from .cell_mask_editor import merge_cell_crop
    from .file_paths import matching_paths, prediction_channel, read_tiff
    from .roi_review import cached_roi_ids, has_review_region, index_review_region, roi_review_complete
    from .validation_state import (
        begin_review, finalize_if_ready, get_change_state,
        get_review_decision, revise_saved_decision, saved_review_rows,
        save_edited_mask, save_review_decision,
    )
else:
    from channel_checks import blocked_samples
    from cell_mask_editor import merge_cell_crop
    from file_paths import matching_paths, prediction_channel, read_tiff
    from roi_review import cached_roi_ids, has_review_region, index_review_region, roi_review_complete
    from validation_state import (
        begin_review, finalize_if_ready, get_change_state,
        get_review_decision, revise_saved_decision, saved_review_rows,
        save_edited_mask, save_review_decision,
    )

# Set Matplotlib to use the TkAgg backend
matplotlib.use('TkAgg')

# =============================================================================
# USER SETTINGS
# =============================================================================

# --- 1. Predicted Mask Configuration ---
# CHANGE THE NAME DEPENDING ON which channel prodiction you want to cellmatchr.
PREDICTED_MASK_GLOB_PATTERN = "*_predict_original_ch2*.tif"
CONFIGURED_VAL_CHANNEL = None   # set by _apply_config when launcher pre-selects a channel

# Where to save the manual validation TSV.
# This folder will be created inside each project folder.
VALIDATION_FOLDER_NAME = "ROI Validation Results"

# --- 2. Channel Configuration ---
# The app now auto-detects how many *_split_ch*.tif files are present in each project folder.
# These templates define display names/colors for common channel numbers.
# ch3 is shown in purple/magenta.
DEFAULT_CHANNEL_TEMPLATES = {
    0: {
        'name': 'DAPI',
        'color': 'PureBlue',
        'rgb_weights': (0.0, 0.0, 1.0),
    },
    1: {
        'name': 'GAD67',
        'color': 'PureGreen',
        'rgb_weights': (0.0, 1.0, 0.0),
    },
    2: {
        'name': 'AAV Cre',
        'color': 'PureRed',
        'rgb_weights': (1.0, 0.0, 0.0),
    },
    3: {
        'name': 'NeuN',
        'color': 'PurePurple',
        'rgb_weights': (1.0, 0.0, 1.0),
    },
}

FALLBACK_CHANNEL_COLORS = [
    ('PureBlue', (0.0, 0.0, 1.0)),
    ('PureGreen', (0.0, 1.0, 0.0)),
    ('PureRed', (1.0, 0.0, 0.0)),
    ('PurePurple', (1.0, 0.0, 1.0)),
    ('Cyan', (0.0, 1.0, 1.0)),
    ('Yellow', (1.0, 1.0, 0.0)),
]

# Names and colors set by the launcher config (keyed by display index)
CHANNEL_NAME_OVERRIDES:  dict = {}
CHANNEL_COLOR_OVERRIDES: dict = {}
VALIDATOR_CONFIG = {}

# Map user-friendly color labels → internal cmap names
_COLOR_LABEL_TO_INTERNAL = {
    "Blue":   "PureBlue",
    "Green":  "PureGreen",
    "Red":    "PureRed",
    "Purple": "PurePurple",
    "Cyan":   "Cyan",
    "Yellow": "Yellow",
    "White":  "PureWhite",
}

# Map internal cmap name → RGB blend weights used in merged/context views
_COLOR_TO_RGB_WEIGHTS = {
    "PureBlue":   (0.0, 0.0, 1.0),
    "PureGreen":  (0.0, 1.0, 0.0),
    "PureRed":    (1.0, 0.0, 0.0),
    "PurePurple": (1.0, 0.0, 1.0),
    "Cyan":       (0.0, 1.0, 1.0),
    "Yellow":     (1.0, 1.0, 0.0),
    "PureWhite":  (1.0, 1.0, 1.0),
}


# --- 3. Display Settings ---
ROI_PADDING = 50          # "Tight" Zoom
MID_CONTEXT_PADDING = 150 # "2x" Zoom Out
CONTEXT_PADDING = 400     # "Context" Zoom Out
OUTPUT_FILENAME = "roi_verification_results.tsv"
CONFIG_FILE = ".roi_verifier_config"

# --- Customizable decision buttons -------------------------------------------
# Users may rename the decision words and reassign their keyboard shortcuts
# (up to 6).  ARTIFACT is fixed: it is always present, always bound to Shift,
# and nothing else may use Shift. Down saves and advances. Z hides outlines.
VAL_BUTTONS_FILE = os.path.expanduser("~/.cellmatchr/validator_buttons.json")
DEFAULT_DECISIONS = [
    {"word": "YES",   "key": "Left"},
    {"word": "NO",    "key": "Right"},
    {"word": "MAYBE", "key": "Up", "review_default": True},
]
ARTIFACT_WORD = "ARTIFACT"
FIXED_DECISION_KEYS = {"Shift", "Shift_L", "Shift_R", "Down"}
ROI_HIDE_KEYS = ("z", "Z")
RESERVED_KEYS = FIXED_DECISION_KEYS.union(ROI_HIDE_KEYS)
MAX_DECISIONS = 6
DECISION_COLORS = ["#40a02b", "#d20f39", "#fe640b", "#1e88e5", "#8e44ad", "#b8860b"]
SHOW_DECISION_NOTICE = True


def load_decisions():
    """Load the user's custom decision buttons, or the defaults."""
    try:
        if os.path.exists(VAL_BUTTONS_FILE):
            with open(VAL_BUTTONS_FILE) as f:
                profile = json.load(f)
            out = []
            for c in profile.get("categories", [])[:MAX_DECISIONS]:
                w = str(c.get("word", "")).strip()
                k = str(c.get("key", "")).strip()
                # Keep buttons with a legacy Z assignment available by mouse.
                if w and k and w.upper() != ARTIFACT_WORD and k not in FIXED_DECISION_KEYS:
                    out.append({"word": w, "key": k})
            if out:
                if "review_default" in profile:
                    preferred = next((c for c in out if c["word"] == profile["review_default"]), None)
                else:
                    # Older profiles only saved the word and shortcut.
                    preferred = next((c for c in out if c["word"].upper() == "MAYBE"), None)
                    if preferred is None:
                        preferred = next((c for c in out if c["key"] == "Up"), None)
                    if preferred is None and len(out) >= 3:
                        preferred = out[2]
                if preferred is not None:
                    preferred["review_default"] = True
                for i, c in enumerate(out):
                    c["color"] = DECISION_COLORS[i % len(DECISION_COLORS)]
                return out
    except Exception as e:
        print(f"[validator] Could not read {VAL_BUTTONS_FILE}: {e}")
    out = [dict(d) for d in DEFAULT_DECISIONS]
    for i, c in enumerate(out):
        c["color"] = DECISION_COLORS[i % len(DECISION_COLORS)]
    return out


def save_decisions(cats):
    """Persist the custom decision buttons to ~/.cellmatchr/validator_buttons.json."""
    try:
        os.makedirs(os.path.dirname(VAL_BUTTONS_FILE), exist_ok=True)
        with open(VAL_BUTTONS_FILE, "w") as f:
            json.dump({
                "categories": [{"word": c["word"], "key": c["key"]} for c in cats],
                "review_default": next((c["word"] for c in cats if c.get("review_default")), ""),
            }, f, indent=2)
    except Exception as e:
        print(f"[validator] Could not save decision buttons: {e}")


# =============================================================================
# PER-CHANNEL VALIDATION HELPERS
# =============================================================================
def get_output_filename(channel):
    """Return the TSV filename for a given channel number."""
    return f"roi_verification_results_ch{channel}.tsv"


def get_completion_marker(channel):
    """Return the completion-marker filename for a given channel number."""
    return f"_validation_complete_ch{channel}"


def get_predicted_channels(project_folder):
    """Return sorted list of channel numbers that have a predicted mask TIF."""
    seen = set()
    for f in matching_paths(project_folder, "*_predict_original_ch*.tif"):
        m = re.search(r"_predict_original_ch(\d+)", os.path.basename(f))
        if m:
            seen.add(int(m.group(1)))
    return sorted(seen)


def get_channel_validation_status(project_folder, channel):
    """Return 'complete', 'partial', or 'none' for the given channel."""
    change_state = get_change_state(project_folder, channel,
                                    verify_hash=False)
    if change_state["status"] == "pending":
        return "needs_review"
    if change_state["status"] == "unknown":
        if change_state["reason"].startswith("Validation was edited"):
            return "review_updated"
        return "mask_changed"
    val_dir = os.path.join(project_folder, VALIDATION_FOLDER_NAME)
    if os.path.exists(os.path.join(val_dir, get_completion_marker(channel))):
        return "complete"
    if (os.path.exists(os.path.join(val_dir, "_validation_complete"))
            and (channel is None or len(get_predicted_channels(project_folder)) <= 1)):
        return "complete"  # legacy channel-unaware marker
    tsv_path = os.path.join(val_dir, get_output_filename(channel))
    if not os.path.exists(tsv_path):
        tsv_path = os.path.join(val_dir, OUTPUT_FILENAME)  # legacy fallback
    if os.path.exists(tsv_path):
        try:
            n = len(pd.read_csv(tsv_path, sep="\t"))
            return "partial" if n > 0 else "none"
        except Exception:
            pass
    return "none"

# --- 4. Dark Mode Colors ---
DARK_BG = '#2b2b2b'   
PLOT_BG = '#000000'   
FG_COLOR = '#d3d3d3'  
HIGHLIGHT = '#528bff' 
DEFAULT_FONT = ("Arial", 10)

# =============================================================================
# CUSTOM HELPERS
# =============================================================================
def get_custom_cmap(color_name):
    """Creates a LinearSegmentedColormap from Black to the target color."""
    colors = {
        'PureBlue':  ['black', 'blue'],
        'PureGreen': ['black', 'lime'],
        'PureRed':   ['black', 'red'],
        'PurePurple':['black', 'magenta'],
        'Cyan':      ['black', 'cyan'],
        'Magenta':   ['black', 'magenta'],
        'Yellow':    ['black', 'yellow'],
        'PureWhite': ['black', 'white'],
    }
    return LinearSegmentedColormap.from_list(f"BlackTo{color_name}", colors.get(color_name, ['black','white']))



def detect_channel_configs(project_path):
    """
    Auto-detect split channel TIFFs in a project folder and build display configs.

    Looks for files like:
        *_split_ch0.tif
        *_split_ch1.tif
        *_split_ch2.tif
        *_split_ch3.tif

    Returns a list of configs sorted by actual channel number. Each config has:
        channel_index, name, glob_pattern, color, rgb_weights
    """
    if __package__:
        from .slide_signal import run_is_brightfield
    else:
        from slide_signal import run_is_brightfield
    brightfield = run_is_brightfield(os.path.dirname(project_path), VALIDATOR_CONFIG)
    split_files = sorted(matching_paths(project_path, "*_split_ch*.tif"))
    detected_channels = []

    for path in split_files:
        name = os.path.basename(path)
        m = re.search(r"_split_ch(\d+)\.tif{1,2}$", name, flags=re.IGNORECASE)
        if m:
            detected_channels.append(int(m.group(1)))

    detected_channels = sorted(set(detected_channels))
    if brightfield:
        detected_channels = [0]

    if not detected_channels:
        # Fallback to the historical 3-channel behavior if no split files are found yet.
        detected_channels = [0, 1, 2]

    configs = []

    for display_index, ch in enumerate(detected_channels):
        template = DEFAULT_CHANNEL_TEMPLATES.get(ch)

        if template is None:
            color_name, rgb_weights = FALLBACK_CHANNEL_COLORS[display_index % len(FALLBACK_CHANNEL_COLORS)]
            template = {
                'name': f'Channel {ch}',
                'color': color_name,
                'rgb_weights': rgb_weights,
            }

        # User-configured name and color override the defaults
        name        = CHANNEL_NAME_OVERRIDES.get(display_index, template['name'])
        color_label = CHANNEL_COLOR_OVERRIDES.get(display_index)
        if color_label:
            color       = _COLOR_LABEL_TO_INTERNAL.get(color_label, template['color'])
            rgb_weights = _COLOR_TO_RGB_WEIGHTS.get(color, template['rgb_weights'])
        else:
            color       = template['color']
            rgb_weights = template['rgb_weights']
        if brightfield:
            name, color, rgb_weights = "Brightfield", "gray", (1.0, 1.0, 1.0)

        configs.append({
            'channel_index': ch,
            'name': name,
            'glob_pattern': f'*_split_ch{ch}.tif',
            'color': color,
            'rgb_weights': rgb_weights,
        })

    print(f"Detected {len(configs)} channel(s) in {os.path.basename(project_path)}: "
          f"{[c['channel_index'] for c in configs]}")

    return configs

def setup_dark_theme(root):
    root.configure(bg=DARK_BG)
    s = ttk.Style()
    s.theme_use('default')
    s.configure('.', background=DARK_BG, foreground=FG_COLOR, font=DEFAULT_FONT, fieldbackground=DARK_BG, borderwidth=0)
    s.configure('TFrame', background=DARK_BG)
    s.configure('TLabel', background=DARK_BG, foreground=FG_COLOR)
    s.configure('TButton', background='#3c3c3c', foreground=FG_COLOR, font=("Arial", 11, "bold"), padding=10)
    s.map('TButton', background=[('active', HIGHLIGHT)], foreground=[('active', 'white')])
    s.configure('TEntry', fieldbackground='#3c3c3c', foreground=FG_COLOR, insertcolor=FG_COLOR)
    s.map('FolderPath.TEntry', fieldbackground=[('readonly', '#3c3c3c')],
          foreground=[('readonly', '#f4f4f4')])
    s.map('ReviewLabel.TCombobox', fieldbackground=[('readonly', '#3c3c3c')],
          foreground=[('readonly', '#f4f4f4')], background=[('readonly', '#566273')],
          arrowcolor=[('readonly', '#ffffff')], selectbackground=[('readonly', HIGHLIGHT)],
          selectforeground=[('readonly', '#ffffff')])
    s.configure('TLabelFrame', background=DARK_BG, foreground=FG_COLOR)
    s.configure('TLabelFrame.Label', background=DARK_BG, foreground=FG_COLOR, font=("Arial", 11, "bold"))
    root.option_add('*Listbox.background', '#3c3c3c')
    root.option_add('*Listbox.foreground', FG_COLOR)
    root.option_add('*Listbox.selectBackground', HIGHLIGHT)
    root.option_add('*Text.background', '#3c3c3c')
    root.option_add('*Text.foreground', FG_COLOR)
    # Scale widget dark mode colors
    root.option_add('*Scale.background', DARK_BG)
    root.option_add('*Scale.foreground', FG_COLOR)
    root.option_add('*Scale.troughColor', '#404040')
    root.option_add('*Scale.activeBackground', HIGHLIGHT)
    
    plt.style.use('dark_background')
    plt.rcParams['axes.facecolor'] = PLOT_BG
    plt.rcParams['figure.facecolor'] = DARK_BG
    plt.rcParams['savefig.facecolor'] = DARK_BG

# =============================================================================
# ROI VERIFIER CLASS
# =============================================================================
def _build_review_axes(figure, channels):
    rows = max(2, channels)
    grid = GridSpec(rows, 4, figure=figure, width_ratios=[1, 1, 1, 1.5],
                    wspace=0.05, hspace=0.08)
    channel_rows = [slice(None)] if channels == 1 else range(channels)
    primary = [[figure.add_subplot(grid[row, column]) for row in channel_rows]
               for column in range(3)]
    middle = rows // 2
    return (*primary, figure.add_subplot(grid[:middle, 3]),
            figure.add_subplot(grid[middle:, 3]))


def _roi_contour_xy(mask, top, left):
    """All boundaries of one label, in the coordinate system of imshow(extent=...)."""
    # Padding closes contours at image edges. A padded pixel at index 1 has
    # its displayed center at 0.5 in the original crop.
    boundaries = find_contours(np.pad(mask, 1), 0.5, fully_connected="high")
    paths = []
    for boundary in boundaries:
        if paths:
            paths.append(np.full((1, 2), np.nan))  # Lift the pen between loops.
        paths.append(boundary[:, ::-1] + (left - 0.5, top - 0.5))
    return np.concatenate(paths) if paths else np.empty((0, 2))



class RoiVerifierApp:
    def __init__(self, root, project_path, filtered_mask_path, channel_file_paths, output_file_path,
                 channel_configs=None, on_close_callback=None, val_channel=None, *,
                 review_label=None, on_label_review_finished=None, on_repair_finished=None,
                 review_inside_roi=True):
        self.root = root
        ch_suffix = f" — Channel {val_channel}" if val_channel is not None else ""
        self.root.title(f"ROI Verifier - {os.path.basename(project_path)}{ch_suffix}")
        self.on_close_callback = on_close_callback
        self.val_channel = val_channel
        setup_dark_theme(self.root)

        # Dynamic channel configuration for this project
        self.channel_config = channel_configs if channel_configs is not None else detect_channel_configs(project_path)
        self.n_channels = len(self.channel_config)
        
        # Data
        self.props = []
        self.channel_images = {}
        self.filtered_mask = None
        self.current_roi_index = 0
        self.focused_review = False
        self.repair_review = False
        self.review_label = review_label
        self.on_label_review_finished = on_label_review_finished
        self.on_repair_finished = on_repair_finished
        self.slide_review = not on_repair_finished and has_review_region(project_path)
        self.review_inside_roi = self.slide_review and review_inside_roi
        self._inside_ids = None
        self._outside_ids = set()
        self._saved_label_rows = {}
        self._edited_label_ids = set()
        self._mask_editor = None
        
        # Paths
        self.project_path = project_path
        self.filtered_mask_path = filtered_mask_path
        self.channel_file_paths = channel_file_paths
        self.output_file_path = output_file_path
        
        # State for Sliders and Visibility
        self.sliders_initialized = False
        self.slider_widgets = []
        self.slider_vars = []
        self.slider_entries = []            # Entry widgets for typed intensity
        self._slider_entry_syncing = False  # guard against circular updates
        self.is_updating = False
        
        # VISIBILITY FLAGS
        self.show_contours_global = True
        self.show_contours_channel = {i: True for i in range(self.n_channels)}
        self._roi_hide_held = False
        self._roi_hide_release_job = None

        # Layout Main
        self.main_frame = ttk.Frame(root, padding=10)
        self.main_frame.grid(row=0, column=0, sticky="nsew")
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        # --- Plots Container ---
        self.plot_container = ttk.Frame(self.main_frame)
        self.plot_container.grid(row=0, column=0, sticky="nsew", padx=5, pady=5)
        
        # 1. Slider Frame (Left)
        self.slider_frame = ttk.Frame(self.plot_container, width=90)
        self.slider_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 5))
        
        # --- GLOBAL HIDE BUTTON ---
        btn_hide_all = ttk.Button(self.slider_frame, text="Hide\nALL", width=4)
        btn_hide_all.bind('<ButtonPress-1>', lambda e: self.toggle_global_roi(False))
        btn_hide_all.bind('<ButtonRelease-1>', lambda e: self.toggle_global_roi(True))
        btn_hide_all.pack(side=tk.TOP)
        ttk.Label(self.slider_frame, text="Hold Z", font=("Arial", 8)).pack(
            side=tk.TOP, pady=(2, 10))
        
        # Create one vertical slider + typed entry + hide button per detected channel.
        # Slider length is adaptive so all 4 channels fit without being cut off.
        _slider_len = max(55, min(100, 320 // max(self.n_channels, 1)))

        for i in range(self.n_channels):
            # Frame for each slider group
            sf = ttk.Frame(self.slider_frame)
            sf.pack(side=tk.TOP, expand=True, fill=tk.BOTH, pady=2)

            # Channel name label
            name = self.channel_config[i]['name'] if i < len(self.channel_config) else f"Ch{i}"
            ttk.Label(sf, text=f"{name}\nMax", font=("Arial", 7),
                      anchor="center", justify="center").pack(side=tk.TOP, pady=(2, 0))

            # Slider variable
            sv = tk.DoubleVar(value=0)
            self.slider_vars.append(sv)

            # Slider widget — showvalue=0 because the entry below shows the value
            s = tk.Scale(sf, from_=255, to=0, orient=tk.VERTICAL, variable=sv,
                         showvalue=0, resolution=1, length=_slider_len,
                         command=self.on_slider_change)
            s.pack(side=tk.TOP, expand=True, fill=tk.Y)
            self.slider_widgets.append(s)

            # ── Typed-value entry ──────────────────────────────────────────
            # Shows the current slider value and accepts typed input.
            # Press Enter (or Tab away) to apply the typed value.
            entry = tk.Entry(sf, width=7, justify="center",
                             bg="#3c3c3c", fg=FG_COLOR,
                             insertbackground=FG_COLOR,
                             relief="flat", font=("Arial", 8))
            entry.pack(side=tk.TOP, pady=(1, 2))
            entry.insert(0, "0")
            self.slider_entries.append(entry)
            entry.bind("<Return>",   lambda e, idx=i: self._apply_slider_entry(idx))
            entry.bind("<FocusOut>", lambda e, idx=i: self._apply_slider_entry(idx))

            # Channel Hide button
            btn_hide = ttk.Button(sf, text="Hide\nROI", width=4)
            btn_hide.bind("<ButtonPress-1>",   lambda e, ch=i: self.toggle_channel_roi(ch, False))
            btn_hide.bind("<ButtonRelease-1>", lambda e, ch=i: self.toggle_channel_roi(ch, True))
            btn_hide.pack(side=tk.TOP, pady=2)

        # 2. Canvas Frame (Right)
        self.canvas_frame = ttk.Frame(self.plot_container)
        self.canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # --- Matplotlib Setup ---
        # Use a conservative initial size; the canvas resizes dynamically with the window.
        fig_height = max(6, 2.0 * self.n_channels + 2)
        self.fig = Figure(figsize=(10, fig_height))
        self.fig.patch.set_facecolor(DARK_BG)

        (self.col_axes, self.gray_axes, self.mid_axes,
         self.ax_merge, self.ax_context) = _build_review_axes(self.fig, self.n_channels)

        # Tight fixed margins — avoids large blank gaps around subplots
        self.fig.subplots_adjust(
            left=0.01, right=0.99, top=0.96, bottom=0.01,
            wspace=0.04, hspace=0.06,
        )

        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_frame)
        _canvas_widget = self.canvas.get_tk_widget()
        _canvas_widget.configure(background=DARK_BG)
        _canvas_widget.pack(fill=tk.BOTH, expand=True)
        # matplotlib's native <Configure> handler resizes the PhotoImage buffer correctly;
        # do NOT replace it with a custom bind — just let it run.

        # --- Controls Frame (Right Side of GUI) ---
        self.control_frame = ttk.Frame(self.main_frame, padding=10)
        self.control_frame.grid(row=0, column=1, sticky="ns", padx=5, pady=5)
        self.main_frame.grid_rowconfigure(0, weight=1)
        self.main_frame.grid_columnconfigure(0, weight=1)
        self.main_frame.grid_columnconfigure(1, minsize=220, weight=0)
        
        # Configure a slightly larger button style for the control panel
        _s = ttk.Style()
        _s.configure("Ctrl.TButton",
                      font=("Arial", 12),
                      anchor="center",
                      padding=(10, 10))
        _s.configure("CtrlNav.TButton",
                      font=("Arial", 11),
                      anchor="center",
                      padding=(10, 8))

        self.control_frame.grid_columnconfigure(0, weight=1)

        # Widgets
        row = 0
        self.info_label = ttk.Label(self.control_frame, text="Loading...", font=("Arial", 14, "bold"), anchor="center")
        self.info_label.grid(row=row, column=0, pady=10, sticky="ew"); row+=1
        ttk.Separator(self.control_frame).grid(row=row, column=0, sticky="ew", pady=10); row+=1

        self._build_decision_notice().grid(row=row, column=0, sticky="ew", pady=(0, 7)); row+=1
        ttk.Label(self.control_frame, text="Decision:", font=("Arial", 12)).grid(row=row, column=0, sticky="w", pady=(0, 5)); row+=1
        self.decision_var = tk.StringVar()

        # Decision buttons live in their own frame so they can be rebuilt when
        # the user customizes the words / keys.
        self.decisions = load_decisions()
        self._bound_keys = []
        self._decision_box = ttk.Frame(self.control_frame)
        self._decision_box.grid(row=row, column=0, sticky="ew"); row+=1
        self._decision_box.grid_columnconfigure(0, weight=1)
        self._build_decision_buttons()

        self._customize_lbl = ttk.Button(
            self.control_frame, text="Edit decision buttons…", command=self._open_customize_dialog)
        self._customize_lbl.grid(row=row, column=0, sticky="ew", pady=(2, 0)); row+=1

        self.decision_status_label = ttk.Label(self.control_frame, text="No decision made", font=("Arial", 10, "italic"), anchor="center")
        self.decision_status_label.grid(row=row, column=0, sticky="ew", pady=8); row+=1
        ttk.Separator(self.control_frame).grid(row=row, column=0, sticky="ew", pady=8); row+=1

        ttk.Label(self.control_frame, text="Notes:", font=("Arial", 12)).grid(row=row, column=0, sticky="w", pady=(0, 5)); row+=1
        self.notes_text = tk.Text(self.control_frame, height=8, width=20, wrap="word")
        self.control_frame.grid_rowconfigure(row, weight=1, minsize=32)
        self.notes_text.grid(row=row, column=0, sticky="nsew"); row+=1

        self.edit_mask_btn = ttk.Button(self.control_frame, text="Edit Mask…",
                                        style="CtrlNav.TButton", command=self._open_mask_editor)
        self.edit_mask_btn.grid(row=row, column=0, sticky="ew", pady=(10, 0)); row+=1
        self.mask_edit_status = ttk.Label(self.control_frame, anchor="center", wraplength=205)
        self.mask_edit_status.grid(row=row, column=0, sticky="ew", pady=(4, 0)); row+=1

        self.nav_frame = ttk.Frame(self.control_frame)
        self.nav_frame.grid(row=row, column=0, sticky="ew", pady=(16, 0))
        self.nav_frame.grid_columnconfigure(0, weight=1)

        self.btn_back = ttk.Button(self.nav_frame, text="Go Back",
                                   style="CtrlNav.TButton", command=self.go_back)
        self.btn_back.grid(row=0, column=0, sticky="ew", pady=(0, 5))

        self.save_btn = ttk.Button(self.nav_frame, text="Save & Next (Down)",
                                   style="CtrlNav.TButton", command=self.save_and_next)
        self.save_btn.grid(row=1, column=0, sticky="ew")
        
        # Keys — decision shortcuts are ignored while the Notes box has focus so
        # typing notes never triggers an accidental decision.  Bindings are built
        # from the (customizable) decision list; Artifact is always Shift and
        # Save & Next is always Down.
        self._rebind_decision_keys()

        for key in ROI_HIDE_KEYS:
            self.root.bind(f"<KeyPress-{key}>", self._hold_hide_rois)
            self.root.bind(f"<KeyRelease-{key}>", self._release_hide_rois)
        self.root.bind("<FocusOut>", self._check_hide_roi_focus, add="+")
        self.root.protocol("WM_DELETE_WINDOW", self._close_review)

        self.load_data()

    def _build_decision_notice(self):
        background = "#483c26"
        notice = tk.Frame(self.control_frame, bg=background, padx=7, pady=3)
        notice.columnconfigure(0, weight=1)
        tk.Label(notice, text="Notice", bg=background, fg="#ffdd84",
                 font=("Arial", 13, "bold")).grid(row=0, column=0, sticky="w")
        # Let the buttons set the panel width. Wrap the notice to the space they leave.
        guidance = tk.Frame(notice, bg=background)
        guidance.grid(row=1, column=0, columnspan=2, sticky="ew")
        paragraphs = (
            "Use ARTIFACT for incorrect predictions.\n"
            "Use NO for correctly segmented cells that fall outside the classification criteria you defined.",
            "Use “Edit decision buttons…” at any time to rename or add labels that match your study design.",
        )
        for index, text in enumerate(paragraphs):
            label = tk.Label(
                guidance, text=text, bg=background, fg="#fff0b8", font=("Arial", 12),
                justify="left", anchor="w", width=1, padx=0, borderwidth=0, wraplength=130,
            )
            label.pack(fill="x", pady=(5 if index else 0, 0))
            label.bind("<Configure>", lambda event: event.widget.configure(wraplength=event.width))
        ttk.Style(self.root).configure("Notice.TButton", font=("Arial", 9), padding=(5, 1))

        def update_notice():
            if SHOW_DECISION_NOTICE:
                guidance.grid()
            else:
                guidance.grid_remove()
            toggle.config(text="Hide" if SHOW_DECISION_NOTICE else "Show")

        def toggle_notice():
            global SHOW_DECISION_NOTICE
            SHOW_DECISION_NOTICE = not SHOW_DECISION_NOTICE
            update_notice()

        toggle = ttk.Button(notice, width=6, style="Notice.TButton", command=toggle_notice)
        toggle.grid(row=0, column=1, sticky="e")
        update_notice()
        return notice

    def _typing_in_notes(self) -> bool:
        """True when keyboard focus is inside the Notes text box."""
        try:
            return self.root.focus_get() is self.notes_text
        except Exception:
            return False

    def _key_decision(self, decision):
        """Keyboard shortcut wrapper — ignored while the user is typing notes."""
        if self._typing_in_notes():
            return
        self.make_decision(decision)

    def _key_save_and_next(self):
        """Keyboard wrapper for Save & Next — ignored while typing notes."""
        if self._typing_in_notes():
            return
        self.save_and_next()

    def make_decision(self, decision):
        self.decision_var.set(decision)
        cmap = {c["word"].upper(): c["color"] for c in self.decisions}
        cmap[ARTIFACT_WORD] = "#8e44ad"
        self.decision_status_label.config(
            text=f"Marked as {decision}", foreground=cmap.get(decision.upper(), FG_COLOR))

    # ── Customizable decision buttons ────────────────────────────────────────
    def _build_decision_buttons(self):
        """(Re)create the decision buttons from self.decisions plus the fixed
        ARTIFACT button, and (re)bind their keyboard shortcuts."""
        for w in self._decision_box.winfo_children():
            w.destroy()
        self._decision_btns = {}
        r = 0
        for cat in self.decisions:
            word, key = cat["word"], cat["key"]
            caption = word if key in RESERVED_KEYS else f"{word}  ({key})"
            b = ttk.Button(self._decision_box, text=caption,
                           style="Ctrl.TButton",
                           command=lambda w=word: self.make_decision(w))
            b.grid(row=r, column=0, sticky="ew", pady=3); r += 1
            self._decision_btns[word] = b
        # Fixed ARTIFACT button — always present, always Shift.
        b = ttk.Button(self._decision_box, text="Artifact  (Shift)",
                       style="Ctrl.TButton",
                       command=lambda: self.make_decision(ARTIFACT_WORD))
        b.grid(row=r, column=0, sticky="ew", pady=3)
        self._decision_btns[ARTIFACT_WORD] = b
        if hasattr(self, "load_data"):   # only rebind after root exists
            self._rebind_decision_keys()

    def _rebind_decision_keys(self):
        """Bind each decision's key; ARTIFACT→Shift and Save&Next→Down are fixed."""
        for k in getattr(self, "_bound_keys", []):
            try:
                self.root.unbind(f"<{k}>")
            except Exception:
                pass
        self._bound_keys = []
        for cat in self.decisions:
            key, word = cat["key"], cat["word"]
            if key in RESERVED_KEYS:
                continue
            try:
                self.root.bind(f"<{key}>", lambda e, w=word: self._key_decision(w))
                self._bound_keys.append(key)
            except Exception as ex:
                print(f"[validator] Could not bind key '{key}': {ex}")
        # Fixed bindings
        self.root.bind('<Shift_L>', lambda e: self._key_decision(ARTIFACT_WORD))
        self.root.bind('<Shift_R>', lambda e: self._key_decision(ARTIFACT_WORD))
        self.root.bind('<Down>',    lambda e: self._key_save_and_next())

    def _open_customize_dialog(self):
        """Editor to rename decision words and reassign keys (max 6)."""
        dlg = tk.Toplevel(self.root)
        dlg.title("Customize decision buttons")
        setup_dark_theme(dlg)
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.resizable(False, False)

        ttk.Label(
            dlg, justify="left", font=("Arial", 10),
            text=("Enter each decision word, then click its key and press a shortcut.\n"
                  "Use a letter, number, or the Left, Right, or Up arrow.\n\n"
                  "Reserved shortcuts: Shift for Artifact, Down for Save & Next,\n"
                  "and Z (hold) to hide ROI outlines."),
        ).grid(row=0, column=0, columnspan=3, padx=14, pady=(14, 8), sticky="w")

        table = ttk.Frame(dlg)
        table.grid(row=1, column=0, columnspan=3, padx=14, sticky="ew")
        table.columnconfigure(0, weight=1)
        for column, name in enumerate(("Word", "Key")):
            ttk.Label(table, text=name, font=("Arial", 10, "bold")).grid(row=0, column=column, sticky="w")
        cust_rows = []
        capturing = None
        note = tk.StringVar(dlg)

        def key_text(key):
            return key.upper() if len(key) == 1 else key or "Set key…"

        def stop_capture():
            nonlocal capturing
            if capturing is not None:
                capturing["button"].config(text=key_text(capturing["key"]))
                capturing = None
                note.set("")

        def start_capture(row):
            nonlocal capturing
            stop_capture()
            capturing = row
            row["button"].config(text="Press a key…")
            row["button"].focus_set()
            note.set("Press a shortcut key. Escape cancels recording.")

        def record_key(event, row):
            if capturing is not row:
                return None
            key = event.keysym
            if key == "Escape":
                stop_capture()
            elif key in ("Tab", "ISO_Left_Tab"):
                stop_capture()
                return None
            elif key in RESERVED_KEYS:
                note.set("Shift, Down, and Z are reserved. Press a different key.")
            elif not (key in ("Left", "Right", "Up") or
                      len(key) == 1 and key.isascii() and key.isalnum()):
                note.set("Press a letter, number, or the Left, Right, or Up arrow.")
            elif any(other is not row and other["key"].lower() == key.lower() for other in cust_rows):
                note.set(f"{key_text(key)} is already assigned. Press a different key.")
            else:
                row["key"] = key.lower() if len(key) == 1 else key
                stop_capture()
            return "break"

        def layout_rows():
            for index, row in enumerate(cust_rows, 1):
                row["entry"].grid(row=index, column=0, padx=(0, 6), pady=2, sticky="ew")
                row["button"].grid(row=index, column=1, padx=(0, 6), pady=2, sticky="ew")
                row["remove"].grid(row=index, column=2, pady=2)
            add_btn.config(state=tk.NORMAL if len(cust_rows) < MAX_DECISIONS else tk.DISABLED)

        def add_row(word="", key="", review_default=False):
            if len(cust_rows) >= MAX_DECISIONS:
                return
            row = {"word": tk.StringVar(dlg, value=word), "key": key, "review_default": review_default}
            row["entry"] = ttk.Entry(table, textvariable=row["word"], width=18)
            row["button"] = ttk.Button(table, text=key_text(key), width=14,
                                       command=lambda: start_capture(row))
            row["button"].bind("<KeyPress>", lambda event: record_key(event, row))
            row["button"].bind("<FocusOut>", lambda _event: stop_capture() if capturing is row else None)
            row["remove"] = ttk.Button(table, text="✕", width=3, command=lambda: remove_row(row))
            cust_rows.append(row)
            layout_rows()

        def remove_row(row):
            if len(cust_rows) <= 1:
                messagebox.showwarning("Keep one", "You need at least one decision button.", parent=dlg)
                return
            if capturing is row:
                stop_capture()
            cust_rows.remove(row)
            for field in ("entry", "button", "remove"):
                row[field].destroy()
            layout_rows()

        add_btn = ttk.Button(dlg, text="＋  Add button", command=lambda: add_row())
        for c in self.decisions:
            add_row(c["word"], "" if c["key"] in RESERVED_KEYS else c["key"], c.get("review_default", False))

        ttk.Label(table, text="ARTIFACT", foreground="#8e44ad", font=("Arial", 10, "bold")).grid(
            row=MAX_DECISIONS + 1, column=0, pady=(6, 0), sticky="w")
        ttk.Label(table, text="Shift (fixed)", foreground="#888888").grid(
            row=MAX_DECISIONS + 1, column=1, pady=(6, 0), sticky="w")

        add_btn.grid(row=2, column=0, columnspan=3, padx=14, pady=(10, 6), sticky="w")
        ttk.Label(dlg, textvariable=note, wraplength=440).grid(
            row=3, column=0, columnspan=3, padx=14, sticky="w")

        def do_save():
            cats, seen_w, seen_k = [], set(), set()
            for row in cust_rows:
                w, k = row["word"].get().strip(), row["key"]
                if not w or not k:
                    messagebox.showwarning("Incomplete", "Every button needs a word and a key.", parent=dlg); return
                if w.upper() == ARTIFACT_WORD:
                    messagebox.showwarning("Reserved", "'ARTIFACT' is reserved — it always exists.", parent=dlg); return
                if k in RESERVED_KEYS:
                    messagebox.showwarning("Reserved key", "Shift, Down, and Z are reserved.", parent=dlg); return
                if w.upper() in seen_w:
                    messagebox.showwarning("Duplicate word", f"'{w}' is used more than once.", parent=dlg); return
                if k.lower() in seen_k:
                    messagebox.showwarning("Duplicate key", f"Key '{k}' is used more than once.", parent=dlg); return
                seen_w.add(w.upper()); seen_k.add(k.lower())
                cats.append({"word": w, "key": k, "review_default": row["review_default"]})
            if not (1 <= len(cats) <= MAX_DECISIONS):
                messagebox.showwarning("Count", f"Use between 1 and {MAX_DECISIONS} buttons.", parent=dlg); return
            for i, c in enumerate(cats):
                c["color"] = DECISION_COLORS[i % len(DECISION_COLORS)]
            self.decisions = cats
            save_decisions(cats)
            self._build_decision_buttons()
            dlg.destroy()

        btns = ttk.Frame(dlg); btns.grid(row=4, column=0, columnspan=3, padx=14, pady=(8, 14), sticky="e")
        ttk.Button(btns, text="Cancel", command=dlg.destroy).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btns, text="Save", command=do_save).pack(side=tk.LEFT)

    def on_slider_change(self, val):
        if not self.is_updating and not self._slider_entry_syncing:
            self._sync_entries_from_sliders()
            self.update_roi_display(recalc_roi=False)

    def _sync_entries_from_sliders(self) -> None:
        """Update all entry widgets to reflect current slider variable values."""
        for var, entry in zip(self.slider_vars, self.slider_entries):
            try:
                entry.delete(0, tk.END)
                entry.insert(0, str(int(var.get())))
            except tk.TclError:
                pass

    def _apply_slider_entry(self, idx: int, event=None) -> None:
        """
        User pressed Enter (or tabbed away) from a slider entry box.
        Parse the typed value, clamp to the slider's valid range, and apply.
        Works for any dynamic range — slide-scanner images with values < 100
        are handled exactly since the user can type the precise number.
        """
        if self._slider_entry_syncing or idx >= len(self.slider_entries):
            return
        entry  = self.slider_entries[idx]
        var    = self.slider_vars[idx]
        slider = self.slider_widgets[idx]
        try:
            val = int(entry.get().strip())
            lo  = int(slider.cget("to"))      # minimum (always 0)
            hi  = int(slider.cget("from"))    # maximum (255 / 4095 / 65535)
            val = max(lo, min(hi, val))
        except (ValueError, tk.TclError):
            val = int(var.get())              # revert to current on bad input
        self._slider_entry_syncing = True
        var.set(val)
        try:
            entry.delete(0, tk.END)
            entry.insert(0, str(val))
        except tk.TclError:
            pass
        self._slider_entry_syncing = False
        if not self.is_updating:
            self.update_roi_display(recalc_roi=False)
            
    def toggle_channel_roi(self, channel_idx, state):
        if self.show_contours_channel[channel_idx] != state:
            self.show_contours_channel[channel_idx] = state
            self._update_contour_visibility()

    def toggle_global_roi(self, state):
        if self.show_contours_global != state:
            self.show_contours_global = state
            self._update_contour_visibility()

    def _hold_hide_rois(self, event):
        if isinstance(event.widget, (tk.Text, tk.Entry, ttk.Entry)):
            return
        if self._roi_hide_release_job is not None:
            self.root.after_cancel(self._roi_hide_release_job)
            self._roi_hide_release_job = None
        if not self._roi_hide_held:
            self._roi_hide_held = True
            self._update_contour_visibility()

    def _release_hide_rois(self, _event=None):
        if self._roi_hide_held and self._roi_hide_release_job is None:
            # Some platforms emit a release followed by a press during key repeat.
            self._roi_hide_release_job = self.root.after_idle(self._restore_held_rois)

    def _restore_held_rois(self):
        self._roi_hide_release_job = None
        self._roi_hide_held = False
        self._update_contour_visibility()

    def _check_hide_roi_focus(self, _event):
        if self._roi_hide_held:
            self.root.after_idle(self._restore_rois_if_unfocused)

    def _restore_rois_if_unfocused(self):
        focus = self.root.focus_get()
        if focus is None or focus.winfo_toplevel() is not self.root:
            self._release_hide_rois()

    def _update_contour_visibility(self):
        """Update the plotted overlays without rebuilding the image panels."""
        show_all = self.show_contours_global and not self._roi_hide_held
        for i, axes in enumerate(zip(self.col_axes, self.gray_axes, self.mid_axes)):
            for axis in axes:
                for contour in axis.lines:
                    contour.set_visible(show_all and self.show_contours_channel[i])
        for axis in (self.ax_merge, self.ax_context):
            for contour in axis.lines:
                contour.set_visible(show_all)
        self.canvas.draw_idle()

    def _prediction_identity(self):
        info = os.stat(self.filtered_mask_path)
        return info.st_ino, info.st_size, info.st_mtime_ns

    def _read_prediction(self):
        identity = self._prediction_identity()
        mask = read_tiff(self.filtered_mask_path)
        if self._prediction_identity() != identity:
            raise RuntimeError("The mask changed while opening it. Reopen this sample and try again.")
        self._mask_identity = identity
        return mask

    def _open_mask_editor(self):
        if self._mask_editor is not None or self.current_roi_index >= self.total_rois:
            return
        roi_id = self.props[self.current_roi_index]["label"]
        crop = self.filtered_mask[self._zoom_slice]
        folder = TemporaryDirectory(prefix="cellmatchr-cell-mask-")
        work = Path(folder.name)
        try:
            # Snapshot the same tight views and display levels already plotted in Tk.
            views = []
            names = []
            if self.n_channels > 1:
                views.append(np.asarray(self.ax_merge.images[0].get_array()))
                names.append("Merged view")
            for cfg, axis in zip(self.channel_config, self.gray_axes):
                plotted = axis.images[0]
                gray = np.asarray(plotted.norm(plotted.get_array()))
                views.append(np.repeat(gray[..., None], 3, axis=-1))
                names.append(cfg["name"])
            if not views:
                raise ValueError("There is no image available for this cell.")
            np.savez(work / "crop.npz", images=np.rint(np.clip(views, 0, 1) * 255).astype(np.uint8),
                     names=names, mask=(crop == roi_id), blocked=(crop != 0) & (crop != roi_id))
            with (work / "editor.log").open("wb") as log:
                process = subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name("cell_mask_editor.py")),
                     str(work / "crop.npz"), str(work / "edited.npy"), str(roi_id)],
                    stdout=log, stderr=subprocess.STDOUT,
                    env=dict(os.environ, NAPARI_CONFIG=str(work / "napari.yaml")),
                )
        except (OSError, ValueError) as error:
            folder.cleanup()
            messagebox.showerror("Could not open mask editor", str(error), parent=self.root)
            return
        self._mask_editor = (process, folder, self.current_roi_index, self._zoom_slice)
        for button in (self.edit_mask_btn, self.btn_back, self.save_btn):
            button.state(["disabled"])
        self.mask_edit_status.config(text="Editing current mask…")
        self.root.after(100, self._poll_mask_editor)

    def _poll_mask_editor(self):
        if self._mask_editor is None:
            return
        process, folder, index, region = self._mask_editor
        result = process.poll()
        if result is None:
            self.root.after(100, self._poll_mask_editor)
            return
        try:
            work = Path(folder.name)
            if result:
                with (work / "editor.log").open("rb") as log:
                    log.seek(max(0, (work / "editor.log").stat().st_size - 8192))
                    details = log.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(details.splitlines()[-1] if details else f"Editor exited with code {result}.")
            edited = work / "edited.npy"
            if edited.is_file():
                changed = self._apply_mask_edit(index, region, np.load(edited, allow_pickle=False))
                self.mask_edit_status.config(text="Mask saved." if changed else "No mask changes.")
            else:
                self.mask_edit_status.config(text="")
        except Exception as error:
            self.mask_edit_status.config(text="Mask edit could not be applied.")
            messagebox.showerror("Could not apply mask edit", str(error), parent=self.root)
        finally:
            self._mask_editor = None
            folder.cleanup()
            for button in (self.edit_mask_btn, self.btn_back, self.save_btn):
                button.state(["!disabled"])

    def _apply_mask_edit(self, index, region, edited):
        roi = self.props[index]
        roi_id = roi["label"]
        if self._prediction_identity() != self._mask_identity:
            raise RuntimeError("The mask changed in another window. Reopen this sample before editing it.")
        previous_crop = self.filtered_mask[region]
        crop = merge_cell_crop(previous_crop, roi_id, edited)
        if np.array_equal(crop, previous_crop):
            return False
        rows, cols = np.nonzero(crop == roi_id)
        y, x = (axis.start for axis in region)
        new_mask = self.filtered_mask.copy()
        new_mask[region] = crop
        # Bulk and Individual Review retain the same first prediction for retraining.
        if __package__:
            from .roi_editor import _preserve_prediction_baseline
        else:
            from roi_editor import _preserve_prediction_baseline
        baseline_channel = self.val_channel
        if baseline_channel is None:
            baseline_channel = prediction_channel(self.filtered_mask_path)
        if baseline_channel is not None:
            _preserve_prediction_baseline(self.filtered_mask_path, baseline_channel)
        state = save_edited_mask(self.filtered_mask_path, self.val_channel, self.filtered_mask, new_mask)
        self.filtered_mask = new_mask
        self._mask_identity = self._prediction_identity()
        self.focused_review = state["status"] == "pending"
        if getattr(self, "review_inside_roi", False):
            self._index_slide_region()
        if self.review_label is not None:
            self._edited_label_ids.add(roi_id)
        roi.update({"bbox-0": y + int(rows.min()), "bbox-1": x + int(cols.min()),
                    "bbox-2": y + int(rows.max()) + 1, "bbox-3": x + int(cols.max()) + 1})
        self.update_roi_display(recalc_roi=False)
        return True

    def _close_review(self):
        if self._mask_editor is not None:
            process, folder, _, _ = self._mask_editor
            self._mask_editor = None
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=0.3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            folder.cleanup()
        if self.on_close_callback:
            self.on_close_callback()
        else:
            self.root.destroy()

    def _index_slide_region(self):
        if self._prediction_identity() != self._mask_identity:
            raise ValueError("The prediction changed. Reopen this image.")
        try:
            self._inside_ids = index_review_region(
                self.project_path, self.val_channel, self.filtered_mask_path, self.filtered_mask)
        except (OSError, ValueError) as exc:
            raise ValueError(f"{exc}\n\nTo review the entire crop, uncheck “Review inside ROI only”.") from exc
        self._outside_ids = self._all_cell_ids - self._inside_ids

    def finish_session(self):
        """Called when all ROIs are done."""
        if self.on_label_review_finished:
            self.on_label_review_finished()
            return
        if self._outside_ids:
            rows = saved_review_rows(self.project_path, self.val_channel)
            remaining = len(self._outside_ids - rows.keys())
            if remaining and not self.repair_review:
                if not self._inside_ids:
                    message = "No cells are inside or touching the drawn ROI."
                elif self._inside_ids.issubset(rows):
                    message = "All cells inside or touching the drawn ROI have been reviewed."
                else:
                    message = "Some cells in the drawn ROI still need review. Reopen this image."
                messagebox.showinfo("Individual Review", f"{message}\n\n"
                                    f"Outside cells left to review: {remaining}. "
                                    "Uncheck “Review inside ROI only” to include them.", parent=self.root)
                self._close_review()
                return
        if self.repair_review:
            state = finalize_if_ready(self.project_path, self.val_channel, self.filtered_mask_path)
            pending = set(state["pending_ids"]).intersection(state.get("repair_review_ids", ()))
            if state["status"] == "unknown" or pending - self._outside_ids:
                messagebox.showwarning("Review unfinished", "Some new objects still need review.")
                return
            if pending:
                messagebox.showinfo("Individual Review", f"{len(pending)} new objects outside the ROI remain. "
                                    "Uncheck “Review inside ROI only” to include them.", parent=self.root)
                self._close_review()
                return
            if self.on_repair_finished:
                self.on_repair_finished()
            elif self.on_close_callback:
                messagebox.showinfo("Individual Review", "All new objects for this image have been reviewed.", parent=self.root)
                self.on_close_callback()
            else:
                self.root.destroy()
            return
        if self.focused_review:
            state = finalize_if_ready(
                self.project_path, self.val_channel, self.filtered_mask_path
            )
            if state["status"] != "current":
                messagebox.showwarning(
                    "Review unfinished",
                    "Some changed cells still need validation. Reopen this sample "
                    "to finish the review.",
                )
                return
            messagebox.showinfo("Complete", "Changed cells verified.")
            if self.on_close_callback:
                self.on_close_callback()
            else:
                self.root.destroy()
            return
        try:
            val_dir = os.path.join(self.project_path, VALIDATION_FOLDER_NAME)
            os.makedirs(val_dir, exist_ok=True)
            marker = (
                get_completion_marker(self.val_channel)
                if self.val_channel is not None
                else "_validation_complete"
            )
            with open(os.path.join(val_dir, marker), "w") as f:
                f.write("done")
        except Exception:
            pass
        messagebox.showinfo("Complete", "All ROIs verified.")
        if self.on_close_callback:
            self.on_close_callback()
        else:
            self.root.destroy()

    def load_data(self):
        try:
            print(f"Loading mask: {self.filtered_mask_path}")
            self.filtered_mask = self._read_prediction()
            
            print("Calculating ROI properties...")
            props_df = pd.DataFrame(regionprops_table(self.filtered_mask, properties=('label', 'bbox')))

            if self.review_label is None:
                change_state = get_change_state(
                    self.project_path, self.val_channel, self.filtered_mask_path
                )
                if self.on_repair_finished and "repair_review_ids" not in change_state:
                    raise ValueError("The repair queue changed. Reopen the repaired image.")
                if change_state["status"] == "unknown":
                    change_state = begin_review(
                        self.project_path, self.val_channel, self.filtered_mask_path
                    )
                    # begin_review may replace the TIFF atomically.
                    self.filtered_mask = self._read_prediction()
                    props_df = pd.DataFrame(regionprops_table(
                        self.filtered_mask, properties=('label', 'bbox')))
            self._all_cell_ids = set(props_df["label"])
            if self.review_inside_roi:
                self._index_slide_region()

            if self.review_label is not None:
                self._saved_label_rows = saved_review_rows(
                    self.project_path, self.val_channel, self.filtered_mask_path, decision=self.review_label,
                )
                props_df = props_df[props_df["label"].isin(self._saved_label_rows)]
            else:
                if change_state["status"] == "pending" and not change_state["pending_ids"]:
                    change_state = finalize_if_ready(
                        self.project_path, self.val_channel, self.filtered_mask_path
                    )
                self.repair_review = "repair_review_ids" in change_state
                if self.repair_review:
                    queued = set(change_state["repair_review_ids"]) & set(change_state["pending_ids"])
                    props_df = props_df[props_df["label"].isin(queued)]
                    if len(props_df) != len(queued):
                        raise ValueError("New object IDs no longer match the mask. Reopen the image.")
                self.focused_review = change_state["status"] == "pending"
                if self.focused_review and not self.repair_review:
                    pending = set(change_state["pending_ids"])
                    props_df = props_df[props_df["label"].isin(pending)]
                    if len(props_df) != len(pending):
                        raise ValueError(
                            "Changed cell IDs no longer match this mask. Reopen the validation window."
                        )
            if self._inside_ids is not None:
                props_df = props_df[props_df["label"].isin(self._inside_ids)]
            if self.slide_review and self.review_label is None and not self.focused_review:
                # An ROI can select any subset of IDs. A saved row count is not
                # a valid cursor when switching between the ROI and whole crop.
                saved = saved_review_rows(self.project_path, self.val_channel)
                if saved and not os.path.exists(self.output_file_path):
                    # Preserve an old channel-neutral TSV when moving to per-channel saves.
                    pd.DataFrame(saved.values()).to_csv(self.output_file_path, sep="\t", index=False)
                props_df = props_df[~props_df["label"].isin(saved)]
            self.props = props_df.to_dict('records')
            self.total_rois = len(self.props)
            if not self._all_cell_ids and self.review_label is None and not self.repair_review:
                raise ValueError("No ROIs found.")
            if not self.total_rois:
                self.finish_session()
                return
            
            print("Loading channel images...")
            global_max = 0
            for i, config in enumerate(self.channel_config):
                img_path = self.channel_file_paths.get(i)
                if img_path and os.path.exists(img_path):
                    img = read_tiff(img_path)
                    self.channel_images[i] = img
                    if img.max() > global_max: global_max = img.max()
                else:
                    self.channel_images[i] = np.zeros_like(self.filtered_mask)

            # Determine Bit Depth for Slider Range
            if global_max > 4095:
                slider_max = 65535 # 16-bit
            elif global_max > 255:
                slider_max = 4095  # 12-bit
            else:
                slider_max = 255   # 8-bit
            
            for s in self.slider_widgets:
                s.config(from_=slider_max, to=0)

            if self.review_label is not None:
                self.update_roi_display(recalc_roi=True)
                return
            if not os.path.exists(self.output_file_path):
                with open(self.output_file_path, 'w') as f: f.write("ROI_ID\tDecision\tNote\n")
            elif not self.focused_review and not self.slide_review:
                try:
                    df_results = pd.read_csv(self.output_file_path, sep='\t')
                    self.current_roi_index = len(df_results)
                except: self.current_roi_index = 0

            if self.current_roi_index >= self.total_rois:
                self.finish_session()
                return
            
            self.update_roi_display(recalc_roi=True)

        except Exception as e:
            messagebox.showerror("Error", str(e))
            if self.on_close_callback: self.on_close_callback()

    def update_roi_display(self, recalc_roi=True):
        if self.current_roi_index >= self.total_rois:
            self.finish_session()
            return
        
        self.is_updating = True 
        kind = "New ROI" if self.repair_review else "ROI"
        info = f"{kind} {self.current_roi_index + 1} / {self.total_rois}"
        if self.review_label is not None:
            info += f"\n{self.review_label}"
        self.info_label.config(text=info)
        
        roi = self.props[self.current_roi_index]
        roi_label = roi['label']
        min_r, min_c, max_r, max_c = roi['bbox-0'], roi['bbox-1'], roi['bbox-2'], roi['bbox-3']
        h, w = self.filtered_mask.shape
        
        # Define Slices
        r1_z, r2_z = max(0, min_r - ROI_PADDING), min(h, max_r + ROI_PADDING)
        c1_z, c2_z = max(0, min_c - ROI_PADDING), min(w, max_c + ROI_PADDING)
        slice_zoom = np.s_[r1_z:r2_z, c1_z:c2_z]
        self._zoom_slice = slice_zoom
        extent_zoom = [c1_z, c2_z, r2_z, r1_z]
        
        r1_m, r2_m = max(0, min_r - MID_CONTEXT_PADDING), min(h, max_r + MID_CONTEXT_PADDING)
        c1_m, c2_m = max(0, min_c - MID_CONTEXT_PADDING), min(w, max_c + MID_CONTEXT_PADDING)
        slice_mid = np.s_[r1_m:r2_m, c1_m:c2_m]
        extent_mid = [c1_m, c2_m, r2_m, r1_m]
        
        r1_c, r2_c = max(0, min_r - CONTEXT_PADDING), min(h, max_r + CONTEXT_PADDING)
        c1_c, c2_c = max(0, min_c - CONTEXT_PADDING), min(w, max_c + CONTEXT_PADDING)
        slice_ctx = np.s_[r1_c:r2_c, c1_c:c2_c]
        extent_ctx = [c1_c, c2_c, r2_c, r1_c]

        # Contour
        mask_z = self.filtered_mask[slice_zoom] == roi_label
        contour_x, contour_y = _roi_contour_xy(mask_z, r1_z, c1_z).T

        # Additive Buffers
        h_z, w_z = (r2_z - r1_z), (c2_z - c1_z)
        h_c, w_c = (r2_c - r1_c), (c2_c - c1_c)
        merged_zoom_rgb = np.zeros((h_z, w_z, 3), dtype=float)
        merged_ctx_rgb = np.zeros((h_c, w_c, 3), dtype=float)

        # Clear Axes
        all_axes = self.col_axes + self.gray_axes + self.mid_axes + [self.ax_merge, self.ax_context]
        for ax in all_axes:
            ax.clear()
            ax.set_facecolor(PLOT_BG)
        
        # Loop Channels
        for i, ax_col, ax_gray, ax_mid in zip(range(self.n_channels), self.col_axes, self.gray_axes, self.mid_axes):
            if i < len(self.channel_config):
                cfg = self.channel_config[i]
                img_full = self.channel_images[i]
                img_m = img_full[slice_mid]
                img_z = img_full[slice_zoom]
                
                vmin = img_m.min()
                if not self.sliders_initialized:
                    auto_max = img_m.max()
                    self.slider_vars[i].set(auto_max)
                vmax = self.slider_vars[i].get()
                if vmax <= vmin: vmax = vmin + 1
                
                norm = plt.Normalize(vmin, vmax) 
                cmap = get_custom_cmap(cfg['color'])
                
                # Plot 1x Colored
                ax_col.imshow(img_z, cmap=cmap, norm=norm, extent=extent_zoom)
                ax_col.plot(contour_x, contour_y, c='white', linewidth=1, linestyle=':')
                
                ax_col.set_title(cfg['name'])
                ax_col.axis('off')
                
                # Plot 1x Gray
                ax_gray.imshow(img_z, cmap='gray', norm=norm, extent=extent_zoom)
                ax_gray.plot(contour_x, contour_y, c='yellow', linewidth=1, linestyle=':')
                
                ax_gray.set_title(f"{cfg['name']} (Gray)")
                ax_gray.axis('off')
                
                # Plot 2x Gray
                ax_mid.imshow(img_m, cmap='gray', norm=norm, extent=extent_mid)
                ax_mid.plot(contour_x, contour_y, c='yellow', linewidth=1.5)
                
                ax_mid.set_title(f"{cfg['name']} (2x)")
                ax_mid.axis('off')
                
                # Merging
                norm_val_z = np.clip((img_z.astype(float) - vmin) / (vmax - vmin + 1e-9), 0, 1)
                img_c = img_full[slice_ctx]
                vmin_c = img_c.min() 
                norm_val_c = np.clip((img_c.astype(float) - vmin_c) / (vmax - vmin_c + 1e-9), 0, 1)
                rgb_weights = cfg.get('rgb_weights', (1.0, 1.0, 1.0))
                for rgb_idx, weight in enumerate(rgb_weights):
                    if weight != 0:
                        merged_zoom_rgb[..., rgb_idx] += norm_val_z * weight
                        merged_ctx_rgb[..., rgb_idx] += norm_val_c * weight
        
        self.sliders_initialized = True
        # Populate entry boxes with the auto-detected max values on first load
        self._sync_entries_from_sliders()

        # Display Merged
        merged_zoom_rgb = np.clip(merged_zoom_rgb, 0, 1)
        merged_ctx_rgb = np.clip(merged_ctx_rgb, 0, 1)

        self.ax_merge.set_title("Merged View (Additive)")
        self.ax_merge.imshow(merged_zoom_rgb, extent=extent_zoom)
        self.ax_merge.plot(contour_x, contour_y, c='yellow', linewidth=1.5)
        self.ax_merge.set_xlim(c1_z, c2_z); self.ax_merge.set_ylim(r2_z, r1_z)
        self.ax_merge.axis('off')

        self.ax_context.set_title("Context View")
        self.ax_context.imshow(merged_ctx_rgb, extent=extent_ctx)
        self.ax_context.plot(contour_x, contour_y, c='yellow', linewidth=2)
        self.ax_context.set_xlim(c1_c, c2_c); self.ax_context.set_ylim(r2_c, r1_c)
        self.ax_context.axis('off')

        self._update_contour_visibility()
        self.is_updating = False
        
        if recalc_roi:
            self.mask_edit_status.config(text="")
            self.decision_var.set("")
            self.decision_status_label.config(text="No decision made", foreground=FG_COLOR)
            self.notes_text.delete("1.0", tk.END)
            if self.review_label is not None:
                saved = self._saved_label_rows[self.props[self.current_roi_index]["label"]]
                self.make_decision(saved["Decision"])
                self.notes_text.insert("1.0", saved["Note"])

    def save_and_next(self, event=None):
        if self._mask_editor is not None:
            return
        decision = self.decision_var.get()
        if not decision:
            messagebox.showwarning("No Decision", "Make a decision first.")
            return
        roi_id = self.props[self.current_roi_index]['label']
        notes = self.notes_text.get("1.0", tk.END).strip().replace("\n", " ").replace("\t", " ")
        if self.review_label is not None:
            try:
                if self._prediction_identity() != self._mask_identity:
                    raise ValueError("The mask changed in another window. Reopen Review completed labels.")
                self._saved_label_rows[roi_id] = revise_saved_decision(
                    self.project_path, self.val_channel, self.filtered_mask_path,
                    self._saved_label_rows[roi_id], decision, notes,
                    mask_edited_here=roi_id in self._edited_label_ids,
                )
                self._edited_label_ids.discard(roi_id)
            except (OSError, ValueError, RuntimeError) as exc:
                messagebox.showerror("Could not save decision", str(exc), parent=self.root)
                return
            self.current_roi_index += 1
            self.update_roi_display(recalc_roi=True)
            return
        if self.focused_review:
            try:
                save_review_decision(
                    self.project_path, self.val_channel,
                    self.filtered_mask_path, roi_id, decision, notes,
                )
            except Exception as exc:
                messagebox.showerror("Could not save decision", str(exc))
                return
            self.current_roi_index += 1
            self.update_roi_display(recalc_roi=True)
            return
        try:
            with open(self.output_file_path, 'a') as f: f.write(f"{roi_id}\t{decision}\t{notes}\n")
        except Exception as e: messagebox.showerror("Error", str(e)); return
        self.current_roi_index += 1
        self.update_roi_display(recalc_roi=True)

    def go_back(self, event=None):
        if self._mask_editor is not None:
            return
        if self.current_roi_index > 0:
            self.current_roi_index -= 1
            if self.review_label is not None:
                self.update_roi_display(recalc_roi=True)
                return
            if self.focused_review:
                target_label = self.props[self.current_roi_index]['label']
                row = get_review_decision(
                    self.project_path, self.val_channel, target_label
                )
                self.update_roi_display(recalc_roi=True)
                if row:
                    self.make_decision(row["Decision"])
                    self.notes_text.insert("1.0", row["Note"])
                return
            
            try:
                df = pd.read_csv(self.output_file_path, sep='\t')
                target_label = self.props[self.current_roi_index]['label']
                row = df[df['ROI_ID'] == target_label]
                if not row.empty:
                    prev_decision = str(row.iloc[0]['Decision'])
                    prev_note = row.iloc[0]['Note']
                    self.make_decision(prev_decision)
                    self.notes_text.delete("1.0", tk.END)
                    if pd.notna(prev_note) and str(prev_note).strip() != "":
                        self.notes_text.insert("1.0", str(prev_note))
                
                df = df[df['ROI_ID'] != target_label]
                df.to_csv(self.output_file_path, sep='\t', index=False)
                
            except Exception as e:
                print(f"Error restoring state: {e}")

            self.update_roi_display(recalc_roi=False)

# =============================================================================
# PROJECT CHOOSER
# =============================================================================
class ProjectChooser:
    def __init__(self, root):
        self.root = root
        self.root.title("Project Chooser")
        setup_dark_theme(self.root)
        self.main_folder = ""
        self.projects = []
        self.label_review_queue = deque()
        self._label_picker = None
        
        # --- BIND CLOSE EVENT TO CLEAN EXIT ---
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        
        self.main_frame = ttk.Frame(root, padding=10); self.main_frame.pack(fill=tk.BOTH, expand=True)
        f_frame = ttk.Frame(self.main_frame); f_frame.pack(fill=tk.X, pady=5)
        ttk.Label(f_frame, text="Main Folder:").pack(side=tk.LEFT)
        self.path_var = tk.StringVar(value="Loading...")
        ttk.Entry(f_frame, textvariable=self.path_var, state="readonly", style="FolderPath.TEntry").pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        ttk.Button(f_frame, text="Browse", command=self.browse).pack(side=tk.LEFT)
        self.listbox = tk.Listbox(self.main_frame, height=15, exportselection=False)
        self.listbox.pack(fill=tk.BOTH, expand=True, pady=5)
        self.listbox.bind('<Double-1>', self.launch)
        self.listbox.bind('<<ListboxSelect>>', self._update_selected_actions)
        self.inside_roi = tk.BooleanVar(root, value=True)
        self.scope_row = ttk.Frame(self.main_frame)
        style = ttk.Style(root)
        style.configure("Scope.TCheckbutton", font=("Arial", 12, "bold"), foreground="#f4f4f4",
                        indicatormargin=(1, 1, 6, 1))
        style.map("Scope.TCheckbutton", background=[("active", DARK_BG)],
                  indicatorcolor=[("selected", "#86b7ff"), ("!selected", "#454545")])
        # Tk's default theme shows a solid square with no check mark on macOS.
        if "alt" in style.theme_names():
            if "Scope.indicator" not in style.element_names():
                style.element_create("Scope.indicator", "from", "alt", "Checkbutton.indicator")
            style.layout("Scope.TCheckbutton", [
                ("Scope.indicator", {"side": "left"}),
                ("Checkbutton.focus", {"children": [("Checkbutton.label", {"sticky": "w"})]}),
            ])
        self.scope_check = ttk.Checkbutton(
            self.scope_row, text="Review inside ROI only", variable=self.inside_roi,
            command=self._change_scope, style="Scope.TCheckbutton")
        self.scope_check.pack(side=tk.LEFT)
        self.scope_hint = ttk.Label(self.scope_row)
        self.scope_hint.pack(side=tk.LEFT, padx=12)
        self.actions = actions = ttk.Frame(self.main_frame)
        actions.pack(fill=tk.X)
        style.configure("ChooseSample.TButton", font=("Arial", 13, "bold"), padding=(14, 10))
        style.map("ReviewLabels.TButton",
                  foreground=[("disabled", "#838383"), ("active", "white")],
                  background=[("disabled", "#343434"), ("active", HIGHLIGHT)])
        self.btn = ttk.Button(actions, text="Choose this image to analyze", style="ChooseSample.TButton",
                              command=self.launch, state=tk.DISABLED)
        self.btn.pack(side=tk.RIGHT)
        self.review_labels_btn = ttk.Button(
            actions, text="Review completed labels (e.g. Maybe)…", style="ReviewLabels.TButton",
            command=self.review_completed_labels, state=tk.DISABLED,
        )
        self.review_labels_btn.pack(side=tk.LEFT)
        menu = tk.Menu(root)
        self.review_menu = tk.Menu(menu, tearoff=False)
        self.review_menu.add_command(label="Review completed labels across images…", state=tk.DISABLED,
                                     command=lambda: self.review_completed_labels(across_images=True))
        menu.add_cascade(label="Review", menu=self.review_menu)
        root.config(menu=menu)
        self.root.geometry("800x500"); self.load_last()

        # Pop in front of the CellMatchR launcher (which spawned this as a
        # subprocess) so the window is not hidden behind the main menu.
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.focus_force()
        self.root.after(600, lambda: self.root.attributes("-topmost", False))

    def on_close(self):
        """Forces the python process to stop the mainloop."""
        self.root.quit()
        self.root.destroy()

    def load_last(self):
        if os.path.exists(CONFIG_FILE):
            try: 
                with open(CONFIG_FILE) as f: self.main_folder = f.read().strip()
                self.path_var.set(self.main_folder); self.find()
            except: pass

    def browse(self):
        self._close_label_picker()
        self.root.lift()
        self.root.attributes("-topmost", True)
        f = filedialog.askdirectory(parent=self.root)
        self.root.attributes("-topmost", False)
        if f: self.main_folder = f; self.path_var.set(f); self.find(); open(CONFIG_FILE, 'w').write(f)

    def _change_scope(self):
        self._close_label_picker()
        self.find()

    def _complete_for_scope(self, sample, channel):
        return (get_channel_validation_status(sample, channel) == "complete"
                or (self.inside_roi.get() and roi_review_complete(sample, channel)))

    def find(self):
        previous = self._selected_sample()
        self.listbox.delete(0, tk.END)
        self.projects = []
        self.btn.config(state=tk.DISABLED)
        self.review_labels_btn.config(state=tk.DISABLED)
        self.review_menu.entryconfigure(0, state=tk.DISABLED)

        if not os.path.isdir(self.main_folder):
            self.scope_row.pack_forget()
            return

        blocked = blocked_samples(self.main_folder)
        for d in sorted(os.listdir(self.main_folder)):
            p = os.path.join(self.main_folder, d)

            if not os.path.isdir(p):
                continue

            if d in blocked or d.startswith(("DEBUG", ".")):
                continue

            # Try multi-channel discovery first
            predicted_chs = get_predicted_channels(p)

            if predicted_chs:
                project = {"path": p, "channels": predicted_chs}
            else:
                # Fall back to PREDICTED_MASK_GLOB_PATTERN (legacy / config-overridden pattern)
                mask_candidates = sorted(matching_paths(p, PREDICTED_MASK_GLOB_PATTERN))
                mask_candidates = [
                    m for m in mask_candidates
                    if "coverage" not in os.path.basename(m).lower()
                    and "combined" not in os.path.basename(m).lower()
                    and "debug" not in os.path.basename(m).lower()
                    and "unfiltered" not in os.path.basename(m).lower()
                ]
                if not mask_candidates:
                    continue

                predicted_mask_path = mask_candidates[-1]
                validation_dir = os.path.join(p, VALIDATION_FOLDER_NAME)
                os.makedirs(validation_dir, exist_ok=True)
                out = os.path.join(validation_dir, OUTPUT_FILENAME)
                project = {"path": p, "mask": predicted_mask_path, "out": out, "channels": None}

            project["label_counts"] = {}
            project["has_roi"] = has_review_region(p)
            project["unfiltered_counts"] = False
            parts = []
            for ch in predicted_chs or [None]:
                rows = saved_review_rows(p, ch)
                complete = get_channel_validation_status(p, ch) == "complete"
                scoped = self.inside_roi.get() and project["has_roi"]
                ids = cached_roi_ids(p, ch) if scoped else None
                if ids is not None:
                    rows = {k: row for k, row in rows.items() if k in ids}
                    complete = complete or bool(ids) and ids.issubset(rows)
                elif scoped and complete:
                    project["unfiltered_counts"] = True
                if complete and (CONFIGURED_VAL_CHANNEL not in predicted_chs or ch == CONFIGURED_VAL_CHANNEL):
                    project["label_counts"][ch] = Counter(row["Decision"] for row in rows.values())
                if ids is not None:
                    status = (f"ROI {len(rows)}/{len(ids)} labeled" if ids else "No cells in ROI")
                    if ids and complete:
                        status += " ✓"
                else:
                    status = f"{len(rows)} labeled" if rows or complete else "–"
                if rows and not complete:
                    status += " · review incomplete"
                parts.append((f"ch{ch}: " if ch is not None else "") + status)
            self.projects.append(project)
            self.listbox.insert(tk.END, f"{d}  [{'   '.join(parts)}]")
            if previous and previous["path"] == p:
                self.listbox.selection_set(tk.END)
        if any(project["has_roi"] for project in self.projects):
            if not self.scope_row.winfo_manager():
                self.scope_row.pack(fill=tk.X, before=self.actions, pady=(3, 9))
            self.scope_hint.config(text=("Includes cells that touch the drawn ROI boundary."
                                         if self.inside_roi.get() else "Includes all cells in the saved crop."))
        else:
            self.scope_row.pack_forget()
        if any(any(project["label_counts"].values()) for project in self.projects):
            self.review_menu.entryconfigure(0, state=tk.NORMAL)
        self._update_selected_actions()


    def _selected_sample(self):
        sel = self.listbox.curselection()
        return self.projects[sel[0]] if sel and sel[0] < len(self.projects) else None


    def _update_selected_actions(self, event=None):
        if event is not None:
            self._close_label_picker()
        project = self._selected_sample()
        self.btn.config(state=tk.NORMAL if project else tk.DISABLED)
        has_labels = project and any(project["label_counts"].values())
        self.review_labels_btn.config(state=tk.NORMAL if has_labels else tk.DISABLED)

    def _select_channel_dialog(self, project_path, channels):
        """Prompt user to pick which channel to validate. Returns channel number or None."""
        dlg = tk.Toplevel(self.root)
        dlg.title("Select Channel to Validate")
        setup_dark_theme(dlg)
        dlg.transient(self.root)
        dlg.grab_set()
        dlg.resizable(False, False)

        result = [None]

        ttk.Label(dlg, text="Select a channel to validate:", font=("Arial", 12, "bold")).pack(padx=20, pady=(15, 8))

        for ch in channels:
            status = get_channel_validation_status(project_path, ch) if project_path else None
            if status == "complete":
                icon, fg = "✓  Complete", "green"
            elif project_path and self.inside_roi.get() and roi_review_complete(project_path, ch):
                icon, fg = "✓  ROI complete", "#63d29b"
            elif status == "needs_review":
                n = len(get_change_state(project_path, ch,
                                         verify_hash=False)["pending_ids"])
                icon, fg = f"Review {n} changed cells", "orange"
            elif status == "review_updated":
                icon, fg = "Review file updated; open to import", "orange"
            elif status == "mask_changed":
                icon, fg = "Mask changed; review needed", "orange"
            elif status == "partial":
                icon, fg = "⟳  In Progress", "orange"
            elif status is None:
                icon, fg = "", FG_COLOR
            else:
                icon, fg = "✗  Not Started", FG_COLOR

            row = ttk.Frame(dlg)
            row.pack(fill=tk.X, padx=20, pady=3)

            def _pick(c=ch):
                result[0] = c
                dlg.destroy()

            ttk.Button(row, text=f"Channel {ch}", command=_pick, width=12).pack(side=tk.LEFT)
            tk.Label(row, text=f"  {icon}", fg=fg, bg=DARK_BG, font=("Arial", 11)).pack(side=tk.LEFT)

        ttk.Button(dlg, text="Cancel", command=dlg.destroy).pack(padx=20, pady=(10, 15), fill=tk.X)
        dlg.wait_window()
        return result[0]

    def _close_label_picker(self):
        if self._label_picker is not None:
            self._label_picker.destroy()
            self._label_picker = None

    def _show_review_label_picker(self, projects, *, on_start):
        decisions = load_decisions()
        labels = {item["word"].casefold(): item["word"] for item in decisions}
        labels[ARTIFACT_WORD.casefold()] = ARTIFACT_WORD
        totals = Counter()
        for project in projects:
            for counts in project["label_counts"].values():
                for word, count in counts.items():
                    # Previously saved labels remain selectable after renaming a button.
                    labels.setdefault(word.casefold(), word)
                    totals[word.casefold()] += count
        if not totals:
            messagebox.showinfo("Review completed labels", "No saved labels from completed reviews.", parent=self.root)
            return

        dlg = tk.Toplevel(self.root)
        self._label_picker = dlg
        dlg.title("Review completed labels")
        dlg.configure(bg=DARK_BG)
        dlg.resizable(False, False)
        dlg.protocol("WM_DELETE_WINDOW", self._close_label_picker)

        ttk.Label(dlg, text="Choose a saved label to review", font=("Arial", 12, "bold")).pack(
            anchor="w", padx=16, pady=(14, 6))
        default = next((item["word"] for item in decisions if item.get("review_default")), None)
        if default is None:
            default = next(word for key, word in labels.items() if totals[key])
        selection = tk.StringVar(dlg, value=default)
        picker = ttk.Combobox(dlg, textvariable=selection, values=tuple(labels.values()),
                              state="readonly", style="ReviewLabel.TCombobox", width=28)
        picker.pack(fill="x", padx=16)
        count_label = ttk.Label(dlg)
        count_label.pack(anchor="w", padx=16, pady=(6, 0))
        actions = ttk.Frame(dlg)
        actions.pack(anchor="e", padx=16, pady=(8, 14))

        def start():
            label = selection.get()
            if totals[label.casefold()]:
                self._close_label_picker()
                on_start(label)

        ttk.Button(actions, text="Cancel", command=self._close_label_picker).pack(side="left", padx=(0, 6))
        review = ttk.Button(actions, text="Start review", command=start)
        review.pack(side="left")

        def update_count(*_):
            count = totals[selection.get().casefold()]
            note = (" in total · ROI filter applied on open"
                    if any(p["unfiltered_counts"] for p in projects) else "")
            count_label.config(text=f"{count} saved {'object' if count == 1 else 'objects'}{note}")
            review.config(state=tk.NORMAL if count else tk.DISABLED)

        picker.bind("<<ComboboxSelected>>", update_count)
        dlg.bind("<Escape>", lambda _event: self._close_label_picker())
        update_count()
        dlg.lift()
        picker.focus_set()

    def review_completed_labels(self, *, across_images=False):
        if self._label_picker is not None:
            self._label_picker.lift()
            return
        projects = self.projects if across_images else [self._selected_sample()]
        if not projects or projects[0] is None:
            return
        self._show_review_label_picker(projects, on_start=lambda label: self._start_label_review(
            projects, label, across_images=across_images))

    def _start_label_review(self, projects, label, *, across_images):
        label_key = label.casefold()
        matches = [(project, ch) for project in projects for ch, counts in project["label_counts"].items()
                   if any(word.casefold() == label_key for word in counts)
                   and self._complete_for_scope(project["path"], ch)]
        if not matches:
            self.find()
            messagebox.showinfo("Review completed labels", f"No completed reviews with the label {label}.",
                                parent=self.root)
            return
        channels = sorted({ch for _, ch in matches if ch is not None})
        if across_images and channels:
            if CONFIGURED_VAL_CHANNEL in channels:
                channel = CONFIGURED_VAL_CHANNEL
            else:
                channel = channels[0] if len(channels) == 1 else self._select_channel_dialog(None, channels)
            if channel is None:
                return
            matches = [(project, ch) for project, ch in matches if ch == channel]
        self.label_review_queue = deque(matches)
        self._open_next_label_review(label)

    def _open_next_label_review(self, label):
        if not self.label_review_queue:
            self.root.deiconify()
            self.find()
            messagebox.showinfo("Review completed labels", f"Finished reviewing {label}.", parent=self.root)
            return
        project, channel = self.label_review_queue.popleft()
        self._open_project(project, channel, review_label=label)

    def launch(self, e=None):
        sel = self.listbox.curselection()
        if not sel:
            return
        self._close_label_picker()
        proj = self.projects[sel[0]]

        predicted_chs = proj["channels"]
        if predicted_chs is None:
            val_channel = None
        elif len(predicted_chs) == 1:
            val_channel = predicted_chs[0]
        elif CONFIGURED_VAL_CHANNEL in predicted_chs:
            val_channel = CONFIGURED_VAL_CHANNEL
        else:
            val_channel = self._select_channel_dialog(proj["path"], predicted_chs)
            if val_channel is None:
                return
        self._open_project(proj, val_channel)

    def _open_project(self, proj, val_channel, *, review_label=None):
        channel_configs = detect_channel_configs(proj["path"])
        if proj["channels"] is None:
            mask_path = proj["mask"]
            out_path = proj["out"]
        else:
            # Find the correct mask for this channel
            mask_candidates = sorted(matching_paths(
                proj["path"], f"*_predict_original_ch{val_channel}*.tif"))
            mask_candidates = [
                m for m in mask_candidates
                if prediction_channel(m) == val_channel
                and "coverage" not in os.path.basename(m).lower()
                and "combined" not in os.path.basename(m).lower()
                and "debug" not in os.path.basename(m).lower()
                and "unfiltered" not in os.path.basename(m).lower()
            ]
            if not mask_candidates:
                self.label_review_queue.clear()
                self.root.deiconify()
                messagebox.showerror("Error", f"No predicted mask found for channel {val_channel}.", parent=self.root)
                return
            mask_path = mask_candidates[-1]

            validation_dir = os.path.join(proj["path"], VALIDATION_FOLDER_NAME)
            os.makedirs(validation_dir, exist_ok=True)
            out_path = os.path.join(validation_dir, get_output_filename(val_channel))

        ch_paths = {}
        for i, cfg in enumerate(channel_configs):
            fs = matching_paths(proj["path"], cfg['glob_pattern'])
            if fs:
                ch_paths[i] = fs[0]
            else:
                print(f"  [WARNING] Missing channel file for {cfg['name']} using pattern {cfg['glob_pattern']}")

        self.root.withdraw()
        top = tk.Toplevel(self.root)
        top.geometry(f"{min(1320, top.winfo_screenwidth() - 60)}x"
                     f"{min(830, top.winfo_screenheight() - 100)}+20+35")
        top.lift()
        top.attributes("-topmost", True)
        top.focus_force()
        top.after(600, lambda: top.attributes("-topmost", False))

        def on_app_close():
            self.label_review_queue.clear()
            top.destroy()
            self.root.deiconify()
            self.find()

        def on_label_review_finished():
            top.after_idle(top.destroy)
            self.root.after_idle(self._open_next_label_review, review_label)

        top.protocol("WM_DELETE_WINDOW", on_app_close)

        try:
            RoiVerifierApp(
                top, proj["path"], mask_path, ch_paths, out_path,
                channel_configs=channel_configs,
                on_close_callback=on_app_close,
                val_channel=val_channel,
                review_label=review_label,
                review_inside_roi=self.inside_roi.get(),
                on_label_review_finished=on_label_review_finished if review_label is not None else None,
            )
        except Exception as exc:
            on_app_close()
            messagebox.showerror("Could not open cell review", str(exc), parent=self.root)

def review_repair_run(root, run, channel):
    """Open only the outstanding new objects, across the repaired fields of this run."""
    if __package__:
        from .roi_editor import _find_samples
    else:
        from roi_editor import _find_samples
    root.withdraw()
    queue = deque()
    for sample in _find_samples(run, channel):
        state = get_change_state(sample["path"], channel, sample["mask"], verify_hash=False)
        if set(state.get("repair_review_ids", ())).intersection(state["pending_ids"]):
            queue.append(sample)
    if not queue:
        messagebox.showinfo("Individual Review", "No new repair objects are waiting for review.", parent=root)
        root.destroy()
        return

    def open_next():
        if not queue:
            root.destroy()
            return
        sample = queue.popleft()
        configs = detect_channel_configs(sample["path"])
        paths = {}
        for index, config in enumerate(configs):
            files = matching_paths(sample["path"], config["glob_pattern"])
            if files:
                paths[index] = files[0]
        top = tk.Toplevel(root)
        top.geometry(f"{min(1320, top.winfo_screenwidth() - 60)}x{min(830, top.winfo_screenheight() - 100)}+20+35")
        top.protocol("WM_DELETE_WINDOW", root.destroy)

        def finished():
            top.destroy()
            root.after_idle(open_next)

        out = os.path.join(sample["path"], VALIDATION_FOLDER_NAME, get_output_filename(channel))
        RoiVerifierApp(top, sample["path"], sample["mask"], paths, out, channel_configs=configs,
                       val_channel=channel, on_close_callback=root.destroy, on_repair_finished=finished)

    open_next()


def _apply_config(config_path: str) -> None:
    """Pre-populate main folder, mask pattern, channel names and colors from CellMatchr config."""
    import json
    global PREDICTED_MASK_GLOB_PATTERN, CHANNEL_NAME_OVERRIDES, CHANNEL_COLOR_OVERRIDES, CONFIGURED_VAL_CHANNEL
    global VALIDATOR_CONFIG
    try:
        with open(config_path) as f:
            cfg = json.load(f)
        VALIDATOR_CONFIG = cfg

        pattern = cfg.get("val_mask_pattern", "").strip()
        if pattern:
            PREDICTED_MASK_GLOB_PATTERN = pattern
            # Extract the pre-selected channel number so the project chooser can skip
            # the redundant "Select Channel to Validate" dialog.
            m = re.search(r"_predict_original_ch(\d+)", pattern)
            if m:
                CONFIGURED_VAL_CHANNEL = int(m.group(1))

        names_str = cfg.get("val_channel_names", "").strip()
        if names_str:
            CHANNEL_NAME_OVERRIDES = {
                i: name.strip()
                for i, name in enumerate(names_str.split(","))
                if name.strip()
            }

        colors_str = cfg.get("val_channel_colors", "").strip()
        if colors_str:
            CHANNEL_COLOR_OVERRIDES = {
                i: color.strip()
                for i, color in enumerate(colors_str.split(","))
                if color.strip()
            }

        main_folder = (
            cfg.get("val_main_folder", "").strip()
            or cfg.get("output_root_folder", "").strip()
        )
        if main_folder and os.path.isdir(main_folder):
            with open(CONFIG_FILE, "w") as f:
                f.write(main_folder)
    except Exception as e:
        print(f"[config] Could not apply {config_path}: {e}")


if __name__ == "__main__":
    import argparse
    _parser = argparse.ArgumentParser(description="CellMatchr Validator")
    _parser.add_argument(
        "--config",
        default=os.path.expanduser("~/.cellmatchr/config.json"),
        help="Path to CellMatchr config JSON",
    )
    _parser.add_argument("--repair-run", help=argparse.SUPPRESS)
    _parser.add_argument("--repair-channel", type=int, help=argparse.SUPPRESS)
    _args, _ = _parser.parse_known_args()
    if not _args.repair_run and os.path.exists(_args.config):
        _apply_config(_args.config)

    root = tk.Tk()
    if _args.repair_run:
        if _args.repair_channel is None:
            _parser.error("--repair-run requires --repair-channel")
        root.after_idle(lambda: review_repair_run(root, _args.repair_run, _args.repair_channel))
    else:
        app = ProjectChooser(root)
    root.mainloop()
