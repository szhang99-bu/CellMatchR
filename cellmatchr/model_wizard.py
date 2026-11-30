"""Step 3 dialog for previewing models on the same small patch."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory, mkdtemp
import tkinter as tk
from tkinter import filedialog, scrolledtext, ttk

from PIL import Image, ImageTk

from .config import PREPROCESS_LABELS, per_channel_model_enabled
from .model_download import (DOWNLOADS_TITLE, built_in_model_id, model_choice_label,
                             model_is_downloaded, model_stage)
from .model_wizard_compute import crop_box, display_image, patch_pixels, preprocessing_choices, write_json


# Set only after a manual comparison. Keys are (signal type, displayed model name).
SUGGESTED_PREPROCESSING = {}


def open_model_downloads(parent, models, track_process):
    """Download built-in models one at a time and keep their output available."""
    existing = getattr(parent, "_cellmatchr_download_window", None)
    if existing is not None and existing.winfo_exists():
        existing.deiconify()
        existing.lift()
        existing.grab_set()
        return existing
    built_in = {name: settings for name, settings in models.items()
                if not any(value for key, value in settings.items() if key.endswith("_model_path"))}
    available = {}
    previous_grab = parent.grab_current()
    window = tk.Toplevel(parent)
    parent._cellmatchr_download_window = window
    window._download_active = False
    window.transient(parent)
    window.title(DOWNLOADS_TITLE)
    frame = ttk.Frame(window, padding=16)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="Approximate weight sizes. First use may also install the runtime.").pack(anchor="w")
    choice = ttk.Combobox(frame, state="readonly", width=55)
    choice.pack(fill="x", pady=8)
    ttk.Label(frame, text="Downloaded models:", font=("TkDefaultFont", 10, "bold")).pack(anchor="w")
    inventory = ttk.Frame(frame)
    inventory.pack(fill="x", pady=(4, 8))
    inventory.columnconfigure(0, weight=1)
    downloaded_list = ttk.Treeview(inventory, show="tree", selectmode="none", height=1)
    downloaded_list.grid(row=0, column=0, sticky="ew")
    inventory_scroll = ttk.Scrollbar(inventory, orient="vertical", command=downloaded_list.yview)
    inventory_scroll.grid(row=0, column=1, sticky="ns")
    downloaded_list.configure(yscrollcommand=inventory_scroll.set)
    status = ttk.Label(frame, wraplength=480)
    status.pack(anchor="w")
    output = scrolledtext.ScrolledText(frame, height=8, width=67, wrap="word", state="disabled")
    output.pack(fill="both", expand=True, pady=8)
    temp = TemporaryDirectory(prefix="cellmatchr-model-download-")
    log = Path(temp.name) / "download.log"
    process = None
    last_size = -1

    def poll():
        nonlocal process, last_size
        if not window.winfo_exists():
            return
        try:
            size = log.stat().st_size
            if size != last_size and window.state() != "withdrawn":
                with log.open("rb") as source:
                    source.seek(max(0, size - 24000))
                    lines = source.read().decode("utf-8", errors="replace")
                output.configure(state="normal")
                output.delete("1.0", "end")
                output.insert("1.0", lines)
                output.see("end")
                output.configure(state="disabled")
                last_size = size
        except OSError:
            pass
        detail = model_stage(log)
        if process.poll() is None:
            if detail:
                status.configure(text=detail)
            window.after(400, poll)
            return
        status.configure(text=("Model ready." if process.returncode == 0
                               else "Could not prepare this model. The log below shows the reason."))
        process = None
        window._download_active = False
        if window.state() == "withdrawn":
            close()
            return
        refresh_models()

    def launch(args):
        nonlocal process, last_size
        try:
            with log.open("wb") as stream:
                process = subprocess.Popen(
                    [sys.executable, "-u", "-m", "cellmatchr.model_download", *args],
                    cwd=Path(__file__).resolve().parent.parent, stdout=stream, stderr=subprocess.STDOUT)
        except OSError as exc:
            status.configure(text=str(exc))
            return
        track_process(process, DOWNLOADS_TITLE)
        window._download_active = True
        last_size = -1
        status.configure(text=f"Preparing {choice.get()}…")
        update_actions()
        poll()

    def start():
        settings = available.get(choice.get())
        if settings:
            launch([settings["seg_backend"], built_in_model_id(settings)])

    def import_weights():
        model = available[choice.get()]["seg_model_type"]
        paths = filedialog.askopenfilenames(
            parent=window, title="Select the original model weights and decoder")
        if paths:
            launch(["--import-microsam", model, *paths])

    def update_actions(_event=None):
        settings = available.get(choice.get())
        enabled = process is None and settings is not None
        choice.configure(state="readonly" if process is None and available else "disabled")
        download.configure(state="normal" if enabled else "disabled")
        import_button.configure(state="normal" if enabled and settings["seg_backend"] == "microsam"
                                else "disabled")

    def refresh_models():
        downloaded = []
        available.clear()
        for name, settings in built_in.items():
            if model_is_downloaded(settings):
                downloaded.append(name)
            else:
                available[model_choice_label(name, settings)] = settings
        for item in downloaded_list.get_children():
            downloaded_list.delete(item)
        for name in downloaded or ("None yet.",):
            downloaded_list.insert("", "end", text=name)
        downloaded_list.configure(height=max(1, min(len(downloaded), 6)))
        if len(downloaded) > 6:
            inventory_scroll.grid()
        else:
            inventory_scroll.grid_remove()
        selection = choice.get()
        choice.configure(values=tuple(available))
        choice.set(selection if selection in available else
                   next(iter(available), "All pretrained models are downloaded"))
        update_actions()

    def close():
        if window.grab_current() is window:
            window.grab_release()
            if previous_grab is not None and previous_grab.winfo_exists():
                previous_grab.grab_set()
        if process is not None:
            window.withdraw()
            return
        window.destroy()
        temp.cleanup()

    buttons = ttk.Frame(frame)
    buttons.pack(fill="x")
    download = ttk.Button(buttons, text="Download selected model", command=start)
    download.pack(side="right")
    ttk.Button(buttons, text="Close", command=close).pack(side="right", padx=5)
    import_button = ttk.Button(buttons, text="Import Micro-SAM weights…", command=import_weights)
    import_button.pack(side="left")
    choice.bind("<<ComboboxSelected>>", update_actions)
    refresh_models()
    window.protocol("WM_DELETE_WINDOW", close)
    window.bind("<Escape>", lambda _event: close())
    window.grab_set()
    return window


class ModelWizard:
    def __init__(self, root, config, models, defaults, apply_model, track_process, saved=None):
        self.config = config
        self.models = models
        self.selected = list(defaults)
        self.apply_model = apply_model
        self.track_process = track_process
        self.preview = None
        self.center = None
        self.box = None
        self.process = None
        self.job = None
        self.model_stage = ("", "")
        self.stop_requested = False
        self.closing = False
        self.applying = False
        self.images = {}
        self._result_tiles = {}
        self._selected_result = None
        self._selected_tile = None
        self._mask_holds = set()
        self._mask_release_job = None
        self._mask_focus_job = None
        self._fullscreen_button = None
        self._patch_redraw_job = None
        self._rendered_canvas_sizes = None
        self._overview_preview = (None, None)
        self._patch_preview = (None, None)
        self.temp = TemporaryDirectory(prefix="cellmatchr-model-wizard-")
        self.scratch = Path(self.temp.name)

        self.window = tk.Toplevel(root)
        self.window.title("Model Selection Wizard")
        # Aqua transient windows cannot enter a full-screen Space.
        if sys.platform != "darwin":
            self.window.transient(root)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        self.window.geometry(f"{min(1420, root.winfo_screenwidth() - 65)}x"
                             f"{min(880, root.winfo_screenheight() - 100)}")
        self.window.columnconfigure(0, weight=1)
        self.window.rowconfigure(1, weight=1)
        self.window.bind("<Escape>", self._escape)
        for key in ("h", "H"):
            self.window.bind(f"<KeyPress-{key}>", self._hold_masks_with_key)
            self.window.bind(f"<KeyRelease-{key}>", self._release_masks_with_key)
        self.window.bind("<FocusOut>", self._check_mask_focus)

        self.heading = ttk.Label(self.window, text="Choose a patch", font=("TkDefaultFont", 16, "bold"))
        self.heading.grid(row=0, column=0, sticky="w", padx=18, pady=(14, 7))
        self.body = ttk.Frame(self.window, padding=(18, 0))
        self.body.grid(row=1, column=0, sticky="nsew")
        self.footer = ttk.Frame(self.window, padding=(18, 8))
        self.footer.grid(row=2, column=0, sticky="ew")
        self.footer.columnconfigure(0, weight=1)
        self.status = ttk.Label(self.footer, text="Opening the first image…", wraplength=670)
        self.status.grid(row=0, column=0, columnspan=3, sticky="w")
        self.progress = ttk.Progressbar(self.footer, mode="indeterminate")
        self.progress.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(5, 9))
        self.primary = ttk.Button(self.footer, text="Compare models", command=self._compare, state="disabled")
        self.primary.grid(row=2, column=2, sticky="e", padx=(8, 0))
        self.close_button = ttk.Button(self.footer, text="Close", command=self.close)
        self.close_button.grid(row=2, column=1, sticky="e")
        self.change_button = ttk.Button(self.footer, text="Change channel, patch, or models",
                                        command=self._change_comparison)
        self.window.grab_set()

        if saved:
            self.preview = saved["preview"]
            self.job = saved["folder"]
            self.box = saved["box"]
            self.result_models = saved["models"]
            self.channel = tk.StringVar(self.window, value=str(saved["channel"]))
            self.size = tk.StringVar(self.window, value="1024")
            self.progress.grid_remove()
            self.window.update_idletasks()
            self._show_results(saved["results"])
        else:
            self._prepare()

    def _change_comparison(self):
        self.change_button.grid_remove()
        self.primary.configure(text="Compare models", command=self._compare, state="disabled")
        if "channels" in self.preview:
            self._show_picker()
        else:
            self._prepare()

    def _prepare(self):
        if self.applying:
            return
        self._clear()
        self.box = self.center = None
        self.heading.configure(text="Choose a patch")
        self.status.configure(text="Opening the first image…")
        self.primary.configure(state="disabled")
        self.progress.configure(mode="indeterminate")
        self.progress.grid()
        self.progress.start(50)
        settings = self.scratch / "settings.json"
        try:
            write_json(settings, self.config)
            self._start("prepare", settings)
        except (OSError, ValueError) as exc:
            self._show_error(f"Could not open the first image. {exc}")

    def _start(self, action, settings):
        self.job = settings.parent
        log = self.job / "wizard.log"
        with log.open("wb") as stream:
            self.process = subprocess.Popen(
                [sys.executable, "-u", "-m", "cellmatchr.model_wizard_compute", action, str(settings)],
                cwd=Path(__file__).resolve().parents[1], stdout=stream, stderr=subprocess.STDOUT)
        self.track_process(self.process, "Model Selection Wizard")
        self.window.after(120, self._poll, action, log)

    def _poll(self, action, log):
        progress = self.job / "progress.json"
        data = json.loads(progress.read_text(encoding="utf-8")) if progress.exists() else None
        if action == "compare" and data:
            count = len(data["results"])
            partial = data.get("current_results")
            if partial and Path(partial).is_file():
                count += len(json.loads(Path(partial).read_text(encoding="utf-8")))
            self.progress.configure(value=count)
            current = data["current"]
            if current:
                info = f"{count} of {data['total']} previews finished · {current}"
                detail = model_stage(data["current_log"]) if data.get("current_log") else ""
                if detail:
                    self.model_stage = (current, detail)
                elif current == self.model_stage[0]:
                    detail = self.model_stage[1]
                if detail:
                    info += f"\n{detail}"
                if self.stop_requested:
                    info += " · Stopping after this preview"
                self.status.configure(text=info)
        exit_code = self.process.poll()
        if exit_code is None:
            self.window.after(350, self._poll, action, log)
            return
        self.process = None
        if self.closing:
            self.close()
            return
        self.close_button.configure(text="Close", state="normal")
        self.progress.stop()
        self.progress.grid_remove()
        if exit_code:
            if action == "compare":
                self.primary.configure(text="Compare models", command=self._compare, state="normal")
                self._set_picker_enabled(True)
            self._show_error("The wizard could not finish this preview.", log)
        elif action == "prepare":
            self.preview = json.loads((self.scratch / "preview.json").read_text(encoding="utf-8"))
            self._show_picker()
        else:
            # Read the final result after the child exits, even if it wrote progress during this poll.
            data = json.loads(progress.read_text(encoding="utf-8"))
            self._show_results(data["results"])

    def _show_error(self, text, log=None):
        self.progress.stop()
        self.progress.grid_remove()
        self.status.configure(text=text)
        if log:
            self._show_log(log)

    def _show_log(self, path):
        dialog = tk.Toplevel(self.window)
        dialog.title("Model preview log")
        dialog.transient(self.window)
        output = scrolledtext.ScrolledText(dialog, width=96, height=23, wrap="word")
        output.pack(fill="both", expand=True, padx=12, pady=12)
        with Path(path).open("rb") as stream:
            stream.seek(max(0, Path(path).stat().st_size - 24_000))
            output.insert("1.0", stream.read().decode("utf-8", errors="replace"))
        output.configure(state="disabled")
        output.see("end")
        dialog.focus_set()
        dialog.grab_set()

        def dismiss():
            dialog.destroy()
            self.window.grab_set()

        ttk.Button(dialog, text="Close", command=dismiss).pack(pady=(0, 10))
        dialog.protocol("WM_DELETE_WINDOW", dismiss)
        dialog.bind("<Escape>", lambda _event: dismiss())

    def _clear(self):
        self._cancel_patch_redraw()
        self._rendered_canvas_sizes = None
        self._cancel_mask_timers()
        self._mask_holds.clear()
        self._result_tiles.clear()
        self._selected_result = self._selected_tile = None
        self._fullscreen_button = None
        for child in self.body.winfo_children():
            child.destroy()
        self.images.clear()

    def _show_picker(self):
        if self.applying:
            return
        self._clear()
        self.close_button.configure(text="Close")
        self.heading.configure(text="Choose a patch")
        ttk.Label(self.body, text=self.preview["sample"], font=("TkDefaultFont", 11, "bold"),
                  wraplength=890).pack(anchor="w")
        ttk.Label(self.body, text="Compare one channel at a time. Pick a patch with clear cells and some dim cells.").pack(
            anchor="w", pady=(2, 6))

        channels = self.preview["channels"]
        requested = [part.strip() for part in self.config.get("seg_channels", "").split(",") if part.strip()]
        separate = per_channel_model_enabled(self.config, requested)
        if separate:
            channels = {channel: channels[channel] for channel in requested if channel in channels}
            if not channels:
                self.primary.configure(state="disabled")
                self._show_error("None of the selected channels are available in the first image.")
                return
        if not hasattr(self, "channel"):
            assigned = (self.config.get("seg_per_channel_models") or {}) if separate else {}
            first = next((part for part in requested if part in channels and part not in assigned), next(iter(channels)))
            self.channel = tk.StringVar(self.window, value=first)
            self.size = tk.StringVar(self.window, value="1024")
        elif self.channel.get() not in channels:
            self.channel.set(next(iter(channels)))
        controls = ttk.Frame(self.body)
        controls.pack(fill="x", pady=(0, 7))
        ttk.Label(controls, text="Channel").pack(side="left")
        self.channel_select = ttk.Combobox(controls, textvariable=self.channel,
                                           values=list(channels), width=5, state="readonly")
        self.channel_select.pack(side="left", padx=(6, 18))
        self.channel_select.bind("<<ComboboxSelected>>", lambda _event: self._redraw_patch())
        ttk.Label(controls, text="Patch size (pixels)").pack(side="left")
        self.size_select = ttk.Combobox(controls, textvariable=self.size,
                                        values=("512", "768", "1024"), width=6, state="readonly")
        self.size_select.pack(side="left", padx=6)
        self.size_select.bind("<<ComboboxSelected>>", lambda _event: self._redraw_patch())
        self.patch_size = ttk.Label(controls, text="")
        self.patch_size.pack(side="left", padx=5)

        images = ttk.Frame(self.body)
        images.pack(fill="both", expand=True)
        images.columnconfigure((0, 1), weight=1, uniform="picker")
        images.rowconfigure(1, weight=1)
        ttk.Label(images, text="First image").grid(row=0, column=0, sticky="w")
        ttk.Label(images, text="Selected patch · click to refine").grid(row=0, column=1, sticky="w", padx=(10, 0))
        self.overview = tk.Canvas(images, background="#151722", highlightthickness=0, width=240, height=240)
        self.overview.grid(row=1, column=0, sticky="nsew", pady=5)
        self.overview.bind("<Button-1>", self._choose_center)
        self.overview.bind("<Configure>", self._schedule_patch_redraw)
        self.detail = tk.Canvas(images, background="#151722", highlightthickness=0, width=240, height=240)
        self.detail.grid(row=1, column=1, sticky="nsew", padx=(10, 0), pady=5)
        self.detail.bind("<Button-1>", self._refine_center)
        self.detail.bind("<Configure>", self._schedule_patch_redraw)
        selection = ttk.Frame(self.body)
        selection.pack(fill="x", pady=(7, 1))
        selection.columnconfigure(0, weight=1)
        selection.columnconfigure(2, weight=1)
        ttk.Label(selection, text="Models to compare", font=("TkDefaultFont", 10, "bold")).grid(
            row=0, column=0, sticky="w")
        ttk.Label(selection, text="Add another model").grid(row=0, column=2, sticky="w", padx=(14, 0))
        self.model_list = tk.Listbox(selection, height=4, width=32, exportselection=False)
        self.model_list.grid(row=1, column=0, rowspan=2, sticky="nsew")
        bar = ttk.Scrollbar(selection, orient="vertical", command=self.model_list.yview)
        bar.grid(row=1, column=1, rowspan=2, sticky="ns")
        self.model_list.configure(yscrollcommand=bar.set)
        self.add_choice = ttk.Combobox(selection, state="readonly", width=28)
        self.add_choice.grid(row=1, column=2, sticky="ew", padx=(14, 6), pady=(0, 3))
        self.add_button = ttk.Button(selection, text="Add", command=self._add_model)
        self.add_button.grid(row=1, column=3, sticky="w")
        self.remove_button = ttk.Button(selection, text="Remove selected", command=self._remove_model)
        self.remove_button.grid(row=2, column=2, sticky="w", padx=(14, 0))

        self.primary.configure(text="Compare models", command=self._compare)
        self.status.configure(text="First use may download model weights. The preview shows proposals before object filters.")
        self._refresh_models()
        self._redraw_patch()

    def _source(self):
        return self.preview["channels"][self.channel.get()]

    def _canvas_sizes(self):
        return tuple((canvas.winfo_width(), canvas.winfo_height())
                     for canvas in (self.overview, self.detail))

    def _cancel_patch_redraw(self):
        if self._patch_redraw_job is not None:
            self.window.after_cancel(self._patch_redraw_job)
            self._patch_redraw_job = None

    def _schedule_patch_redraw(self, _event=None):
        self._cancel_patch_redraw()
        if self._canvas_sizes() != self._rendered_canvas_sizes:
            self._patch_redraw_job = self.window.after(75, self._run_patch_redraw)

    def _run_patch_redraw(self):
        self._patch_redraw_job = None
        self._redraw_patch()

    def _draw_image(self, canvas, image):
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if min(width, height) < 2:
            return None
        scale = min(width / image.width, height / image.height)
        image = image.resize((max(1, round(image.width*scale)), max(1, round(image.height*scale))),
                             Image.Resampling.LANCZOS)
        self.images[canvas] = ImageTk.PhotoImage(image, master=canvas)
        x, y = (width - image.width) // 2, (height - image.height) // 2
        canvas.create_image(x, y, image=self.images[canvas], anchor="nw")
        return x, y, image.width, image.height

    def _redraw_patch(self):
        self._cancel_patch_redraw()
        self._rendered_canvas_sizes = self._canvas_sizes()
        source = self._source()
        width, height = source["width"], source["height"]
        overview_path = source["overview"]
        if overview_path != self._overview_preview[0]:
            with Image.open(overview_path) as overview:
                self._overview_preview = (overview_path, overview.copy())
        self.overview_rect = self._draw_image(self.overview, self._overview_preview[1])
        if self.center is None:
            self.detail.delete("all")
            self.detail.create_text(self.detail.winfo_width() / 2, self.detail.winfo_height() / 2,
                                    text="Click the first image to preview a patch", fill="#cdd6f4")
            return
        self.box = crop_box(*self.center, int(self.size.get()), width, height)
        left, top, right, bottom = self.box
        self.patch_size.configure(text=f"Selected {right-left} × {bottom-top}")
        if self.overview_rect:
            x, y, w, h = self.overview_rect
            self.overview.create_rectangle(x + left*w/width, y + top*h/height,
                                           x + right*w/width, y + bottom*h/height,
                                           outline="#ffd15c", width=2)
        patch_key = (overview_path, self.box)
        if patch_key != self._patch_preview[0]:
            patch = patch_pixels(source, self.box, self.preview["brightfield"])
            self._patch_preview = (patch_key, display_image(patch))
        self.detail_rect = self._draw_image(self.detail, self._patch_preview[1])
        self._update_compare_button()

    @staticmethod
    def _relative_click(event, rect):
        if rect is None:
            return None
        left, top, width, height = rect
        if left <= event.x < left + width and top <= event.y < top + height:
            return (event.x-left) / width, (event.y-top) / height
        return None

    def _choose_center(self, event):
        point = self._relative_click(event, getattr(self, "overview_rect", None))
        if point is not None and self.process is None:
            source = self._source()
            self.center = (point[0] * source["width"], point[1] * source["height"])
            self._redraw_patch()

    def _refine_center(self, event):
        point = self._relative_click(event, getattr(self, "detail_rect", None))
        if point is not None and self.box is not None and self.process is None:
            left, top, right, bottom = self.box
            self.center = (left + point[0]*(right-left), top + point[1]*(bottom-top))
            self._redraw_patch()

    def _set_picker_enabled(self, enabled):
        for control in (self.channel_select, self.size_select, self.add_choice):
            control.configure(state="readonly" if enabled else "disabled")
        for control in (self.model_list, self.add_button, self.remove_button):
            control.configure(state="normal" if enabled else "disabled")
        if enabled:
            self._refresh_models()

    def _refresh_models(self):
        self.model_list.delete(0, "end")
        for model in self.selected:
            self.model_list.insert("end", model)
        self._additional_models = {
            model_choice_label(name, settings): name for name, settings in self.models.items()
            if name not in self.selected
        }
        additional = list(self._additional_models)
        self.add_choice.configure(values=additional)
        self.add_choice.set(additional[0] if additional else "")
        self.add_button.configure(state="normal" if additional else "disabled")
        self._update_compare_button()

    def _update_compare_button(self):
        self.primary.configure(text="Compare previews" if len(self.selected) == 1 else "Compare models",
                               state="normal" if self.box and self.selected and self.process is None else "disabled")

    def _add_model(self):
        name = self._additional_models.get(self.add_choice.get())
        if name in self.models and name not in self.selected:
            self.selected.append(name)
            self._refresh_models()
            self.model_list.see("end")

    def _remove_model(self):
        selection = self.model_list.curselection()
        if selection:
            self.selected.pop(selection[0])
            self._refresh_models()

    def _compare(self):
        if self.process or self.box is None or not self.selected:
            return
        try:
            job = Path(mkdtemp(prefix="comparison-", dir=self.scratch))
            settings = job / "settings.json"
            models = [(name, self.models[name]) for name in self.selected]
            brightfield = self.preview["brightfield"]
            write_json(settings, {"config": self.config, "source": self._source(), "box": self.box,
                                  "brightfield": brightfield, "models": models,
                                  "compare_preprocessing": True})
            self._start("compare", settings)
        except (OSError, ValueError) as exc:
            self._show_error(f"Could not start the comparison. {exc}")
            return
        self.stop_requested = False
        self.result_models = dict(models)
        self._set_picker_enabled(False)
        self.primary.configure(state="disabled")
        self.close_button.configure(text="Stop after current preview")
        self.status.configure(text="Preparing the preprocessing comparisons…")
        total = sum(len(preprocessing_choices(settings, brightfield)) for _, settings in models)
        self.progress.configure(mode="determinate", maximum=total, value=0)
        self.progress.grid()

    def _show_results(self, results):
        self.comparison_results = results
        self.result_models.update({item["name"]: item["settings"] for item in results if "settings" in item})
        rows = {}
        for result in results:
            model = result.get("model", result["name"])
            settings = self.result_models[result["name"]]
            key = ("seg_microsam2_preprocess_mode" if settings.get("seg_backend") == "microsam2"
                   else "seg_preprocess_mode")
            method = result.get("preprocessing") or settings.get(key) or ""
            rows.setdefault(model, {})[method] = result
        available = dict.fromkeys(method for row in rows.values() for method in row)
        methods = ["native"] + [method for method in PREPROCESS_LABELS if method != "native" and method in available]
        methods.extend(method for method in available if method not in methods)

        self._clear()
        self.heading.configure(text=f"Compare predictions · Channel {self.channel.get()}")
        self.primary.configure(text="Confirm selection", command=self._apply_selection, state="disabled")
        self.change_button.grid(row=2, column=0, sticky="w")
        width = self.box[2] - self.box[0]
        height = self.box[3] - self.box[1]
        ttk.Label(self.body, text="Click a result, then confirm to apply its model and preprocessing.",
                  font=("TkDefaultFont", 12, "bold")).pack(anchor="w")
        ttk.Label(self.body, text=f"Each column uses a different way to prepare the same {width} × {height} "
                  "pixel patch before segmentation. Outlines are shown on the original image.",
                  wraplength=940).pack(anchor="w", pady=(4, 0))
        ttk.Label(self.body, text="Suggested highlights mark methods that have worked well in practice. "
                  "Results vary by image.", wraplength=940).pack(anchor="w", pady=(3, 10))

        if rows:
            self._zoomed = False
            self._result_controls()
            self._show_result_grid(rows, methods)
        successful = sum("overlay" in result for result in results)
        message = (f"{successful} of {len(results)} previews ready. Scroll across for more methods "
                   "and down for more models." if results else "The comparison stopped before any previews were ready.")
        self.status.configure(text=message)

    def _result_controls(self):
        controls = ttk.Frame(self.body)
        controls.pack(fill="x", pady=(0, 9))
        self._full_patch_button = ttk.Button(controls, text="Full patch", state="disabled",
                                             command=lambda: self._zoom_results(False))
        self._full_patch_button.pack(side="left")
        self._zoom_button = ttk.Button(controls, text="2× center", command=lambda: self._zoom_results(True))
        self._zoom_button.pack(side="left", padx=(6, 16))
        self._hide_roi_button = ttk.Button(controls, text="Hold to hide ROIs (H)", takefocus=False)
        self._hide_roi_button.pack(side="left")
        self._hide_roi_button.bind("<ButtonPress-1>", lambda _event: self._hold_masks("mouse", True))
        self._hide_roi_button.bind("<ButtonRelease-1>", lambda _event: self._hold_masks("mouse", False))
        self._fullscreen_button = ttk.Button(controls, text="Full screen", command=self._toggle_fullscreen)
        self._fullscreen_button.pack(side="right")
        self._update_fullscreen_button()

    def _toggle_fullscreen(self):
        self.window.attributes("-fullscreen", not self.window.attributes("-fullscreen"))
        self._update_fullscreen_button()

    def _update_fullscreen_button(self):
        if self._fullscreen_button is not None:
            self._fullscreen_button.configure(text="Exit full screen" if self.window.attributes("-fullscreen")
                                             else "Full screen")

    def _escape(self, _event):
        if self.window.attributes("-fullscreen"):
            self._toggle_fullscreen()
        else:
            self.close()
        return "break"

    def _show_result_grid(self, rows, methods):
        grid = ttk.Frame(self.body)
        grid.pack(fill="both", expand=True)
        grid.columnconfigure(1, weight=1)
        grid.rowconfigure(1, weight=1)
        label_width = 174
        header_height = 52
        side = max(172, min(260, (self.window.winfo_width() - label_width - 64) // 4 - 28))
        self._result_side = side
        self._source_side = label_width - 20
        column_width, row_height = side + 16, side + 50
        content_width, content_height = column_width * len(methods), row_height * len(rows)
        background = self.window.cget("background")
        dark = sum(self.window.winfo_rgb(background)) < 1.5 * 65535
        model_ink, muted = ("#a9c0ff", "#b5bfca") if dark else ("#294fa0", "#516071")
        header_color, header_ink = ("#27354a", "#dcecff") if dark else ("#e4edf8", "#153b64")
        line, highlight = ("#667487", "#80c8bb") if dark else ("#bbc5d1", "#267868")
        font = ("TkDefaultFont", 10, "bold")
        model_font = ("TkDefaultFont", 16, "bold")
        checkpoint_font = ("TkDefaultFont", 13)

        corner = tk.Canvas(grid, width=label_width, height=header_height, bg=header_color, highlightthickness=0)
        headers = tk.Canvas(grid, height=header_height, bg=header_color, highlightthickness=0)
        models = tk.Canvas(grid, width=label_width, bg=background, highlightthickness=0)
        self._source_canvas = models
        results = tk.Canvas(grid, bg=background, highlightthickness=0, xscrollincrement=1, yscrollincrement=1)
        corner.grid(row=0, column=0, sticky="nsew")
        headers.grid(row=0, column=1, sticky="ew")
        models.grid(row=1, column=0, sticky="ns")
        results.grid(row=1, column=1, sticky="nsew")
        corner.create_text(10, header_height / 2, anchor="w", text="Model / source patch",
                           fill=header_ink, font=font)
        xbar = ttk.Scrollbar(grid, orient="horizontal", command=results.xview)
        ybar = ttk.Scrollbar(grid, orient="vertical", command=results.yview)
        xbar.grid(row=2, column=1, sticky="ew")
        ybar.grid(row=1, column=2, sticky="ns")
        headers.configure(scrollregion=(0, 0, content_width, header_height))
        models.configure(scrollregion=(0, 0, label_width, content_height))
        results.configure(scrollregion=(0, 0, content_width, content_height))
        for column, method in enumerate(methods):
            label = "Raw input" if method == "native" else PREPROCESS_LABELS.get(method, method or "Saved settings")
            headers.create_text(column * column_width + 8, header_height / 2, anchor="w",
                                text=label, width=side, fill=header_ink, font=font)

        model_titles = []

        def scroll_headers(first, last):
            xbar.set(first, last)
            headers.xview_moveto(first)

        def scroll_models(first, last):
            ybar.set(first, last)
            models.yview_moveto(first)
            top = models.canvasy(0)
            for row_top, banner, banner_height, labels in model_titles:
                y = max(row_top, min(top, row_top + row_height - banner_height - 2))
                models.coords(banner, 0, y, label_width, y + banner_height)
                for item, offset in labels:
                    models.coords(item, 10, y + offset)

        results.configure(xscrollcommand=scroll_headers, yscrollcommand=scroll_models)

        def scroll(event):
            horizontal = bool(event.state & 1)
            view = results.xview_scroll if horizontal else results.yview_scroll
            if event.num in (4, 5):
                delta = -48 if event.num == 4 else 48
            elif sys.platform == "darwin":
                delta = -16 * event.delta
            else:
                delta = round(-48 * event.delta / 120)
            view(delta, "units")
            return "break"

        def bind_scroll(widget):
            for sequence in ("<MouseWheel>", "<Shift-MouseWheel>", "<Button-4>", "<Button-5>"):
                widget.bind(sequence, scroll)

        for widget in (corner, headers, models, results):
            bind_scroll(widget)

        def show_focused_tile(_event, x, y):
            left, top = results.canvasx(0), results.canvasy(0)
            width, height = results.winfo_width(), results.winfo_height()
            if x < left:
                results.xview_moveto(x / content_width)
            elif x + side + 4 > left + width:
                results.xview_moveto(min(x, x + side + 4 - width) / content_width)
            if y < top:
                results.yview_moveto(y / content_height)
            elif y + side + 4 > top + height:
                results.yview_moveto(min(y, y + side + 4 - height) / content_height)

        signal_type = "brightfield" if self.preview["brightfield"] else "fluorescence"
        for row_index, (model, variants) in enumerate(rows.items()):
            top = row_index * row_height
            bottom = top + row_height - 1
            for canvas, end in ((models, label_width), (results, content_width)):
                canvas.create_line(0, bottom, end, bottom, fill=line)
            source = models.create_image(10, top, anchor="nw", tags=("source_patch",))
            banner = models.create_rectangle(0, top, label_width, top, fill=background, outline="")
            name, _, checkpoint = model.partition(" · ")
            title = models.create_text(10, top + 10, anchor="nw", text=name, tags=("model_title",),
                                       width=label_width - 20, fill=model_ink, font=model_font)
            labels = [(title, 10)]
            if checkpoint:
                offset = models.bbox(title)[3] - top + 3
                detail = models.create_text(10, top + offset, anchor="nw", text=checkpoint,
                                            tags=("model_checkpoint",), width=label_width - 20,
                                            fill=model_ink, font=checkpoint_font)
                labels.append((detail, offset))
            banner_height = max(62, models.bbox(labels[-1][0])[3] - top + 8)
            models.coords(banner, 0, top, label_width, top + banner_height)
            models.coords(source, 10, top + banner_height + 2)
            self._source_side = min(self._source_side, max(1, row_height - banner_height - 12))
            model_titles.append((top, banner, banner_height, labels))
            for column, method in enumerate(methods):
                x, y = column * column_width + 8, top + 10
                result = variants.get(method)
                if result and result.get("overlay"):
                    suggested = SUGGESTED_PREPROCESSING.get((signal_type, model)) == method
                    tile = self._result_tile(results, result, side, background, line, highlight, suggested)
                    results.create_window(x, y, window=tile, anchor="nw")
                    bind_scroll(tile)
                    tile.bind("<FocusIn>", lambda event, left=x, top=y: show_focused_tile(event, left, top))
                    note = f"{result['count']} proposals"
                    if suggested:
                        note = f"Suggested · {note}"
                    results.create_text(x, y + side + 10, anchor="nw", text=note,
                                        fill=highlight if suggested else muted)
                elif result:
                    message = result["error"]
                    results.create_text(x + 8, y + 18, anchor="nw", text=message, width=side - 16, fill=muted)
                    if result.get("log"):
                        button = ttk.Button(results, text="View log",
                                            command=lambda path=result["log"]: self._show_log(path))
                        results.create_window(x + 8, y + 75, window=button, anchor="nw")
                        bind_scroll(button)
                elif method == "native":
                    results.create_text(x + 8, y + 18, anchor="nw", text="Raw input unavailable",
                                        width=side - 16, fill=muted)
        self._render_result_images()

    def _result_tile(self, parent, result, side, background, line, highlight, suggested):
        border = highlight if suggested else line
        tile = tk.Canvas(parent, width=side, height=side, bg=background,
                         highlightbackground=border, highlightcolor=highlight, highlightthickness=2,
                         takefocus=True, cursor="hand2")
        image_id = tile.create_image(side / 2 + 2, side / 2 + 2)
        self._result_tiles[tile] = (image_id, result["overlay"])
        tile.create_rectangle(4, 4, side, side, outline="#39b967", width=4,
                              tags=("selection",), state="hidden")
        tile.bind("<Enter>", lambda _event: tile.configure(highlightbackground=highlight))
        tile.bind("<Leave>", lambda _event: tile.configure(highlightbackground=border))
        for sequence in ("<ButtonRelease-1>", "<Return>", "<space>"):
            tile.bind(sequence, lambda _event: self._select_result(tile, result))
        return tile

    def _result_photo(self, path, side):
        with Image.open(path) as image:
            if self._zoomed:
                left, top = image.width // 4, image.height // 4
                image = image.crop((left, top, image.width - left, image.height - top))
            ratio = min(side / image.width, side / image.height)
            resized = image.resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
                                   Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(resized, master=self.window)

    def _render_result_images(self):
        original = self.job / "original.png"
        self.images["comparison_source"] = self._result_photo(original, self._source_side)
        self._source_canvas.itemconfigure("source_patch", image=self.images["comparison_source"])
        self.images["clean_result"] = self._result_photo(original, self._result_side)
        for tile, (_, path) in self._result_tiles.items():
            self.images[tile] = self._result_photo(path, self._result_side)
        self._update_mask_visibility()

    def _zoom_results(self, zoomed):
        if self.applying or self._zoomed == zoomed:
            return
        self._zoomed = zoomed
        self._full_patch_button.configure(state="normal" if zoomed else "disabled")
        self._zoom_button.configure(state="disabled" if zoomed else "normal")
        self._render_result_images()

    def _update_mask_visibility(self):
        clean = self.images["clean_result"]
        for tile, (item, _) in self._result_tiles.items():
            tile.itemconfigure(item, image=clean if self._mask_holds else self.images[tile])

    def _hold_masks(self, source, hidden):
        if self._result_tiles and (source in self._mask_holds) != hidden:
            previously_hidden = bool(self._mask_holds)
            if hidden:
                self._mask_holds.add(source)
            else:
                self._mask_holds.discard(source)
            if previously_hidden != bool(self._mask_holds):
                self._update_mask_visibility()
                self._hide_roi_button.state(["pressed" if self._mask_holds else "!pressed"])
        return "break"

    def _cancel_mask_release(self):
        if self._mask_release_job is not None:
            self.window.after_cancel(self._mask_release_job)
            self._mask_release_job = None

    def _cancel_mask_timers(self):
        self._cancel_mask_release()
        if self._mask_focus_job is not None:
            self.window.after_cancel(self._mask_focus_job)
            self._mask_focus_job = None

    def _hold_masks_with_key(self, _event):
        if not self._result_tiles:
            return
        self._cancel_mask_release()
        return self._hold_masks("keyboard", True)

    def _release_masks_with_key(self, _event):
        if not self._result_tiles:
            return
        self._cancel_mask_release()

        def release():
            self._mask_release_job = None
            self._hold_masks("keyboard", False)

        # Some window systems emit a release followed by a press during key repeat.
        self._mask_release_job = self.window.after(25, release)
        return "break"

    def _check_mask_focus(self, _event):
        if not self._mask_holds or self._mask_focus_job is not None:
            return

        def restore_if_unfocused():
            self._mask_focus_job = None
            focused = self.window.focus_displayof()
            if self._mask_holds and (focused is None or focused.winfo_toplevel() is not self.window):
                self._cancel_mask_release()
                self._hold_masks("mouse", False)
                self._hold_masks("keyboard", False)

        self._mask_focus_job = self.window.after_idle(restore_if_unfocused)

    def _select_result(self, tile, result):
        if self.applying:
            return
        if self._selected_tile is not None:
            self._selected_tile.itemconfigure("selection", state="hidden")
        self._selected_result, self._selected_tile = result, tile
        tile.itemconfigure("selection", state="normal")
        self.primary.configure(state="normal")
        self.status.configure(text=f"Selected {result['name']}. Confirm to apply.")

    def _apply_selection(self):
        result = self._selected_result
        if self.applying or result is None:
            return
        name = result["name"]
        comparison = {
            "original": str(self.job / "original.png"),
            "results": self.comparison_results, "models": self.result_models,
            "box": list(self.box), "channel": int(self.channel.get()),
            "preview": self.preview,
        }
        self.applying = True
        self.primary.configure(state="disabled")
        self.close_button.configure(state="disabled")
        self.change_button.configure(state="disabled")
        self.status.configure(text=f"Applying {name} and saving its preview…")

        def finished(error=None):
            self.applying = False
            if error is None:
                self.close()
                return
            self.primary.configure(state="normal")
            self.close_button.configure(state="normal")
            self.change_button.configure(state="normal")
            self.status.configure(text=f"Could not use the selected model. {error}")

        try:
            self.apply_model(self.result_models[name], result, comparison, finished)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            finished(error)

    def close(self):
        if self.applying:
            return
        if self.process is not None:
            if self.job != self.scratch:
                (self.job / "stop").touch()
                self.stop_requested = True
                self.close_button.configure(state="disabled")
                self.status.configure(text="Stopping after the current preview…")
                return
            self.closing = True
            if self.process.poll() is None:
                self.process.terminate()
            self.close_button.configure(state="disabled")
            return
        self._cancel_patch_redraw()
        self._cancel_mask_timers()
        self.window.destroy()
        self.images.clear()
        self._overview_preview = (None, None)
        self._patch_preview = (None, None)
        self.temp.cleanup()
