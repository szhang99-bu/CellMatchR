"""Build a queue of standard retraining runs without loading any model weights."""

from __future__ import annotations

from itertools import product
from pathlib import Path
import tkinter as tk
from tkinter import ttk

from .config import PREPROCESS_LABELS
from .launcher import (ACCENT, ACTIVE, BG, CARD, FG, FONT, FONT_BOLD, FONT_CARD_TITLE,
                       FONT_TITLE, GREEN, SECONDARY_FG, YELLOW, _validate_microsam_checkpoint,
                       _validate_microsam2_checkpoint)
from .retraining import TRAINING_PRESETS, list_trained_models, training_recipe
from .training_comparison import make_trial
from .training_models import (TRAINING_FAMILIES as _FAMILIES, brightfield_input_note, model_status,
                              saved_input_note, schedule_note, training_input_choices, training_models)


_VALIDATION = {"whole_image": "the same reserved image", "patch": "the same reserved patch",
               "automatic": "the same reserved images"}


def _suggestion(backend, brightfield, choices):
    if backend == "microsam2":
        preferred = next(iter(choices))
        alternative = "native" if preferred != "native" else "tile_clahe_mild"
        return (f"Compare “{choices[preferred]}” with “{choices[alternative]}” using Short trial. "
                "Repeat the better input with Default training and check held-out F1. "
                "Micro-SAM2 scales each channel internally.")
    if brightfield:
        preferred = next(iter(choices))
        comparison = (("native", "raw_percentile") if backend == "cellpose"
                      else ("raw_percentile", "tile_clahe_mild"))
        alternative = next(mode for mode in comparison if mode != preferred)
        first = f"“{choices[preferred]}”" if preferred == "brightfield_invert" else "the project setting"
        inputs = f"{first} with “{choices[alternative]}”"
    else:
        inputs = {
            "microsam": "mild background subtraction with percentile scaling",
            "cellpose": "original values with mild background subtraction",
            "stardist": "percentile scaling with mild background subtraction",
        }[backend]
    if backend == "microsam":
        return (f"Compare {inputs} at 5 epochs. Then try limits of 5, 20, 100 with the better input. "
                "Compare selected checkpoints against the starting model.")
    if backend == "cellpose":
        return (f"Compare {inputs} in separate 40-epoch runs. "
                "With the better input, try 30, 40, 100 and compare validation F1.")
    return f"Compare {inputs} at 1 epoch. Check outlines and recall before trying 2 and 5 epochs."


def _epoch_choices(raw, backend):
    """A blank entry keeps the preset. Every distinct limit starts a separate run."""
    if not raw.strip():
        return [None]
    minimum = 2 if backend == "cellpose" else 1
    choices = []
    for part in raw.split(","):
        value = part.strip()
        if not value.isdecimal() or len(value) > 3 or not minimum <= int(value) <= 500:
            raise ValueError(f"Enter whole numbers from {minimum} to 500 separated by commas, or leave blank.")
        choices.append(int(value))
    return list(dict.fromkeys(choices))


def _run_key(trial):
    """Preset names can differ even when the effective training settings coincide."""
    return (trial["backend"], trial["base_model"], trial["epochs"], trial["preprocess"],
            frozenset(trial["advanced"].items()))


def _label(parent, text, *, font=FONT, color=FG, **kw):
    return tk.Label(parent, text=text, font=font, fg=color, bg=parent["bg"],
                    anchor="w", justify="left", **kw)


def _check(parent, text, variable, command=None):
    return tk.Checkbutton(parent, text=text, variable=variable, command=command, font=FONT,
                          bg=parent["bg"], activebackground=parent["bg"], fg=FG,
                          activeforeground=FG, selectcolor=BG, anchor="w", highlightthickness=0)


class _TrialDialog(tk.Toplevel):
    def __init__(self, parent, *, project, backend, base_model, preset, preprocess, validation, brightfield):
        super().__init__(parent)
        self.withdraw()
        self.title("CellMatchR · Compare training runs")
        self.configure(bg=BG)
        self.transient(parent.winfo_toplevel())
        self.bind("<Escape>", lambda _: self.destroy())
        self.project = project
        self.brightfield = brightfield
        self.project_mode = preprocess
        self.family_inputs = {}
        self.selected = {backend: base_model}
        self.can_validate = validation in _VALIDATION
        self.queue = []
        self.result = None
        self.keep_best = tk.BooleanVar(self, True)

        # Keep the action buttons reachable even on a small laptop screen.
        footer = tk.Frame(self, bg=BG)
        footer.pack(side="bottom", fill="x", padx=18, pady=(8, 14))
        _check(footer, "Save only the best model and keep every report", self.keep_best).pack(side="left")
        self.run = ttk.Button(footer, text="Run comparison", command=self._run, state="disabled")
        self.run.pack(side="right")
        ttk.Button(footer, text="Cancel", command=self.destroy).pack(side="right", padx=8)
        canvas = tk.Canvas(self, bg=BG, highlightthickness=0)
        scroll = ttk.Scrollbar(self, command=canvas.yview)
        canvas.configure(yscrollcommand=scroll.set)
        body = tk.Frame(canvas, bg=BG, padx=18, pady=12)
        inner = canvas.create_window(0, 0, window=body, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfigure(
            inner, width=e.width, height=max(e.height, body.winfo_reqheight())))
        body.bind("<Configure>", lambda _: canvas.configure(scrollregion=canvas.bbox("all")))
        _label(body, "Compare training runs", font=FONT_TITLE).pack(anchor="w")
        scope = (f"Rank by F1 on {_VALIDATION[validation]}. Scoring uses drawn ROIs when every field has one. "
                 "Step 3 size, shape and intensity filters are off."
                 if self.can_validate else
                 "Choose a reserved image or patch on the retraining page before running a comparison.")
        _label(body, scope + " Step 3 settings stay unchanged.",
               color=SECONDARY_FG if self.can_validate else YELLOW, wraplength=820).pack(anchor="w", pady=(3, 10))

        card = tk.Frame(body, bg=CARD, padx=14, pady=10)
        card.pack(fill="x")
        inputs = tk.Frame(card, bg=CARD)
        inputs.pack(fill="x")
        inputs.columnconfigure(1, weight=1)
        for i, title in enumerate(("Model family", "Starting weights", "Epochs (optional)")):
            _label(inputs, title, font=FONT_BOLD).grid(row=0, column=i, sticky="w")
        self.family = ttk.Combobox(inputs, values=list(_FAMILIES.values()), state="readonly", width=15)
        self.family.set(_FAMILIES.get(backend, "Micro-SAM"))
        self.family.grid(row=1, column=0, sticky="ew", padx=(0, 12), pady=3)
        self.family.bind("<<ComboboxSelected>>", self._load_family)
        self.weights = ttk.Combobox(inputs, state="readonly", width=28)
        self.weights.grid(row=1, column=1, sticky="ew", padx=(0, 12))
        self.weights.bind("<<ComboboxSelected>>", self._choose_weight)
        self.epoch_value = tk.StringVar(self)
        self.epochs = ttk.Entry(inputs, width=14, textvariable=self.epoch_value)
        self.epochs.grid(row=1, column=2, sticky="ew")
        self.note = _label(card, "", color=SECONDARY_FG, wraplength=814)
        self.note.pack(anchor="w", pady=(2, 8))

        options = tk.Frame(card, bg=CARD)
        options.pack(fill="x")
        self.presets = {p: tk.BooleanVar(self, p == preset) for p in TRAINING_PRESETS}
        self.preset_checks = {}
        for col, title in enumerate(("Training presets", "Preprocessing")):
            options.columnconfigure(col, weight=1, uniform="options")
            _label(options, title, font=FONT_CARD_TITLE, color=ACCENT).grid(row=0, column=col, sticky="w")
        for index, (key, var) in enumerate(self.presets.items(), 1):
            check = _check(options, key, var, self._count)
            check.grid(row=index, column=0, sticky="w")
            self.preset_checks[key] = check
        self.input_frame = tk.Frame(options, bg=CARD)
        self.input_frame.grid(row=1, column=1, rowspan=len(self.presets), sticky="nw")
        if brightfield:
            self.input_note = _label(card, "", color=SECONDARY_FG, wraplength=800)
            self.input_note.pack(anchor="w", pady=(5, 0))
        self.tip = _label(card, "", color=ACCENT, wraplength=800)
        self.tip.pack(anchor="w", pady=(8, 0))
        actions = tk.Frame(card, bg=CARD)
        actions.pack(fill="x", pady=(8, 0))
        self.add = ttk.Button(actions, text="Add to queue", command=self._add)
        self.add.pack(side="right")
        self.message = _label(actions, "", color=SECONDARY_FG, wraplength=610)
        self.message.pack(side="left", fill="x", expand=True)

        bar = tk.Frame(body, bg=BG)
        bar.pack(fill="x", pady=(10, 4))
        self.total = _label(bar, "Queue · Add at least two runs", font=FONT_CARD_TITLE)
        self.total.pack(side="left")
        self.remove = ttk.Button(bar, text="Remove selected", command=self._remove, state="disabled")
        self.remove.pack(side="right")
        self._build_table(body)
        self._load_family()
        self.epoch_value.trace_add("write", self._count)
        self.update_idletasks()
        width = min(max(940, body.winfo_reqwidth()), self.winfo_screenwidth() - 40)
        height = min(body.winfo_reqheight() + footer.winfo_reqheight() + 25, self.winfo_screenheight() - 100)
        if height < body.winfo_reqheight() + footer.winfo_reqheight() + 22:
            scroll.pack(side="right", fill="y")
        canvas.pack(fill="both", expand=True)
        left = (self.winfo_screenwidth() - width) // 2
        top = (self.winfo_screenheight() - height) // 2
        self.geometry(f"{width}x{height}+{left}+{top}")
        self.minsize(min(width, 880), height)
        self.deiconify()

    def _build_table(self, body):
        cols = {"Family": 104, "Weights": 168, "Preset": 162, "Preprocessing": 223, "Epochs": 72, "Rate": 88}
        style = ttk.Style(self)
        style.configure("Trials.Treeview", background=CARD, fieldbackground=CARD, foreground=FG,
                        rowheight=25, font=FONT)
        style.map("Trials.Treeview", background=[("selected", ACTIVE)], foreground=[("selected", FG)])
        style.configure("Trials.Treeview.Heading", font=FONT_BOLD)
        frame = tk.Frame(body, bg=BG)
        frame.pack(fill="both", expand=True)
        table = self.table = ttk.Treeview(frame, style="Trials.Treeview", show="headings",
                                         columns=list(cols), height=4)
        for key, width in cols.items():
            table.heading(key, text=key, anchor="w")
            table.column(key, width=width, stretch=key in ("Weights", "Preprocessing"))
        vertical = ttk.Scrollbar(frame, command=table.yview)
        vertical.pack(side="right", fill="y")
        table.configure(yscrollcommand=vertical.set)
        table.pack(fill="both", expand=True)
        table.bind("<<TreeviewSelect>>", lambda _: self.remove.configure(
            state="normal" if table.selection() else "disabled"))

    def _load_family(self, _event=None):
        if hasattr(self, "backend"):
            self.family_inputs[self.backend] = (
                {key for key, value in self.modes.items() if value.get()}, self.epochs.get())
        backend = self.backend = tuple(_FAMILIES)[self.family.current()]
        self.modes = {}
        self.saved_inputs = {}
        self.epochs.delete(0, "end")
        self.epochs.insert(0, self.family_inputs.get(backend, (None, ""))[1])
        options = {name: (name, model_status(backend, name)) for name in training_models(backend)}
        labels = set(options)
        for model in list_trained_models(self.project, backend):
            path = str(Path(model["model_path"]).resolve())
            self.saved_inputs[path] = model.get("preprocess", "")
            label = model["name"]
            if label in labels:
                label += f' ({model["record_folder"][-15:]})'
            labels.add(label)
            options[path] = (label, f'Saved · {model["location"]}')
        selected = self.selected.get(backend, "")
        if selected and selected not in options:
            path = Path(selected).expanduser()
            selected = str(path.resolve())
            status = model_status(backend, selected)
            if status in ("Local file", "Local folder"):
                options.setdefault(selected, (path.name, status))
        self.options = list(options.items())
        self.weights.configure(values=[f"{name}  ·  {status}" for name, status in options.values()])
        self.weights.set("")
        if options and (not selected or selected in options):
            self.weights.current(list(options).index(selected) if selected else 0)
        self._choose_weight()

    def _choose_weight(self, _event=None):
        index = self.weights.current()
        if index >= 0:
            self.selected[self.backend] = self.options[index][0]
        saved_mode = self.saved_inputs.get(self.selected.get(self.backend), "")
        choices = training_input_choices(self.project_mode, self.backend, self.brightfield, saved_mode)
        preferred = next(iter(choices))
        if self.modes:
            selected = {mode for mode, var in self.modes.items() if var.get()}
        else:
            selected = self.family_inputs.get(self.backend, ({preferred}, ""))[0]
        for child in self.input_frame.winfo_children():
            child.destroy()
        self.modes = {}
        self.input_labels = {}
        for mode, label in choices.items():
            self.input_labels[mode] = label if mode == "brightfield_invert" else PREPROCESS_LABELS[mode]
            var = self.modes[mode] = tk.BooleanVar(self, mode in selected)
            _check(self.input_frame, label, var, self._update_inputs).pack(anchor="w")
        fallback = "This family cannot use the project input. " if preferred != self.project_mode else ""
        tip = _suggestion(self.backend, self.brightfield, choices)
        self.tip.configure(text=f"Suggested comparison   ·   {fallback}{tip}")
        self._update_inputs()

    def _update_inputs(self):
        selected = [mode for mode, var in self.modes.items() if var.get()]
        if self.brightfield:
            mode = "brightfield_invert" if "brightfield_invert" in selected else next(iter(selected), "")
            self.input_note.configure(text=brightfield_input_note(self.input_labels, mode) if mode else "")
        if self.weights.current() < 0:
            self.note.configure(text="The current weights are unavailable. Choose another starting model.", fg=YELLOW)
        else:
            saved_mode = self.saved_inputs.get(self.selected.get(self.backend), "")
            warning = saved_input_note(saved_mode, self.modes, selected)
            note = schedule_note(self.backend, self.brightfield)
            self.note.configure(text=note + " " + (warning or "Missing weights download only when you run."),
                                fg=YELLOW if warning else SECONDARY_FG)
        self._count()

    def _count(self, *_):
        try:
            limits = _epoch_choices(self.epoch_value.get(), self.backend)
        except ValueError as error:
            for name, check in self.preset_checks.items():
                check.configure(text=name)
            self.add.configure(state="disabled")
            self.message.configure(text=str(error), fg=YELLOW)
            return
        for name, check in self.preset_checks.items():
            limit = limits[0] or training_recipe(self.backend, name)["epochs"]
            detail = (f"{len(limits)} limits" if len(limits) > 1 else
                      f"{limit} {'epoch' if limit == 1 else 'epochs'}")
            if name == "Default training" and limits[0] is None:
                detail += "   ★ Recommended"
            check.configure(text=f"{name}   ·   {detail}")
        count = len(limits) * sum(v.get() for v in self.presets.values()) * sum(v.get() for v in self.modes.values())
        self.add.configure(state="normal" if self.weights.current() >= 0 and count else "disabled")
        selected = "1 combination" if count == 1 else f"{count} combinations"
        self.message.configure(text=f"{selected} selected. Leave epochs blank for presets or separate limits with commas.",
                               fg=SECONDARY_FG)

    def _add(self):
        if self.weights.current() < 0:
            return
        base, (label, _) = self.options[self.weights.current()]
        try:
            limits = _epoch_choices(self.epoch_value.get(), self.backend)
            if Path(base).is_absolute():
                if model_status(self.backend, base) not in ("Local file", "Local folder"):
                    raise ValueError("The selected weights are missing or incompatible. Choose another model.")
                if self.backend == "microsam":
                    _validate_microsam_checkpoint(base)
                elif self.backend == "microsam2":
                    _validate_microsam2_checkpoint(base)
            trials = [make_trial(self.backend, base, p, m, epochs=limit, base_label=label)
                      for p, m, limit in product(self.presets, self.modes, limits)
                      if self.presets[p].get() and self.modes[m].get()]
        except ValueError as error:
            self.message.configure(text=str(error), fg=YELLOW)
            return
        old = len(self.queue)
        seen = {_run_key(existing) for existing in self.queue}
        for trial in trials:
            key = _run_key(trial)
            if key in seen:
                continue
            seen.add(key)
            self.queue.append(trial)
            rate = trial["advanced"].get("learning_rate")
            item = self.table.insert("", "end", values=(
                _FAMILIES[trial["backend"]], trial["base"], trial["preset"],
                self.input_labels[trial["preprocess"]],
                trial["epochs"], "Default" if rate is None else f"{rate:g}"))
            self.table.see(item)
        added = len(self.queue) - old
        duplicates = len(trials) - added
        message = f"Added {added}." + (f" Skipped {duplicates} with identical settings." if duplicates else "")
        self.message.configure(text=message + " Change the family or weights to add more.", fg=GREEN if added else YELLOW)
        self._refresh()

    def _remove(self):
        items = self.table.selection()
        for index in sorted((self.table.index(item) for item in items), reverse=True):
            self.queue.pop(index)
        self.table.delete(*items)
        self._refresh()

    def _refresh(self):
        size = len(self.queue)
        self.total.configure(text=f"Queue · {size} runs" if size >= 2 else "Queue · Add at least two runs")
        self.run.configure(state="normal" if self.can_validate and size >= 2 else "disabled")

    def _run(self):
        if self.can_validate and len(self.queue) >= 2:
            self.result = (self.queue, not self.keep_best.get())
            self.destroy()


def choose_trials(parent, *, project: str, backend: str, base_model: str, preset: str, preprocess: str,
                  validation: str, brightfield: bool) -> tuple[list[dict], bool] | None:
    """Return queued trial definitions and whether to retain all weights, or None on cancel."""
    dialog = _TrialDialog(parent, project=project, backend=backend, base_model=base_model,
                          preset=preset, preprocess=preprocess, validation=validation, brightfield=brightfield)
    dialog.wait_visibility()
    dialog.grab_set()
    dialog.wait_window()
    return dialog.result
