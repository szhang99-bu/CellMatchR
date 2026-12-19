"""Review label choices for Step 5, including labels saved under earlier profiles."""

import threading
import tkinter as tk
from tkinter import simpledialog, ttk

from .analysis_inputs import saved_label_names
from .analysis_measurements import label_groups, label_order, label_title
from .decision_profiles import MAX_DECISIONS, active_decisions


class _ChooseLabels(simpledialog.Dialog):
    """Avoid an exponential menu for projects with several different profiles."""

    def __init__(self, parent, names):
        self.names = names
        super().__init__(parent, "Choose cell labels")

    def body(self, parent):
        ttk.Label(parent, text="Select the labels to include in one output.").pack(anchor="w", pady=6)
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        self.choices = tk.Listbox(frame, selectmode="multiple", exportselection=False,
                                  height=min(len(self.names), 14), width=42)
        scrollbar = ttk.Scrollbar(frame, command=self.choices.yview)
        scrollbar.pack(side="right", fill="y")
        self.choices.configure(yscrollcommand=scrollbar.set)
        self.choices.insert("end", *self.names.values())
        self.choices.pack(fill="both", expand=True)
        return self.choices

    def validate(self):
        return bool(self.choices.curselection())

    def apply(self):
        selected = self.choices.curselection()
        self.result = () if len(selected) == len(self.names) else tuple(list(self.names)[i] for i in selected)


class LabelPicker(ttk.Combobox):
    def __init__(self, parent):
        super().__init__(parent, name="cell_labels", state="readonly", width=25, height=10)
        self.names = {}
        self.groups = []
        self.worker = None
        self.bind("<<ComboboxSelected>>", self._choose)
        self.bind("<Destroy>", lambda _: setattr(self, "worker", None))

    def reset(self, samples, plan):
        self.names = {row["word"].upper(): row["word"] for row in active_decisions()}
        for spec in plan:
            for word in spec.labels:
                self.names.setdefault(word, word)
        self.worker = None
        self.select(())
        if not samples:
            return

        # Read the saved decisions away from Tk, without loading or hashing prediction masks.
        discovered = {}

        def scan():
            discovered.update(saved_label_names(samples, lambda: self.worker is not worker))

        def collect():
            if self.worker is not worker:
                return
            if worker.is_alive():
                self.after(100, collect)
                return
            self.worker = None
            if discovered.keys() - self.names.keys():
                self.names = {**discovered, **self.names}
                self.select(self.selected)
            self.event_generate("<<LabelsReady>>")

        worker = self.worker = threading.Thread(target=scan, daemon=True)
        worker.start()
        self.after(100, collect)

    def title(self, group):
        return label_title([self.names.get(word, word) for word in group])

    def select(self, selected):
        self.selected = selected
        words = sorted(self.names, key=label_order)
        if len(words) <= MAX_DECISIONS:
            self.groups = label_groups(words)
        else:
            self.groups = [()] + [(word,) for word in words]
        # Preserve a previously saved explicit subset even if available labels have changed.
        if selected not in self.groups:
            self.groups.append(selected)
        titles = [self.title(group) for group in self.groups]
        if len(words) > MAX_DECISIONS:
            titles.append("Choose a combination…")
        self.configure(values=titles)
        self.current(self.groups.index(selected))

    def _choose(self, _event):
        index = self.current()
        if 0 <= index < len(self.groups):
            self.selected = self.groups[index]
        else:
            names = {word: self.names[word] for word in sorted(self.names, key=label_order)}
            choice = _ChooseLabels(self, names)
            self.select(self.selected if choice.result is None else choice.result)
