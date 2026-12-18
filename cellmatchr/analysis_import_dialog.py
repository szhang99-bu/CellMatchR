"""Analysis input dialog for Fiji/TIFF objects and optional tissue regions."""

from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .roi_mask_matching import roi_match_candidates


class AnalysisMaskDialog(tk.Toplevel):
    def __init__(self, parent, folder, rule, import_images, save_tissue):
        super().__init__(parent)
        self.title("Import external Fiji or TIFF masks")
        self.geometry("820x650")
        self.minsize(700, 540)
        self.transient(parent)
        self.grab_set()
        self.import_images = import_images
        self.save_tissue = save_tissue
        self.images = []
        self.masks = []
        self.pairs = {}
        self.tissue = {}
        self.mask_names = {}
        self.rule = tk.StringVar(value="Object touches the tissue region" if rule == "any_pixel"
                                   else "Object center is inside the tissue region")
        tabs = ttk.Notebook(self)
        tabs.pack(fill="both", expand=True, padx=12, pady=12)
        external = ttk.Frame(tabs, padding=12)
        existing = ttk.Frame(tabs, padding=12)
        tabs.add(external, text="Import images and object masks")
        tabs.add(existing, text="Tissue ROIs for the current run")

        ttk.Label(external, text="Choose the original TIFF images and their object masks. "
                                 "Fiji .roi files and ROI ZIPs describe objects. TIFF masks can contain "
                                 "object numbers or binary foreground.", wraplength=720).pack(anchor="w")
        buttons = ttk.Frame(external)
        buttons.pack(fill="x", pady=10)
        ttk.Button(buttons, text="Choose original TIFF images…", command=self.choose_images).pack(side="left")
        ttk.Button(buttons, text="Choose object masks…", command=self.choose_masks).pack(side="left", padx=8)
        self.table = ttk.Treeview(external, columns=("image", "mask", "tissue"), show="headings",
                                  height=7, selectmode="browse")
        for key, title in (("image", "Original TIFF"), ("mask", "Object mask"), ("tissue", "Optional tissue ROI")):
            self.table.heading(key, text=title)
            self.table.column(key, width=230)
        self.table.pack(fill="both", expand=True)
        self.table.bind("<<TreeviewSelect>>", self.select_row)
        ttk.Label(external, text="Review these filename matches. Select an image to change its mask. "
                                 "An empty object mask skips that image.", wraplength=720).pack(anchor="w", pady=6)
        matching = ttk.Frame(external)
        matching.pack(fill="x")
        self.choice = ttk.Combobox(matching, state="readonly", width=34)
        self.choice.pack(side="left")
        self.choice.bind("<<ComboboxSelected>>", self.set_mask)
        ttk.Button(matching, text="Choose tissue ROI for selected image…",
                   command=self.choose_tissue).pack(side="left", padx=8)
        ttk.Button(matching, text="Clear tissue ROI", command=self.clear_tissue).pack(side="left")

        options = ttk.Frame(external)
        options.pack(fill="x", pady=7)
        self.binary = tk.BooleanVar(value=False)
        ttk.Checkbutton(options, text="TIFF masks are binary (split connected foreground)",
                        variable=self.binary).pack(side="left")
        ttk.Label(options, text="Assign object masks to channel").pack(side="left", padx=(12, 5))
        self.channel = ttk.Entry(options, width=5)
        self.channel.insert(0, "0")
        self.channel.pack(side="left")
        self.add_rule(external)
        self.import_button = ttk.Button(external, text="Import matched images", command=self.submit)
        self.import_button.pack(anchor="e", pady=(10, 0))
        self.status = ttk.Label(external, text="", wraplength=720)
        self.status.pack(anchor="w")

        ttk.Label(existing, text="Use this tab to pair optional tissue or anatomical outlines with an "
                                 "existing CellMatchR segmentation run. Individual predicted objects "
                                 "remain the measurement regions. In Auto, the tissue ROI determines "
                                 "which objects also contribute to within-tissue statistics.",
                  wraplength=720).pack(anchor="w")
        row = ttk.Frame(existing)
        row.pack(fill="x", pady=12)
        self.folder = tk.StringVar(value=folder)
        ttk.Entry(row, textvariable=self.folder).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Choose tissue mask folder…", command=self.choose_folder).pack(side="left", padx=6)
        self.add_rule(existing)
        buttons = ttk.Frame(existing)
        buttons.pack(fill="x", pady=12)
        ttk.Button(buttons, text="Review filename matches",
                   command=lambda: self.save_tissue(self.folder.get().strip(), self.rule_value(), True)).pack(side="left")
        ttk.Button(buttons, text="Save tissue ROI settings",
                   command=self.commit_tissue).pack(side="right")
        ttk.Button(self, text="Close", command=self.destroy).pack(anchor="e", padx=12, pady=(0, 12))

    def add_rule(self, parent):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(8, 3))
        ttk.Label(row, text="Tissue ROI inclusion rule (Auto)").pack(side="left", padx=(0, 8))
        ttk.Combobox(row, state="readonly", width=39, textvariable=self.rule,
                     values=("Object center is inside the tissue region",
                             "Object touches the tissue region")).pack(side="left")
        ttk.Label(parent, text="Center (centroid) uses the geometric center. Touching counts an object "
                              "if any of its pixels fall inside the tissue outline. Use ROI in Step 5 "
                              "clips measurements to the outline regardless of this rule.", wraplength=720).pack(anchor="w")

    def rule_value(self):
        return "any_pixel" if "touches" in self.rule.get() else "centroid"

    def choose_images(self):
        paths = filedialog.askopenfilenames(parent=self, title="Choose original TIFF images",
                                           filetypes=[("TIFF images", "*.tif *.tiff")])
        if paths:
            self.images = list(paths)
            self.match_names()

    def choose_masks(self):
        paths = filedialog.askopenfilenames(parent=self, title="Choose object masks",
                                           filetypes=[("Fiji and TIFF masks", "*.roi *.zip *.tif *.tiff")])
        if paths:
            self.masks = list(paths)
            self.mask_names = {f"{Path(path).name}  [{index + 1}]": path
                               for index, path in enumerate(self.masks)}
            self.choice.config(values=("", *self.mask_names))
            self.match_names()

    def match_names(self):
        self.pairs = {image: roi_match_candidates(image, self.masks)[0] for image in self.images}
        self.refresh()

    def refresh(self, selected=None):
        self.table.delete(*self.table.get_children())
        for index, image in enumerate(self.images):
            mask = self.pairs.get(image)
            self.table.insert("", "end", iid=str(index),
                              values=(Path(image).name, Path(mask).name if mask else "Choose mask",
                                      Path(self.tissue[image]).name if image in self.tissue else "—"))
        if selected is not None:
            self.table.selection_set(str(selected))
        self.select_row()

    def selected_index(self):
        selected = self.table.selection()
        return int(selected[0]) if selected else None

    def select_row(self, _event=None):
        index = self.selected_index()
        mask = self.pairs.get(self.images[index]) if index is not None else None
        self.choice.set(next((label for label, path in self.mask_names.items() if path == mask), ""))

    def set_mask(self, _event=None):
        index = self.selected_index()
        if index is not None:
            self.pairs[self.images[index]] = self.mask_names.get(self.choice.get())
            self.refresh(index)

    def choose_tissue(self):
        index = self.selected_index()
        if index is None:
            return
        path = filedialog.askopenfilename(parent=self, title="Choose optional tissue ROI",
                                          filetypes=[("Tissue mask", "*.roi *.tif *.tiff")])
        if path:
            self.tissue[self.images[index]] = path
            self.refresh(index)

    def clear_tissue(self):
        index = self.selected_index()
        if index is not None:
            self.tissue.pop(self.images[index], None)
            self.refresh(index)

    def choose_folder(self):
        value = filedialog.askdirectory(parent=self, title="Choose a tissue ROI mask folder")
        if value:
            self.folder.set(value)

    def commit_tissue(self):
        if self.save_tissue(self.folder.get().strip(), self.rule_value(), False):
            self.destroy()

    def submit(self):
        pairs = [(image, self.pairs[image], self.tissue.get(image))
                 for image in self.images if self.pairs.get(image)]
        if not pairs:
            messagebox.showinfo("External masks", "Match at least one original image to an object mask.", parent=self)
            return
        try:
            channel = int(self.channel.get())
            if channel < 0:
                raise ValueError
        except ValueError:
            self.status.config(text="Enter a non-negative channel number.")
            return
        if len(pairs) < len(self.images) and not messagebox.askyesno(
                "Import matched images?", f"{len(self.images) - len(pairs)} images have no mask and will be skipped.",
                parent=self):
            return
        self.import_button.config(state="disabled")
        self.status.config(text="Copying masks and split images into this project…")
        self.import_images(pairs, self.binary.get(), channel, self.rule_value(), self.finished)

    def finished(self, error):
        if self.winfo_exists():
            if error:
                self.status.config(text=str(error))
                self.import_button.config(state="normal")
            else:
                self.destroy()
