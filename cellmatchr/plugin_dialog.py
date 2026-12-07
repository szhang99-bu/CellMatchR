"""Manage reviewed local plugin releases from the CellMatchR launcher."""

from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .plugin_manager import PluginStore


def open_plugin_manager(parent):
    window = tk.Toplevel(parent)
    window.title("CellMatchR Plugin Manager")
    x, y = parent.winfo_rootx() + 240, parent.winfo_rooty() + 72
    position = f"+{x}+{y}" if (0 <= x <= parent.winfo_screenwidth() - 690
                              and 0 <= y <= parent.winfo_screenheight() - 410) else ""
    window.geometry(f"690x410{position}")
    window.minsize(610, 340)
    body = ttk.Frame(window, padding=16)
    body.pack(fill="both", expand=True)
    ttk.Label(body, text="Plugins", font=("TkDefaultFont", 15, "bold")).pack(anchor="w")
    ttk.Label(body, text="You can change plugin settings during a run. Open a new Slide Scanner window "
               "to apply changes.", wraplength=600).pack(anchor="w", pady=(4, 12))

    listing = ttk.Frame(body)
    listing.pack(fill="both", expand=True)
    table = ttk.Treeview(listing, columns=("version", "status"), selectmode="browse", height=8)
    table.heading("#0", text="Plugin")
    table.heading("version", text="Version")
    table.heading("status", text="Status")
    table.column("#0", width=300)
    table.column("version", width=90, stretch=False)
    table.column("status", width=95, stretch=False)
    scrollbar = ttk.Scrollbar(listing, command=table.yview)
    table.configure(yscrollcommand=scrollbar.set)
    table.pack(side="left", fill="both", expand=True)
    scrollbar.pack(side="right", fill="y")
    actions = ttk.Frame(body)
    actions.pack(fill="x", pady=(12, 4))
    status = tk.StringVar(value="")
    ttk.Label(body, textvariable=status, wraplength=600).pack(anchor="w", pady=(4, 0))
    store = PluginStore()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cellmatchr-plugin")
    records = {}
    future = None

    def selected():
        rows = table.selection()
        return records.get(rows[0]) if rows else None

    def refresh():
        current = selected()
        try:
            entries = store.installed()
        except (OSError, ValueError) as error:
            status.set(str(error))
            entries = []
        records.clear()
        table.delete(*table.get_children())
        for record in entries:
            name = record["id"]
            records[name] = record
            table.insert("", "end", iid=name, text=record["name"],
                         values=(record["version"], "Enabled" if record["enabled"] else "Disabled"))
        if current and current["id"] in records:
            table.selection_set(current["id"])
        buttons()

    def buttons(_event=None):
        record = selected()
        available = "normal" if future is None and record else "disabled"
        install.config(state="normal" if future is None else "disabled")
        for button in (update, toggle, remove):
            button.config(state=available)
        restore.config(state=available if record and record.get("previous") else "disabled")
        toggle.config(text="Disable" if record and record["enabled"] else "Enable")

    def poll(success):
        nonlocal future
        if not future.done():
            window.after(80, poll, success)
            return
        try:
            future.result()
        except Exception as error:
            status.set(str(error))
        else:
            status.set(success)
        future = None
        refresh()

    def start(operation, success):
        nonlocal future
        if future is not None:
            return
        status.set("Working…")
        future = executor.submit(operation)
        buttons()
        window.after(80, poll, success)

    def choose(updating=False):
        record = selected() if updating else None
        path = filedialog.askopenfilename(parent=window, title="Select a plugin wheel",
                                          filetypes=[("Python wheel", "*.whl")])
        if not path:
            return
        if not messagebox.askokcancel("Trust this plugin?",
                "A plugin runs Python code when opened. Continue only if you trust the author and the wheel.",
                parent=window, default=messagebox.CANCEL):
            return
        start(lambda: store.install(path, update_id=record["id"] if record else None),
              "Plugin updated." if updating else "Plugin installed. Select it and choose Enable to use it.")

    def change():
        record = selected()
        enabled = not record["enabled"]
        start(lambda: store.set_enabled(record["id"], enabled),
              "Plugin enabled." if enabled else "Plugin disabled.")

    def rollback():
        name = selected()["id"]
        start(lambda: store.restore_previous(name), "Previous version restored.")

    def uninstall():
        name = selected()["id"]
        if messagebox.askokcancel("Uninstall plugin?", f"Remove {name} from CellMatchR?", parent=window,
                                  default=messagebox.CANCEL):
            start(lambda: store.uninstall(name), "Plugin uninstalled.")

    def close():
        if future is not None:
            status.set("Finishing the current operation…")
            window.lift()
            return False
        executor.shutdown(wait=False)
        window.destroy()
        return True

    install = ttk.Button(actions, text="Install…", command=choose)
    update = ttk.Button(actions, text="Update…", command=lambda: choose(True))
    toggle = ttk.Button(actions, command=change)
    remove = ttk.Button(actions, text="Uninstall…", command=uninstall)
    restore = ttk.Button(actions, text="Restore Previous", command=rollback)
    for button in (install, update, toggle, remove, restore):
        button.pack(side="left", padx=(0, 6))
    ttk.Button(actions, text="Close", command=close).pack(side="right")
    table.bind("<<TreeviewSelect>>", buttons)
    window.protocol("WM_DELETE_WINDOW", close)
    window.bind("<Escape>", lambda _: close())
    refresh()
    return window, close
