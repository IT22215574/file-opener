#!/usr/bin/env python3
"""Simple desktop UI for viewing/editing NetCDF files in ./files.

CRUD support on variables:
- Read: open a file, preview dataset + variables
- Add: add a new variable (constant/zeros/ones) based on an existing variable's shape
- Edit: apply mul/add/clip/fillna to a variable in an in-memory working copy
- Delete: delete a variable from the in-memory working copy

Writes output as a new .nc file (keeps input unchanged).

Run:
  ./.venv/bin/python nc_desktop.py
"""

from __future__ import annotations

import os
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tkinter as tk
from tkinter import ttk

import xarray as xr


APP_TITLE = "NetCDF Viewer/Editor"
FILES_DIR = Path(__file__).resolve().parent / "files"


def list_nc_files(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".nc"])


def dataset_summary(ds: xr.Dataset) -> str:
    # Keep summary compact; xarray's repr can be large.
    lines: list[str] = []
    dims = ", ".join([f"{k}: {v}" for k, v in ds.sizes.items()])
    lines.append(f"Dimensions: {dims}")

    coords = list(ds.coords.keys())
    if coords:
        lines.append(f"Coordinates: {', '.join(coords)}")

    vars_ = list(ds.data_vars.keys())
    lines.append(f"Data variables ({len(vars_)}): {', '.join(vars_)}")

    # Common attrs (optional)
    for key in ("title", "dataset_title", "institution", "source", "Conventions"):
        if key in ds.attrs:
            val = str(ds.attrs.get(key))
            if len(val) > 140:
                val = val[:140] + "…"
            lines.append(f"{key}: {val}")

    return "\n".join(lines)


def var_summary(da: xr.DataArray) -> str:
    dims = ", ".join(da.dims)
    return f"dims=({dims}) dtype={da.dtype} shape={da.shape}"


def apply_edits(
    da: xr.DataArray,
    *,
    mul: float | None,
    add: float | None,
    clip: tuple[float, float] | None,
    fillna: float | None,
) -> xr.DataArray:
    out = da

    if fillna is not None:
        out = out.where(~np.isnan(out), other=fillna)

    if mul is not None:
        out = out * mul

    if add is not None:
        out = out + add

    if clip is not None:
        lo, hi = clip
        out = out.clip(min=lo, max=hi)

    return out


@dataclass
class Loaded:
    path: Path
    original_ds: xr.Dataset
    working_ds: xr.Dataset


class App(ttk.Frame):
    def __init__(self, master: tk.Tk):
        super().__init__(master)
        self.master = master
        self.loaded: Loaded | None = None

        self._build_ui()
        self.refresh_files()

    def _build_ui(self) -> None:
        self.master.title(APP_TITLE)
        self.master.minsize(980, 620)

        self.grid(row=0, column=0, sticky="nsew")
        self.master.columnconfigure(0, weight=1)
        self.master.rowconfigure(0, weight=1)

        # Top bar
        top = ttk.Frame(self)
        top.grid(row=0, column=0, columnspan=2, sticky="ew", padx=10, pady=(10, 6))
        top.columnconfigure(1, weight=1)

        ttk.Label(top, text="Folder:").grid(row=0, column=0, sticky="w")
        self.folder_var = tk.StringVar(value=str(FILES_DIR))
        ttk.Entry(top, textvariable=self.folder_var, state="readonly").grid(row=0, column=1, sticky="ew", padx=8)
        ttk.Button(top, text="Refresh", command=self.refresh_files).grid(row=0, column=2, sticky="e")

        # Left: file list
        left = ttk.LabelFrame(self, text=".nc Files")
        left.grid(row=1, column=0, sticky="nsew", padx=(10, 6), pady=(0, 10))
        self.columnconfigure(0, weight=0)
        self.rowconfigure(1, weight=1)

        self.file_list = tk.Listbox(left, height=20)
        self.file_list.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.file_list.bind("<<ListboxSelect>>", lambda _e: self.on_file_selected())

        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        btns = ttk.Frame(left)
        btns.grid(row=1, column=0, sticky="ew", padx=8, pady=(0, 8))
        btns.columnconfigure(0, weight=1)
        ttk.Button(btns, text="Open", command=self.open_selected_file).grid(row=0, column=0, sticky="ew")

        # Right: preview + edit
        right = ttk.Frame(self)
        right.grid(row=1, column=1, sticky="nsew", padx=(6, 10), pady=(0, 10))
        self.columnconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)

        preview = ttk.LabelFrame(right, text="Preview")
        preview.grid(row=0, column=0, sticky="ew")
        preview.columnconfigure(0, weight=1)

        self.preview_text = tk.Text(preview, height=7, wrap="word")
        self.preview_text.grid(row=0, column=0, sticky="ew", padx=8, pady=8)
        self.preview_text.configure(state="disabled")

        main = ttk.Frame(right)
        main.grid(row=1, column=0, sticky="nsew", pady=(10, 0))
        main.columnconfigure(0, weight=1)
        main.columnconfigure(1, weight=0)
        main.rowconfigure(0, weight=1)

        vars_box = ttk.LabelFrame(main, text="Variables")
        vars_box.grid(row=0, column=0, sticky="nsew")
        vars_box.columnconfigure(0, weight=1)
        vars_box.rowconfigure(0, weight=1)

        self.var_list = tk.Listbox(vars_box)
        self.var_list.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.var_list.bind("<<ListboxSelect>>", lambda _e: self.on_var_selected())

        editor = ttk.LabelFrame(main, text="Edit")
        editor.grid(row=0, column=1, sticky="ns", padx=(10, 0))

        row = 0
        ttk.Label(editor, text="Variable:").grid(row=row, column=0, sticky="w", padx=8, pady=(8, 2))
        row += 1
        self.selected_var = tk.StringVar(value="")
        ttk.Entry(editor, textvariable=self.selected_var, state="readonly", width=24).grid(row=row, column=0, sticky="ew", padx=8)
        row += 1

        ttk.Label(editor, text="Multiply (optional):").grid(row=row, column=0, sticky="w", padx=8, pady=(10, 2))
        row += 1
        self.mul_var = tk.StringVar(value="")
        ttk.Entry(editor, textvariable=self.mul_var, width=24).grid(row=row, column=0, sticky="ew", padx=8)
        row += 1

        ttk.Label(editor, text="Add (optional):").grid(row=row, column=0, sticky="w", padx=8, pady=(10, 2))
        row += 1
        self.add_var = tk.StringVar(value="")
        ttk.Entry(editor, textvariable=self.add_var, width=24).grid(row=row, column=0, sticky="ew", padx=8)
        row += 1

        ttk.Label(editor, text="Clip min,max (optional):").grid(row=row, column=0, sticky="w", padx=8, pady=(10, 2))
        row += 1
        clip_frame = ttk.Frame(editor)
        clip_frame.grid(row=row, column=0, sticky="ew", padx=8)
        self.clip_min_var = tk.StringVar(value="")
        self.clip_max_var = tk.StringVar(value="")
        ttk.Entry(clip_frame, textvariable=self.clip_min_var, width=11).grid(row=0, column=0, sticky="w")
        ttk.Label(clip_frame, text=",").grid(row=0, column=1, sticky="w", padx=3)
        ttk.Entry(clip_frame, textvariable=self.clip_max_var, width=11).grid(row=0, column=2, sticky="w")
        row += 1

        ttk.Label(editor, text="Fill NaN (optional):").grid(row=row, column=0, sticky="w", padx=8, pady=(10, 2))
        row += 1
        self.fillna_var = tk.StringVar(value="")
        ttk.Entry(editor, textvariable=self.fillna_var, width=24).grid(row=row, column=0, sticky="ew", padx=8)
        row += 1

        self.apply_btn = ttk.Button(editor, text="Apply Edit (Update)", command=self.apply_edit_to_working)
        self.apply_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=(12, 0))
        row += 1

        self.delete_btn = ttk.Button(editor, text="Delete Variable", command=self.delete_selected_variable)
        self.delete_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=(8, 0))
        row += 1

        ttk.Separator(editor, orient="horizontal").grid(row=row, column=0, sticky="ew", padx=8, pady=12)
        row += 1

        ttk.Label(editor, text="Add Variable").grid(row=row, column=0, sticky="w", padx=8)
        row += 1

        ttk.Label(editor, text="New name:").grid(row=row, column=0, sticky="w", padx=8, pady=(8, 2))
        row += 1
        self.new_var_name = tk.StringVar(value="")
        ttk.Entry(editor, textvariable=self.new_var_name, width=24).grid(row=row, column=0, sticky="ew", padx=8)
        row += 1

        ttk.Label(editor, text="Base variable:").grid(row=row, column=0, sticky="w", padx=8, pady=(10, 2))
        row += 1
        self.base_var_name = tk.StringVar(value="")
        self.base_var_combo = ttk.Combobox(editor, textvariable=self.base_var_name, state="readonly", width=22)
        self.base_var_combo.grid(row=row, column=0, sticky="ew", padx=8)
        row += 1

        ttk.Label(editor, text="Mode:").grid(row=row, column=0, sticky="w", padx=8, pady=(10, 2))
        row += 1
        self.new_var_mode = tk.StringVar(value="constant")
        self.new_var_mode_combo = ttk.Combobox(
            editor,
            textvariable=self.new_var_mode,
            state="readonly",
            values=["constant", "zeros", "ones"],
            width=22,
        )
        self.new_var_mode_combo.grid(row=row, column=0, sticky="ew", padx=8)
        row += 1

        ttk.Label(editor, text="Constant value (if constant):").grid(row=row, column=0, sticky="w", padx=8, pady=(10, 2))
        row += 1
        self.new_var_value = tk.StringVar(value="")
        ttk.Entry(editor, textvariable=self.new_var_value, width=24).grid(row=row, column=0, sticky="ew", padx=8)
        row += 1

        self.add_btn = ttk.Button(editor, text="Add Variable", command=self.add_variable_to_working)
        self.add_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=(12, 0))
        row += 1

        ttk.Separator(editor, orient="horizontal").grid(row=row, column=0, sticky="ew", padx=8, pady=12)
        row += 1

        ttk.Label(editor, text="Output filename:").grid(row=row, column=0, sticky="w", padx=8, pady=(0, 2))
        row += 1
        self.out_name_var = tk.StringVar(value="")
        ttk.Entry(editor, textvariable=self.out_name_var, width=24).grid(row=row, column=0, sticky="ew", padx=8)
        row += 1

        self.save_btn = ttk.Button(editor, text="Save Working Dataset", command=self.save_working_dataset)
        self.save_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=(12, 0))
        row += 1

        self.reset_btn = ttk.Button(editor, text="Reset to Original", command=self.reset_working_dataset)
        self.reset_btn.grid(row=row, column=0, sticky="ew", padx=8, pady=(8, 8))

        # Status / log
        status = ttk.LabelFrame(right, text="Status")
        status.grid(row=2, column=0, sticky="ew", pady=(10, 0))
        status.columnconfigure(0, weight=1)

        self.status_text = tk.Text(status, height=6, wrap="word")
        self.status_text.grid(row=0, column=0, sticky="ew", padx=8, pady=8)
        self.status_text.configure(state="disabled")

        self._set_crud_controls_enabled(False)

    def log(self, msg: str) -> None:
        self.status_text.configure(state="normal")
        self.status_text.insert("end", msg.rstrip() + "\n")
        self.status_text.see("end")
        self.status_text.configure(state="disabled")

    def set_preview(self, text: str) -> None:
        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("end", text)
        self.preview_text.configure(state="disabled")

    def refresh_files(self) -> None:
        folder = FILES_DIR
        folder.mkdir(parents=True, exist_ok=True)

        files = list_nc_files(folder)
        self.file_list.delete(0, "end")
        for p in files:
            self.file_list.insert("end", p.name)

        self.loaded = None
        self.var_list.delete(0, "end")
        self.selected_var.set("")
        self._set_crud_controls_enabled(False)
        self.set_preview("Select a file and click Open.")
        self.log(f"Found {len(files)} .nc file(s) in {folder}")

    def get_selected_file_path(self) -> Path | None:
        selection = self.file_list.curselection()
        if not selection:
            return None
        name = self.file_list.get(selection[0])
        return FILES_DIR / name

    def on_file_selected(self) -> None:
        path = self.get_selected_file_path()
        if path is None:
            return
        self.set_preview(f"Selected: {path.name}\nClick Open to load.")

    def open_selected_file(self) -> None:
        path = self.get_selected_file_path()
        if path is None:
            self.log("Select a file first.")
            return

        try:
            ds = xr.open_dataset(path, engine="netcdf4")
            original = ds
            working = ds.copy()
            self.loaded = Loaded(path=path, original_ds=original, working_ds=working)

            self.set_preview(dataset_summary(working))

            self.var_list.delete(0, "end")
            for name in working.data_vars.keys():
                self.var_list.insert("end", name)

            self.base_var_combo.configure(values=list(working.data_vars.keys()))
            if working.data_vars:
                self.base_var_name.set(next(iter(working.data_vars.keys())))

            # Suggest an output filename
            suggested = path.stem + ".edited.nc"
            self.out_name_var.set(suggested)

            self._set_crud_controls_enabled(True)

            self.log(f"Opened {path.name}")
        except Exception:
            self.log("Failed to open file:\n" + traceback.format_exc())

    def on_var_selected(self) -> None:
        if self.loaded is None:
            return
        selection = self.var_list.curselection()
        if not selection:
            return
        name = self.var_list.get(selection[0])
        self.selected_var.set(name)

        try:
            da = self.loaded.working_ds[name]
            self.set_preview(dataset_summary(self.loaded.working_ds) + "\n\nSelected variable: " + name + "\n" + var_summary(da))
        except Exception:
            self.log("Failed to preview variable:\n" + traceback.format_exc())

    def _parse_float_or_none(self, s: str) -> float | None:
        s = s.strip()
        if not s:
            return None
        return float(s)

    def _set_crud_controls_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        for widget in (self.apply_btn, self.delete_btn, self.add_btn, self.save_btn, self.reset_btn):
            widget.configure(state=state)

    def _refresh_var_list(self, *, select: str | None = None) -> None:
        self.var_list.delete(0, "end")
        if self.loaded is None:
            self.base_var_combo.configure(values=[])
            self.base_var_name.set("")
            return

        names = list(self.loaded.working_ds.data_vars.keys())
        for name in names:
            self.var_list.insert("end", name)
        self.base_var_combo.configure(values=names)
        if names and not self.base_var_name.get():
            self.base_var_name.set(names[0])

        if select and select in names:
            idx = names.index(select)
            self.var_list.selection_clear(0, "end")
            self.var_list.selection_set(idx)
            self.var_list.activate(idx)
            self.selected_var.set(select)
            self.on_var_selected()

    def apply_edit_to_working(self) -> None:
        if self.loaded is None:
            self.log("Open a file first.")
            return

        var_name = self.selected_var.get().strip()
        if not var_name:
            self.log("Select a variable to edit.")
            return

        try:
            mul = self._parse_float_or_none(self.mul_var.get())
            add = self._parse_float_or_none(self.add_var.get())
            fillna = self._parse_float_or_none(self.fillna_var.get())

            clip_min = self._parse_float_or_none(self.clip_min_var.get())
            clip_max = self._parse_float_or_none(self.clip_max_var.get())
            clip = None
            if clip_min is not None or clip_max is not None:
                if clip_min is None or clip_max is None:
                    self.log("Clip needs both min and max.")
                    return
                clip = (clip_min, clip_max)

            ds = self.loaded.working_ds
            if var_name not in ds.data_vars:
                self.log(f"Variable not found: {var_name}")
                return

            edited = apply_edits(ds[var_name], mul=mul, add=add, clip=clip, fillna=fillna)
            edited.attrs = dict(ds[var_name].attrs)
            ds[var_name] = edited
            self.log(f"Edited (working): {var_name}")
            self.on_var_selected()
        except Exception:
            self.log("Failed to apply edit:\n" + traceback.format_exc())

    def delete_selected_variable(self) -> None:
        if self.loaded is None:
            self.log("Open a file first.")
            return

        var_name = self.selected_var.get().strip()
        if not var_name:
            self.log("Select a variable to delete.")
            return

        try:
            ds = self.loaded.working_ds
            if var_name not in ds.data_vars:
                self.log(f"Variable not found: {var_name}")
                return
            self.loaded.working_ds = ds.drop_vars(var_name)
            self.selected_var.set("")
            self.log(f"Deleted (working): {var_name}")
            self._refresh_var_list(select=None)
            self.set_preview(dataset_summary(self.loaded.working_ds))
        except Exception:
            self.log("Failed to delete variable:\n" + traceback.format_exc())

    def add_variable_to_working(self) -> None:
        if self.loaded is None:
            self.log("Open a file first.")
            return

        new_name = self.new_var_name.get().strip()
        if not new_name:
            self.log("New variable name is required.")
            return

        base_name = self.base_var_name.get().strip()
        if not base_name:
            self.log("Base variable is required.")
            return

        try:
            ds = self.loaded.working_ds
            if new_name in ds:
                self.log(f"Name already exists: {new_name}")
                return
            if base_name not in ds.data_vars:
                self.log(f"Base variable not found: {base_name}")
                return

            base = ds[base_name]
            mode = self.new_var_mode.get().strip() or "constant"

            if mode == "constant":
                value = self._parse_float_or_none(self.new_var_value.get())
                if value is None:
                    self.log("Constant value is required.")
                    return
                data = xr.full_like(base, fill_value=value)
            elif mode == "zeros":
                data = xr.zeros_like(base)
            elif mode == "ones":
                data = xr.ones_like(base)
            else:
                self.log(f"Unknown mode: {mode}")
                return

            data.name = new_name
            data.attrs = {"created_by": APP_TITLE, "based_on": base_name, "mode": mode}
            ds[new_name] = data

            self.log(f"Added (working): {new_name}")
            self._refresh_var_list(select=new_name)
        except Exception:
            self.log("Failed to add variable:\n" + traceback.format_exc())

    def reset_working_dataset(self) -> None:
        if self.loaded is None:
            self.log("Open a file first.")
            return

        try:
            self.loaded.working_ds = self.loaded.original_ds.copy()
            self.selected_var.set("")
            self.log("Reset working dataset to original.")
            self._refresh_var_list(select=None)
            self.set_preview(dataset_summary(self.loaded.working_ds))
        except Exception:
            self.log("Failed to reset dataset:\n" + traceback.format_exc())

    def save_working_dataset(self) -> None:
        if self.loaded is None:
            self.log("Open a file first.")
            return

        out_name = self.out_name_var.get().strip()
        if not out_name:
            self.log("Output filename is required.")
            return

        # Prevent writing outside ./files
        out_path = FILES_DIR / out_name

        try:
            self.loaded.working_ds.to_netcdf(out_path, engine="netcdf4")
            self.log(f"Saved: {out_path.name}")

            # Refresh list so new file appears
            self.refresh_files()
        except Exception:
            self.log("Failed to save edited file:\n" + traceback.format_exc())


def main() -> int:
    # Helps Tk on macOS find correct working dir
    os.chdir(Path(__file__).resolve().parent)

    print("Launching NetCDF Viewer/Editor… (a window should open)")

    root = tk.Tk()

    # Use ttk theme (simple desktop look)
    style = ttk.Style(root)
    try:
        style.theme_use("aqua")
    except Exception:
        pass

    App(root)

    # On macOS the window can open behind other apps; try to bring it forward.
    try:
        root.update_idletasks()
        root.lift()
        root.focus_force()
        root.attributes("-topmost", True)
        root.after(250, lambda: root.attributes("-topmost", False))
    except Exception:
        pass
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
