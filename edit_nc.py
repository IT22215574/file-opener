#!/usr/bin/env python3
"""Simple NetCDF (.nc) opener + editor.

Uses xarray so you can inspect variables quickly and apply small edits
without writing a lot of boilerplate.

Examples:
  # Inspect variables and dimensions
  python edit_nc.py files/sst.day.mean.2026.nc --info

  # Multiply a variable by 1.1 and add 0.5, then save to a new file
  python edit_nc.py files/sst.day.mean.2026.nc --var sst --mul 1.1 --add 0.5 --out files/sst.edited.nc

  # Clip variable values to a range
  python edit_nc.py files/sst.day.mean.2026.nc --var sst --clip -2 35 --out files/sst.clipped.nc

  # Set missing values (NaN) to 0
  python edit_nc.py files/sst.day.mean.2026.nc --var sst --fillna 0 --out files/sst.fill0.nc
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import xarray as xr


def print_info(ds: xr.Dataset) -> None:
    print(ds)
    print("\nVariables:")
    for name, da in ds.data_vars.items():
        dims = ",".join(da.dims)
        print(f"- {name}: dims=({dims}) dtype={da.dtype} shape={da.shape}")


def apply_edits(da: xr.DataArray, *, mul: float | None, add: float | None, clip: tuple[float, float] | None, fillna: float | None) -> xr.DataArray:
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Open and edit a NetCDF (.nc) file.")
    parser.add_argument("path", type=Path, help="Path to .nc file")

    parser.add_argument("--info", action="store_true", help="Print dataset summary and exit")

    parser.add_argument("--var", dest="var_name", help="Variable name to edit (e.g., sst)")
    parser.add_argument("--mul", type=float, help="Multiply variable by this")
    parser.add_argument("--add", type=float, help="Add this to variable")
    parser.add_argument("--clip", nargs=2, type=float, metavar=("MIN", "MAX"), help="Clip variable to [MIN, MAX]")
    parser.add_argument("--fillna", type=float, help="Replace NaNs with this value")

    parser.add_argument("--out", type=Path, help="Output .nc file path (required for edits)")
    parser.add_argument("--engine", choices=["netcdf4", "h5netcdf", "scipy"], default="netcdf4", help="xarray backend engine")

    args = parser.parse_args()

    if not args.path.exists():
        raise SystemExit(f"File not found: {args.path}")

    ds = xr.open_dataset(args.path, engine=args.engine)

    if args.info:
        print_info(ds)
        return 0

    if not args.var_name:
        raise SystemExit("Missing --var. Use --info to discover variable names.")

    if args.out is None:
        raise SystemExit("Missing --out. For safety, edits write to a new file.")

    if args.var_name not in ds.data_vars:
        available = ", ".join(ds.data_vars.keys())
        raise SystemExit(f"Unknown variable '{args.var_name}'. Available: {available}")

    edited = apply_edits(
        ds[args.var_name],
        mul=args.mul,
        add=args.add,
        clip=tuple(args.clip) if args.clip is not None else None,
        fillna=args.fillna,
    )

    # Preserve variable attributes where possible
    edited.attrs = dict(ds[args.var_name].attrs)

    out_ds = ds.copy()
    out_ds[args.var_name] = edited

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_ds.to_netcdf(args.out, engine=args.engine)

    print(f"Wrote edited dataset to: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
