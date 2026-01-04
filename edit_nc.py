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
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr


def _to_jsonable(value: Any) -> Any:
    """Convert common xarray/numpy values into JSON-serializable Python types.

    NetCDF metadata frequently contains numpy scalars/arrays or bytes.
    This helper keeps the returned dictionary safe to pass to `json.dumps`.
    """

    if value is None:
        return None

    # Numpy scalars -> Python scalars
    if isinstance(value, (np.generic,)):
        return value.item()

    # Numpy arrays -> lists
    if isinstance(value, np.ndarray):
        return value.tolist()

    # Bytes -> decode (best effort)
    if isinstance(value, (bytes, bytearray)):
        try:
            return value.decode("utf-8")
        except Exception:
            return repr(value)

    # Containers
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]

    # Anything else that is already JSON-compatible
    if isinstance(value, (str, int, bool)):
        return value

    # JSON does not support NaN/Infinity; convert to None.
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value

    # Fallback: stringify (prevents `TypeError: Object of type ... is not JSON serializable`)
    return str(value)


def _pick_name(existing: set[str], candidates: list[str]) -> str | None:
    """Pick the first candidate present in `existing`."""

    for name in candidates:
        if name in existing:
            return name
    return None


def _guess_time_lat_lon_names(ds: xr.Dataset, da: xr.DataArray) -> tuple[str | None, str | None, str | None]:
    """Best-effort guessing of time/lat/lon dimension names.

    We prefer dimensions that are present on the selected variable `da`.
    """

    dims = set(da.dims)
    coords = set(ds.coords.keys())

    # CF-ish conventions
    time_candidates = ["time", "Time", "t"]
    lat_candidates = ["lat", "latitude", "y", "nav_lat"]
    lon_candidates = ["lon", "longitude", "x", "nav_lon"]

    time_dim = _pick_name(dims, time_candidates) or _pick_name(coords, time_candidates)
    lat_dim = _pick_name(dims, lat_candidates) or _pick_name(coords, lat_candidates)
    lon_dim = _pick_name(dims, lon_candidates) or _pick_name(coords, lon_candidates)

    return time_dim, lat_dim, lon_dim


def _get_fill_value(da: xr.DataArray) -> Any:
    """Return `_FillValue` if present in attrs/encoding (or None)."""

    if "_FillValue" in da.attrs:
        return da.attrs.get("_FillValue")
    # Some backends store fill value in encoding
    enc = getattr(da, "encoding", {}) or {}
    if "_FillValue" in enc:
        return enc.get("_FillValue")
    return None


def inspect_netcdf_for_ui(
    path: Path,
    *,
    var_name: str = "sst",
    time_index: int = 0,
    lat_size: int = 10,
    lon_size: int = 10,
    convert_kelvin_to_celsius: bool = False,
    engine: str = "netcdf4",
) -> dict[str, Any]:
    """Open a NetCDF file lazily, return metadata + small preview for UI.

    Key properties:
    - Uses xarray for lazy IO: only reads metadata up-front.
    - Materializes only a small slice (time index + first lat/lon window) for preview/stats.
    - Returns a JSON-serializable dictionary.
    """

    # 1) Lazy open. This loads metadata (dims/coords/attrs) but not variable values.
    #    If dask is installed, chunks="auto" keeps operations lazy via dask.
    try:
        import dask  # noqa: F401

        ds = xr.open_dataset(path, engine=engine, chunks="auto")
    except Exception:
        # No dask (or other chunking failure). This is still memory-efficient because
        # netCDF-backed arrays read from disk on demand when we later slice.
        ds = xr.open_dataset(path, engine=engine)

    # 2) Dataset metadata (safe for UI display)
    dims_meta = {k: int(v) for k, v in ds.sizes.items()}
    coords_meta: dict[str, Any] = {}
    for name, c in ds.coords.items():
        coords_meta[name] = {
            "dims": list(c.dims),
            "shape": list(c.shape),
            "dtype": str(c.dtype),
        }

    dataset_meta = {
        "path": str(path),
        "dimensions": dims_meta,
        "coordinates": coords_meta,
        "global_attributes": _to_jsonable(dict(ds.attrs)),
        "available_variables": sorted(list(ds.data_vars.keys())),
    }

    if var_name not in ds.data_vars:
        return {
            "ok": False,
            "error": f"Variable '{var_name}' not found",
            "dataset": dataset_meta,
        }

    da = ds[var_name]

    # 3) Variable metadata/attributes
    fill_value = _get_fill_value(da)
    units = da.attrs.get("units")
    long_name = da.attrs.get("long_name") or da.attrs.get("standard_name")

    var_meta = {
        "name": var_name,
        "dims": list(da.dims),
        "shape": list(da.shape),
        "dtype": str(da.dtype),
        "attributes": {
            "units": _to_jsonable(units),
            "long_name": _to_jsonable(long_name),
            "_FillValue": _to_jsonable(fill_value),
        },
    }

    # 4) Replace fill values with NaN without loading full data.
    #    This creates a lazy masking operation.
    cleaned = da
    if fill_value is not None:
        try:
            fv = np.array(fill_value).item()
            if not (isinstance(fv, float) and np.isnan(fv)):
                cleaned = cleaned.where(cleaned != fv)
        except Exception:
            # If fill value can't be compared safely, fall back to no-op.
            pass

    # Optional unit conversion (Kelvin -> Celsius) applied lazily.
    converted_units = units
    if convert_kelvin_to_celsius:
        u = str(units).strip().lower() if units is not None else ""
        if u in {"k", "kelvin", "degrees_k", "degree_k"} or "kelvin" in u:
            cleaned = cleaned - 273.15
            converted_units = "°C"

    # 5) Safe slicing for large 3D variables (or larger).
    #    We select a single time index and a small lat/lon window.
    time_dim, lat_dim, lon_dim = _guess_time_lat_lon_names(ds, cleaned)
    indexers: dict[str, Any] = {}
    for dim in cleaned.dims:
        if time_dim is not None and dim == time_dim:
            indexers[dim] = int(time_index)
        elif lat_dim is not None and dim == lat_dim:
            indexers[dim] = slice(0, int(lat_size))
        elif lon_dim is not None and dim == lon_dim:
            indexers[dim] = slice(0, int(lon_size))
        else:
            # For any other dimension (e.g., depth/level), take the first element.
            # This keeps the preview small without reading everything.
            indexers[dim] = 0

    sliced = cleaned.isel(indexers)

    # 6) Materialize ONLY the sliced window for preview + stats.
    #    `.values` loads just this slice into memory.
    data = np.asarray(sliced.values, dtype=float)

    # Ensure missing are represented as NaN.
    # (If xarray already decoded `_FillValue`, data may already contain NaNs.)
    data = np.where(np.isfinite(data), data, np.nan)

    # Make a UI-friendly preview (nested lists).
    preview: Any
    if data.ndim == 0:
        preview = _to_jsonable(data.item())
    elif data.ndim == 1:
        preview = _to_jsonable(data.tolist())
    else:
        # For 2D+ (after our slicing, should usually be 2D lat x lon)
        preview = _to_jsonable(data.tolist())

    # 7) Summary statistics on the sliced data.
    total = int(data.size)
    missing = int(np.isnan(data).sum())
    missing_pct = float(100.0 * missing / total) if total > 0 else None

    finite = data[np.isfinite(data)]
    if finite.size == 0:
        stats = {"min": None, "max": None, "mean": None, "missing_pct": missing_pct}
    else:
        stats = {
            "min": float(np.nanmin(data)),
            "max": float(np.nanmax(data)),
            "mean": float(np.nanmean(data)),
            "missing_pct": missing_pct,
        }

    return {
        "ok": True,
        "dataset": dataset_meta,
        "variable": {
            **var_meta,
            "attributes": {**var_meta["attributes"], "units_converted": _to_jsonable(converted_units)},
        },
        "slice": {
            "time_index": int(time_index),
            "lat_size": int(lat_size),
            "lon_size": int(lon_size),
            "guessed_dims": {"time": time_dim, "lat": lat_dim, "lon": lon_dim},
            "applied_isel": {k: (v if isinstance(v, int) else [v.start, v.stop]) for k, v in indexers.items()},
            "result_dims": list(sliced.dims),
            "result_shape": list(sliced.shape),
        },
        "preview": preview,
        "stats": _to_jsonable(stats),
    }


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

    # UI-oriented preview mode (prints JSON)
    parser.add_argument("--preview-json", action="store_true", help="Print dataset+variable metadata and a small preview slice as JSON, then exit")
    parser.add_argument("--preview-var", default="sst", help="Variable name for --preview-json (default: sst)")
    parser.add_argument("--time-index", type=int, default=0, help="Time index for preview slicing (default: 0)")
    parser.add_argument("--lat-size", type=int, default=10, help="Latitude window size for preview slicing (default: 10)")
    parser.add_argument("--lon-size", type=int, default=10, help="Longitude window size for preview slicing (default: 10)")
    parser.add_argument("--k2c", action="store_true", help="Convert Kelvin to Celsius for preview if units indicate Kelvin")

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

    # Open lazily for existing CLI modes as well.
    ds = xr.open_dataset(args.path, engine=args.engine)

    if args.preview_json:
        result = inspect_netcdf_for_ui(
            args.path,
            var_name=args.preview_var,
            time_index=args.time_index,
            lat_size=args.lat_size,
            lon_size=args.lon_size,
            convert_kelvin_to_celsius=args.k2c,
            engine=args.engine,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0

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
