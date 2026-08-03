"""Open MUSE FITS datacubes as xarray Datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Literal

import xarray as xr
from astropy.io import fits
from virtualizarr import open_virtual_dataset
from virtualizarr.parsers import FITSParser

from muzarr._registry import local_file_url, local_registry
from muzarr.coords import coordinate_arrays
from muzarr.headers import (
    extension_attrs_from_header,
    header_to_dict,
    primary_attrs_from_header,
)

DEFAULT_EXTENSIONS = ("DATA", "STAT", "DQ")

VAR_RENAMES = {
    "DATA": "flux",
    "STAT": "variance",
    "DQ": "dq",
}


def _existing_extensions(path: Path, candidates: Iterable[str]) -> list[str]:
    with fits.open(path, memmap=True) as hdul:
        names = {hdu.name.upper() for hdu in hdul if getattr(hdu, "name", None)}
    ordered = [name for name in candidates if name.upper() in names]
    if "DATA" not in {name.upper() for name in ordered}:
        # Fall back to the first image extension with NAXIS=3 if unnamed.
        with fits.open(path, memmap=True) as hdul:
            for index, hdu in enumerate(hdul):
                if getattr(hdu, "is_image", False) and hdu.header.get("NAXIS", 0) == 3:
                    return [hdu.name or str(index)]
        raise ValueError(f"No DATA (or 3D image) extension found in {path}")
    return ordered


def _read_extension_header(path: Path, ext: str | int) -> fits.Header:
    with fits.open(path, memmap=True) as hdul:
        return hdul[ext].header.copy()


def _read_primary_header(path: Path) -> fits.Header:
    with fits.open(path, memmap=True) as hdul:
        return hdul[0].header.copy()


def _attach_coordinates(ds: xr.Dataset, data_header: fits.Header) -> xr.Dataset:
    # VirtualiZarr/kerchunk use (z, y, x) for FITS NAXIS3/2/1.
    if "z" in ds.dims:
        ds = ds.rename({"z": "wavelength"})

    if not {"wavelength", "y", "x"}.issubset(ds.dims):
        return ds

    shape = (
        int(ds.sizes["wavelength"]),
        int(ds.sizes["y"]),
        int(ds.sizes["x"]),
    )
    coords = coordinate_arrays(data_header, shape)
    return ds.assign_coords(
        {
            name: xr.DataArray(values, dims=dims, attrs=attrs)
            for name, (dims, values, attrs) in coords.items()
        }
    )


def _normalize_dataset(
    ds: xr.Dataset,
    *,
    path: Path,
    primary_header: fits.Header,
    extension_headers: dict[str, fits.Header],
    rename_vars: bool,
) -> xr.Dataset:
    data_header = extension_headers.get("DATA") or next(iter(extension_headers.values()))
    ds = _attach_coordinates(ds, data_header)

    if rename_vars:
        renames = {src: dst for src, dst in VAR_RENAMES.items() if src in ds.data_vars}
        ds = ds.rename(renames)

    # Prefer cleaned attrs from the on-disk headers (drop structural cards).
    ds.attrs = {
        **primary_attrs_from_header(primary_header),
        "_muzarr": {
            "filename": str(path.resolve()),
            "primary_header": header_to_dict(primary_header),
            "extension_headers": {
                name: header_to_dict(header) for name, header in extension_headers.items()
            },
            "variable_map": {
                (VAR_RENAMES.get(name, name) if rename_vars else name): name
                for name in extension_headers
            },
        },
    }

    for var_name, ext_name in ds.attrs["_muzarr"]["variable_map"].items():
        if var_name in ds:
            header = extension_headers[ext_name]
            ds[var_name].attrs = extension_attrs_from_header(header)

    # Keep a WCS-ready header snapshot for the accessor.
    ds.attrs["_muzarr"]["wcs_header"] = header_to_dict(data_header)
    return ds


def open_cube(
    path: str | Path,
    *,
    extensions: Iterable[str] | None = None,
    rename_vars: bool = True,
    chunks: dict[str, int] | Literal["auto"] | None = "auto",
    load: bool = False,
    drop_variables: Iterable[str] | None = None,
    registry: Any | None = None,
) -> xr.Dataset:
    """Open a MUSE FITS datacube as an :class:`xarray.Dataset`.

    Uses VirtualiZarr's :class:`~virtualizarr.parsers.FITSParser` to virtualize
    the FITS extensions, then exposes them through xarray. By default the
    returned Dataset is backed by a ManifestStore (lazy reads). Set
    ``load=True`` to materialize arrays in memory.

    Parameters
    ----------
    path:
        Local path to a MUSE datacube FITS file.
    extensions:
        FITS extensions to include. Defaults to ``DATA``, ``STAT``, and ``DQ``
        when present.
    rename_vars:
        If True (default), rename ``DATA``→``flux``, ``STAT``→``variance``,
        and ``DQ``→``dq``.
    chunks:
        Chunking for the opened Dataset. ``"auto"`` (default) uses the native
        Zarr/FITS chunk layout via Dask when available. ``None`` leaves arrays
        lazy without Dask chunking. Ignored when ``load=True``.
    load:
        If True, load array values into memory immediately.
    drop_variables:
        Optional variable names to drop after opening (using original or
        renamed names depending on ``rename_vars``).
    registry:
        Optional :class:`~obspec_utils.registry.ObjectStoreRegistry`. A local
        registry is created automatically for filesystem paths.

    Returns
    -------
    xarray.Dataset
        Dataset with dimensions ``(wavelength, y, x)``, spectral coordinates,
        and FITS header metadata available via ``ds.attrs`` and ``ds.muzarr``.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    requested = tuple(extensions) if extensions is not None else DEFAULT_EXTENSIONS
    present = _existing_extensions(path, requested)
    primary_header = _read_primary_header(path)
    extension_headers = {name: _read_extension_header(path, name) for name in present}

    url = local_file_url(path)
    registry = registry or local_registry(path)
    parser = FITSParser(
        reader_options={
            "extension": present,
            "primary_attr_to_group": True,
        }
    )

    if load:
        with open_virtual_dataset(
            url=url,
            parser=parser,
            registry=registry,
            loadable_variables=present,
        ) as vds:
            ds = vds.load()
    else:
        manifest_store = parser(url=url, registry=registry)
        open_kwargs: dict[str, Any] = {
            "engine": "zarr",
            "consolidated": False,
            "zarr_format": 3,
        }
        if chunks == "auto":
            try:
                import dask  # noqa: F401
            except ImportError:
                chunks = None
            else:
                open_kwargs["chunks"] = {}
        if chunks not in (None, "auto"):
            open_kwargs["chunks"] = chunks
        ds = xr.open_dataset(manifest_store, **open_kwargs)

    ds = _normalize_dataset(
        ds,
        path=path,
        primary_header=primary_header,
        extension_headers=extension_headers,
        rename_vars=rename_vars,
    )

    if drop_variables:
        drop = [name for name in drop_variables if name in ds]
        if drop:
            ds = ds.drop_vars(drop)

    return ds


def open_virtual_cube(
    path: str | Path,
    *,
    extensions: Iterable[str] | None = None,
    rename_vars: bool = True,
    registry: Any | None = None,
) -> xr.Dataset:
    """Open a MUSE cube as a VirtualiZarr virtual Dataset (ManifestArrays).

    This keeps chunk references only and is useful for inspecting metadata or
    serializing virtual references. For analysis, prefer :func:`open_cube`.
    """
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    requested = tuple(extensions) if extensions is not None else DEFAULT_EXTENSIONS
    present = _existing_extensions(path, requested)
    primary_header = _read_primary_header(path)
    extension_headers = {name: _read_extension_header(path, name) for name in present}

    url = local_file_url(path)
    registry = registry or local_registry(path)
    parser = FITSParser(
        reader_options={
            "extension": present,
            "primary_attr_to_group": True,
        }
    )
    ds = open_virtual_dataset(url=url, parser=parser, registry=registry)
    return _normalize_dataset(
        ds,
        path=path,
        primary_header=primary_header,
        extension_headers=extension_headers,
        rename_vars=rename_vars,
    )
