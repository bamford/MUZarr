"""Open MUSE FITS datacubes as xarray Datasets."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Literal

import xarray as xr
from astropy.io import fits
from virtualizarr import open_virtual_dataset
from virtualizarr.parsers import FITSParser

from muzarr._registry import local_file_url, local_registry
from muzarr.chunking import (
    rechunk_manifest_store,
    resolve_wavelength_chunks,
    stride_manifest_store,
)
from muzarr.coords import coordinate_arrays, spectral_coordinates
from muzarr.dq import apply_dq_mask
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

ChunksArg = dict[str, int] | Literal["auto"] | int | None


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


def _cube_shape_and_itemsize(
    extension_headers: dict[str, fits.Header],
) -> tuple[tuple[int, int, int], int]:
    header = extension_headers.get("DATA") or next(iter(extension_headers.values()))
    shape = (
        int(header["NAXIS3"]),
        int(header["NAXIS2"]),
        int(header["NAXIS1"]),
    )
    bitpix = abs(int(header.get("BITPIX", 32)))
    itemsize = max(1, bitpix // 8)
    return shape, itemsize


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
    wavelength_chunks: int | None = None,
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
            "wavelength_chunks": wavelength_chunks,
        },
    }

    for var_name, ext_name in ds.attrs["_muzarr"]["variable_map"].items():
        if var_name in ds:
            header = extension_headers[ext_name]
            ds[var_name].attrs = extension_attrs_from_header(header)

    # Keep a WCS-ready header snapshot for the accessor.
    ds.attrs["_muzarr"]["wcs_header"] = header_to_dict(data_header)
    return ds


def _parse_manifest_store(
    *,
    url: str,
    registry: Any,
    extensions: list[str],
    wavelength_chunks: int | None,
    spectral_stride: int = 1,
):
    parser = FITSParser(
        reader_options={
            "extension": extensions,
            "primary_attr_to_group": True,
        }
    )
    store = parser(url=url, registry=registry)
    # Stride first from the original single-chunk HDU so retained planes stay
    # independent byte ranges; then apply spectral chunk grouping if requested.
    if spectral_stride > 1:
        store = stride_manifest_store(store, spectral_stride=spectral_stride)
        # After stride, planes are 1-thick chunks; optional regrouping would
        # require contiguous kept planes, which stride breaks. Keep stride chunks.
        return store
    if wavelength_chunks is not None:
        store = rechunk_manifest_store(store, wavelength_chunks=wavelength_chunks)
    return store


def _apply_dq_inplace(ds: xr.Dataset) -> xr.Dataset:
    flux_name = "flux" if "flux" in ds else "DATA" if "DATA" in ds else None
    dq_name = "dq" if "dq" in ds else "DQ" if "DQ" in ds else None
    if flux_name is None or dq_name is None:
        return ds
    masked = apply_dq_mask(ds[flux_name], ds[dq_name])
    return ds.assign({flux_name: masked})


def open_cube(
    path: str | Path,
    *,
    extensions: Iterable[str] | None = None,
    rename_vars: bool = True,
    chunks: ChunksArg = "auto",
    spectral_stride: int = 1,
    apply_dq: bool = False,
    load: bool = False,
    drop_variables: Iterable[str] | None = None,
    registry: Any | None = None,
) -> xr.Dataset:
    """Open a MUSE FITS datacube as an :class:`xarray.Dataset`.

    Uses VirtualiZarr's :class:`~virtualizarr.parsers.FITSParser` to virtualize
    the FITS extensions, then exposes them through xarray. By default the
    returned Dataset is backed by a ManifestStore (lazy reads) with spectral
    chunking suitable for datacube access. Set ``load=True`` to materialize
    arrays in memory.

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
        Spectral chunking for virtualized arrays.

        * ``"auto"`` (default): choose a wavelength chunk size targeting
          ~8 MiB full spatial planes.
        * ``int``: wavelength planes per chunk.
        * ``{"wavelength": n}`` or ``{"z": n}``: same, with optional ignored
          spatial keys (spatial virtual sub-chunks are not contiguous in FITS).
        * ``None``: keep kerchunk's single-chunk-per-extension layout.

        When Dask is installed, the Dataset is opened with those Zarr chunks.
        Ignored when ``spectral_stride > 1`` (stride uses one-plane chunks).
    spectral_stride:
        Keep every Nth wavelength plane in the ManifestStore (prototyping).
        Cooperates with virtualization by retaining only those plane byte
        ranges. Default ``1`` keeps the full spectral axis.
    apply_dq:
        If True, replace flux with a lazy DQ-masked array (``dq == 0`` good).
        Prefer ``ds.muzarr.flux_masked`` / per-method ``apply_dq`` when you want
        the raw flux retained alongside a masked view.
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
    if spectral_stride < 1:
        raise ValueError("spectral_stride must be >= 1")

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    requested = tuple(extensions) if extensions is not None else DEFAULT_EXTENSIONS
    present = _existing_extensions(path, requested)
    primary_header = _read_primary_header(path)
    extension_headers = {name: _read_extension_header(path, name) for name in present}
    shape, itemsize = _cube_shape_and_itemsize(extension_headers)
    wavelength_chunks = resolve_wavelength_chunks(
        chunks, shape=shape, itemsize=itemsize
    )

    url = local_file_url(path)
    registry = registry or local_registry(path)
    store = _parse_manifest_store(
        url=url,
        registry=registry,
        extensions=present,
        wavelength_chunks=wavelength_chunks,
        spectral_stride=spectral_stride,
    )
    # Record the snapped chunk size actually used in the ManifestStore.
    if store._group.arrays:
        sample = next(iter(store._group.arrays.values()))
        wavelength_chunks = int(sample.metadata.chunk_grid.chunk_shape[0])

    if load:
        ds = store.to_virtual_dataset(loadable_variables=present).load()
    else:
        open_kwargs: dict[str, Any] = {
            "engine": "zarr",
            "consolidated": False,
            "zarr_format": 3,
        }
        try:
            import dask  # noqa: F401
        except ImportError:
            pass
        else:
            # Use the ManifestStore's (possibly rechunked) native layout.
            open_kwargs["chunks"] = {}
        ds = xr.open_dataset(store, **open_kwargs)

    ds = _normalize_dataset(
        ds,
        path=path,
        primary_header=primary_header,
        extension_headers=extension_headers,
        rename_vars=rename_vars,
        wavelength_chunks=wavelength_chunks,
    )
    ds.attrs["_muzarr"]["spectral_stride"] = int(spectral_stride)

    # Stride thins the wavelength axis: rebuild coordinates from the thinned data.
    if spectral_stride > 1 and "wavelength" in ds.dims:
        data_header = extension_headers.get("DATA") or next(
            iter(extension_headers.values())
        )
        full_wave, wave_unit = spectral_coordinates(data_header, shape[0])
        thinned = full_wave[::spectral_stride]
        ds = ds.assign_coords(
            wavelength=xr.DataArray(
                thinned,
                dims=("wavelength",),
                attrs={"units": wave_unit, "long_name": "wavelength"},
            )
        )

    if apply_dq:
        ds = _apply_dq_inplace(ds)
        ds.attrs["_muzarr"]["apply_dq"] = True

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
    chunks: ChunksArg = "auto",
    spectral_stride: int = 1,
    registry: Any | None = None,
) -> xr.Dataset:
    """Open a MUSE cube as a VirtualiZarr virtual Dataset (ManifestArrays).

    This keeps chunk references only and is useful for inspecting metadata or
    serializing virtual references. For analysis, prefer :func:`open_cube`.
    """
    if spectral_stride < 1:
        raise ValueError("spectral_stride must be >= 1")

    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    requested = tuple(extensions) if extensions is not None else DEFAULT_EXTENSIONS
    present = _existing_extensions(path, requested)
    primary_header = _read_primary_header(path)
    extension_headers = {name: _read_extension_header(path, name) for name in present}
    shape, itemsize = _cube_shape_and_itemsize(extension_headers)
    wavelength_chunks = resolve_wavelength_chunks(
        chunks, shape=shape, itemsize=itemsize
    )

    url = local_file_url(path)
    registry = registry or local_registry(path)
    store = _parse_manifest_store(
        url=url,
        registry=registry,
        extensions=present,
        wavelength_chunks=wavelength_chunks,
        spectral_stride=spectral_stride,
    )
    if store._group.arrays:
        sample = next(iter(store._group.arrays.values()))
        wavelength_chunks = int(sample.metadata.chunk_grid.chunk_shape[0])
    ds = store.to_virtual_dataset()
    ds = _normalize_dataset(
        ds,
        path=path,
        primary_header=primary_header,
        extension_headers=extension_headers,
        rename_vars=rename_vars,
        wavelength_chunks=wavelength_chunks,
    )
    ds.attrs["_muzarr"]["spectral_stride"] = int(spectral_stride)
    if spectral_stride > 1 and "wavelength" in ds.dims:
        data_header = extension_headers.get("DATA") or next(
            iter(extension_headers.values())
        )
        full_wave, wave_unit = spectral_coordinates(data_header, shape[0])
        thinned = full_wave[::spectral_stride]
        ds = ds.assign_coords(
            wavelength=xr.DataArray(
                thinned,
                dims=("wavelength",),
                attrs={"units": wave_unit, "long_name": "wavelength"},
            )
        )
    return ds
