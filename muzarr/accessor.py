"""xarray accessor for MUSE header access and Achlys-style reductions."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property
from typing import Any

import numpy as np
import xarray as xr
from astropy.io import fits
from astropy.wcs import WCS
from numpy.typing import ArrayLike

from muzarr.align import remap_wavelength_mask, wavelength_window_mask
from muzarr.dq import GOOD_DQ_VALUE, apply_dq_mask
from muzarr.headers import dict_to_header, merge_headers


@xr.register_dataset_accessor("muzarr")
class MuzarrAccessor:
    """Accessor for MUZarr Datasets: headers, WCS, and lazy sky/FoV helpers.

    Examples
    --------
    >>> ds = muzarr.open_cube("cube.fits")
    >>> white = ds.muzarr.mean_image()
    >>> sky = ds.muzarr.sky_spectrum(sky_mask, quantiles=(0.16, 0.5, 0.84))
    >>> flux, var = ds.muzarr.to_numpy(variables=("flux", "variance"), apply_dq=True)
    """

    def __init__(self, dataset: xr.Dataset):
        self._dataset = dataset
        if "_muzarr" not in dataset.attrs:
            raise AttributeError(
                "Dataset is not a MUZarr cube; open it with muzarr.open_cube()"
            )

    @property
    def _meta(self) -> dict:
        return self._dataset.attrs["_muzarr"]

    @property
    def filename(self) -> str:
        """Path to the source FITS file."""
        return str(self._meta["filename"])

    @cached_property
    def primary_header(self) -> fits.Header:
        """Primary HDU header."""
        return dict_to_header(self._meta["primary_header"])

    @cached_property
    def data_header(self) -> fits.Header:
        """DATA extension header (flux array)."""
        headers = self._meta["extension_headers"]
        if "DATA" in headers:
            return dict_to_header(headers["DATA"])
        first = next(iter(headers.values()))
        return dict_to_header(first)

    @cached_property
    def stat_header(self) -> fits.Header | None:
        """STAT extension header, if present."""
        headers = self._meta["extension_headers"]
        if "STAT" not in headers:
            return None
        return dict_to_header(headers["STAT"])

    @cached_property
    def dq_header(self) -> fits.Header | None:
        """DQ extension header, if present."""
        headers = self._meta["extension_headers"]
        if "DQ" not in headers:
            return None
        return dict_to_header(headers["DQ"])

    @cached_property
    def header(self) -> fits.Header:
        """Convenient merged header: primary cards plus DATA WCS/units."""
        return merge_headers(self.primary_header, self.data_header)

    def get(self, key: str, default: object = None) -> object:
        """Look up a keyword in the merged header."""
        return self.header.get(key, default)

    @cached_property
    def wcs(self) -> WCS:
        """Astropy WCS constructed from the DATA extension header."""
        return WCS(self.data_header, naxis=3)

    @property
    def variable_map(self) -> dict[str, str]:
        """Map of Dataset variable names to original FITS extension names."""
        return dict(self._meta["variable_map"])

    @property
    def wavelength_chunks(self) -> int | None:
        """Spectral chunk size used by the ManifestStore, if any."""
        return self._meta.get("wavelength_chunks")

    # ------------------------------------------------------------------
    # Flux / DQ
    # ------------------------------------------------------------------

    def _flux_name(self) -> str:
        if "flux" in self._dataset:
            return "flux"
        if "DATA" in self._dataset:
            return "DATA"
        raise KeyError("Dataset has no flux/DATA variable")

    def _dq_name(self) -> str | None:
        if "dq" in self._dataset:
            return "dq"
        if "DQ" in self._dataset:
            return "DQ"
        return None

    def _variance_name(self) -> str | None:
        if "variance" in self._dataset:
            return "variance"
        if "STAT" in self._dataset:
            return "STAT"
        return None

    @property
    def flux_masked(self) -> xr.DataArray:
        """Flux with bad DQ samples set to NaN (lazy when flux/dq are lazy).

        Convention: ``dq == 0`` is good; any non-zero DQ is masked.
        """
        flux = self._dataset[self._flux_name()]
        dq_name = self._dq_name()
        dq = self._dataset[dq_name] if dq_name is not None else None
        return apply_dq_mask(flux, dq, good_value=GOOD_DQ_VALUE)

    def _select_flux(self, *, apply_dq: bool) -> xr.DataArray:
        if apply_dq:
            return self.flux_masked
        return self._dataset[self._flux_name()]

    # ------------------------------------------------------------------
    # FoV images
    # ------------------------------------------------------------------

    def mean_image(
        self,
        wave_min: float | None = None,
        wave_max: float | None = None,
        *,
        apply_dq: bool = True,
        skipna: bool = True,
    ) -> xr.DataArray:
        """Mean FoV image over a wavelength window (lazy; chunk-limited I/O).

        Defaults to the full spectral range (white-light / continuum collapse).
        Only spectral chunks overlapping ``[wave_min, wave_max]`` are read.
        """
        flux = self._select_flux(apply_dq=apply_dq)
        if wave_min is not None or wave_max is not None:
            flux = flux.sel(wavelength=slice(wave_min, wave_max))
        if flux.sizes.get("wavelength", 0) == 0:
            raise ValueError("Wavelength window selects no channels")
        image = flux.mean(dim="wavelength", skipna=skipna)
        image.name = "mean_image"
        image.attrs = {
            "long_name": "mean FoV image",
            "wave_min": None if wave_min is None else float(wave_min),
            "wave_max": None if wave_max is None else float(wave_max),
            "apply_dq": apply_dq,
        }
        return image

    def band_image(
        self,
        wavelength_mask: ArrayLike | None = None,
        *,
        windows: Sequence[tuple[float, float]] | None = None,
        apply_dq: bool = True,
        skipna: bool = True,
    ) -> xr.DataArray:
        """Mean FoV image over a boolean spectral mask or wavelength windows.

        Prefer this for OH / sky-line sets where channels are not one contiguous
        slice. Uses ``isel`` on selected wavelength indices so only intersecting
        spectral chunks are needed.
        """
        if wavelength_mask is None and windows is None:
            raise ValueError("Provide wavelength_mask and/or windows")

        wave = self._dataset["wavelength"]
        mask = np.zeros(wave.shape, dtype=bool)
        if wavelength_mask is not None:
            mask |= np.asarray(wavelength_mask, dtype=bool)
        if windows is not None:
            mask |= wavelength_window_mask(wave.values, windows)
        if not mask.any():
            raise ValueError("Band selection matches no wavelengths")

        flux = self._select_flux(apply_dq=apply_dq)
        selected = flux.isel(wavelength=np.flatnonzero(mask))
        image = selected.mean(dim="wavelength", skipna=skipna)
        image.name = "band_image"
        image.attrs = {
            "long_name": "band FoV image",
            "n_channels": int(mask.sum()),
            "apply_dq": apply_dq,
        }
        return image

    # ------------------------------------------------------------------
    # Sky spectrum
    # ------------------------------------------------------------------

    def sky_spectrum(
        self,
        sky_mask: ArrayLike | xr.DataArray,
        quantiles: Sequence[float] = (0.16, 0.5, 0.84),
        *,
        apply_dq: bool = True,
        skipna: bool = True,
    ) -> xr.DataArray:
        """Spectral percentiles over sky spaxels (chunked along wavelength).

        Parameters
        ----------
        sky_mask:
            Boolean mask with dims ``(y, x)`` (True = use spaxel).
        quantiles:
            Quantiles in ``[0, 1]``. Default is 16 / 50 / 84%.

        Notes
        -----
        With spectral-only virtual chunks, each task loads one
        ``(chunk_z, ny, nx)`` slab, applies the spatial mask, and reduces to
        ``(n_quantiles, chunk_z)``. Peak RSS stays near one spectral chunk, not
        the full cube.
        """
        flux = self._select_flux(apply_dq=apply_dq)
        mask = self._as_sky_mask(sky_mask)
        if not bool(np.asarray(mask).any()):
            raise ValueError("sky_mask selects no spaxels")

        quantiles_arr = np.asarray(list(quantiles), dtype=np.float64)
        if quantiles_arr.ndim != 1 or quantiles_arr.size == 0:
            raise ValueError("quantiles must be a non-empty 1D sequence")
        if np.any((quantiles_arr < 0) | (quantiles_arr > 1)):
            raise ValueError("quantiles must lie in [0, 1]")

        masked = flux.where(mask)
        # Reduce spatial axes; dask schedules this per spectral chunk.
        result = masked.quantile(quantiles_arr, dim=("y", "x"), skipna=skipna)
        result = result.rename({"quantile": "quantile"})
        result.name = "sky_spectrum"
        result.attrs = {
            "long_name": "sky spectrum percentiles",
            "quantiles": [float(q) for q in quantiles_arr],
            "n_sky_spaxels": int(np.asarray(mask).sum()),
            "apply_dq": apply_dq,
        }
        return result

    def _as_sky_mask(self, sky_mask: ArrayLike | xr.DataArray) -> xr.DataArray:
        if isinstance(sky_mask, xr.DataArray):
            mask = sky_mask.astype(bool)
            if set(mask.dims) != {"y", "x"}:
                # Allow transposed or extra dims of size 1.
                mask = mask.squeeze(drop=True)
            if set(mask.dims) != {"y", "x"}:
                raise ValueError("sky_mask DataArray must have dims (y, x)")
            return mask

        arr = np.asarray(sky_mask, dtype=bool)
        ny = self._dataset.sizes["y"]
        nx = self._dataset.sizes["x"]
        if arr.shape != (ny, nx):
            raise ValueError(f"sky_mask shape {arr.shape} != {(ny, nx)}")
        return xr.DataArray(arr, dims=("y", "x"), name="sky_mask")

    # ------------------------------------------------------------------
    # Spectral alignment
    # ------------------------------------------------------------------

    def remap_mask_from(
        self,
        source: xr.Dataset | xr.DataArray,
        source_mask: ArrayLike,
        *,
        method: str = "nearest",
        max_distance: float | None = None,
    ) -> xr.DataArray:
        """Remap a boolean spectral mask onto this cube's wavelength grid."""
        if isinstance(source, xr.Dataset):
            source_wave = source["wavelength"].values
        elif isinstance(source, xr.DataArray) and "wavelength" in source.coords:
            source_wave = source["wavelength"].values
        elif isinstance(source, xr.DataArray) and source.name == "wavelength":
            source_wave = source.values
        else:
            raise TypeError("source must be a MUZarr Dataset or wavelength DataArray")

        mask = remap_wavelength_mask(
            source_wave,
            source_mask,
            self._dataset["wavelength"].values,
            method=method,
            max_distance=max_distance,
        )
        return xr.DataArray(
            mask,
            dims=("wavelength",),
            coords={"wavelength": self._dataset["wavelength"]},
            name="wavelength_mask",
        )

    def wavelength_mask_from_windows(
        self,
        windows: Sequence[tuple[float, float]],
    ) -> xr.DataArray:
        """Boolean spectral mask for wavelength windows on this cube."""
        mask = wavelength_window_mask(self._dataset["wavelength"].values, windows)
        return xr.DataArray(
            mask,
            dims=("wavelength",),
            coords={"wavelength": self._dataset["wavelength"]},
            name="wavelength_mask",
        )

    # ------------------------------------------------------------------
    # Dense hand-off
    # ------------------------------------------------------------------

    def to_numpy(
        self,
        variables: Sequence[str] = ("flux",),
        *,
        dtype: Any | None = None,
        apply_dq: bool = True,
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Materialize selected cube variables as dense ``(nw, ny, nx)`` arrays.

        This is the explicit hand-off for sklearn / NMF. Prefer this over
        casual ``.values`` so memory use is intentional.

        Parameters
        ----------
        variables:
            Dataset variable names. ``"flux"`` respects ``apply_dq`` when DQ is
            present. Other variables are loaded as-is.
        dtype:
            Optional NumPy dtype conversion applied to each output array.
        apply_dq:
            If True (default), flux is DQ-masked before materialization.

        Returns
        -------
        ndarray or tuple of ndarray
            One array for a single variable; otherwise a tuple in the requested
            order. Shape is ``(wavelength, y, x)``.
        """
        arrays: list[np.ndarray] = []
        for name in variables:
            if name in {"flux", "DATA"} and apply_dq:
                data = self._select_flux(apply_dq=True)
            else:
                if name not in self._dataset:
                    raise KeyError(name)
                data = self._dataset[name]
            values = np.asarray(data.values)
            if dtype is not None:
                values = values.astype(dtype, copy=False)
            arrays.append(values)

        if len(arrays) == 1:
            return arrays[0]
        return tuple(arrays)

    def load(
        self,
        *,
        apply_dq: bool = True,
        variables: Sequence[str] | None = None,
    ) -> xr.Dataset:
        """Return an in-memory Dataset (explicit dense load).

        Unlike ``ds.load()``, this can DQ-mask flux first and optionally subset
        variables. Still doubles memory relative to a single NumPy hand-off;
        use :meth:`to_numpy` when feeding sklearn.
        """
        ds = self._dataset
        if variables is not None:
            ds = ds[list(variables)]
        else:
            ds = ds.copy()
        if apply_dq and self._flux_name() in ds:
            ds = ds.assign({self._flux_name(): self.flux_masked})
        return ds.load()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self) -> str:
        """Return a short human-readable summary of the cube."""
        sizes = self._dataset.sizes
        object_name = self.get("OBJECT", "unknown")
        instrument = self.get("INSTRUME", "unknown")
        bunit = self.data_header.get("BUNIT", "unknown")
        wave = self._dataset.coords.get("wavelength")
        if wave is not None and wave.size:
            wave_range = f"{float(wave[0]):.2f}–{float(wave[-1]):.2f}"
            wave_unit = wave.attrs.get("units", "")
            wave_txt = f"{wave_range} {wave_unit}".strip()
        else:
            wave_txt = "n/a"
        vars_txt = ", ".join(self._dataset.data_vars)
        chunk_txt = self.wavelength_chunks
        chunk_line = (
            f"\n  spectral chunks: {chunk_txt} planes"
            if chunk_txt is not None
            else ""
        )
        return (
            f"MUZarr cube: {object_name} ({instrument})\n"
            f"  file: {self.filename}\n"
            f"  shape: {sizes.get('wavelength', '?')} × {sizes.get('y', '?')} × {sizes.get('x', '?')} "
            f"(wavelength, y, x)\n"
            f"  wavelength: {wave_txt}\n"
            f"  variables: {vars_txt}\n"
            f"  BUNIT: {bunit}"
            f"{chunk_line}"
        )
