"""xarray accessor for convenient MUSE header / WCS access."""

from __future__ import annotations

from functools import cached_property

import xarray as xr
from astropy.io import fits
from astropy.wcs import WCS

from muzarr.headers import dict_to_header, merge_headers


@xr.register_dataset_accessor("muzarr")
class MuzarrAccessor:
    """Accessor exposing FITS headers and WCS for MUZarr Datasets.

    Examples
    --------
    >>> ds = muzarr.open_cube("cube.fits")
    >>> ds.muzarr.primary_header["OBJECT"]
    >>> ds.muzarr.data_header["BUNIT"]
    >>> ds.muzarr.wcs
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
        # Fall back to the first stored extension header.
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
        """Convenient merged header: primary cards plus DATA WCS/units.

        Primary-header values are kept; DATA-extension keywords (including
        WCS and ``BUNIT``) override on conflict. This mirrors the practical
        need to consult both HDUs when working with MUSE cubes.
        """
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
        return (
            f"MUZarr cube: {object_name} ({instrument})\n"
            f"  file: {self.filename}\n"
            f"  shape: {sizes.get('wavelength', '?')} × {sizes.get('y', '?')} × {sizes.get('x', '?')} "
            f"(wavelength, y, x)\n"
            f"  wavelength: {wave_txt}\n"
            f"  variables: {vars_txt}\n"
            f"  BUNIT: {bunit}"
        )
