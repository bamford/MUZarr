"""World-coordinate helpers for MUSE datacubes."""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from numpy.typing import NDArray


def spectral_coordinates(header: fits.Header, nwave: int) -> tuple[NDArray[np.floating[Any]], str]:
    """Return wavelength coordinates and unit string from a FITS header.

    Uses the native FITS spectral unit (typically Angstrom for MUSE) rather
    than converting through :class:`~astropy.wcs.WCS`, which may rewrite
    air-wavelength axes into SI units.
    """
    crval = float(header["CRVAL3"])
    crpix = float(header.get("CRPIX3", 1.0))
    if "CD3_3" in header:
        step = float(header["CD3_3"])
    elif "CDELT3" in header:
        step = float(header["CDELT3"])
    else:
        raise KeyError("Spectral WCS requires CD3_3 or CDELT3")

    pixels = np.arange(nwave, dtype=np.float64)
    wavelength = crval + (pixels + 1.0 - crpix) * step
    unit = str(header.get("CUNIT3", "Angstrom")).strip()
    return wavelength, unit


def spatial_pixel_coordinates(ny: int, nx: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Return 0-based pixel index coordinates for the spatial axes."""
    return np.arange(ny, dtype=np.int64), np.arange(nx, dtype=np.int64)


def wcs_from_header(header: fits.Header) -> WCS:
    """Construct a 3D WCS from a DATA/STAT extension header."""
    return WCS(header, naxis=3)


def coordinate_arrays(
    header: fits.Header,
    shape: tuple[int, int, int],
) -> dict[str, Any]:
    """Build coordinate arrays for ``(wavelength, y, x)`` dimensions.

    Parameters
    ----------
    header:
        FITS header containing WCS keywords (usually the DATA extension).
    shape:
        Array shape as ``(nwave, ny, nx)``.
    """
    nwave, ny, nx = shape
    wavelength, wave_unit = spectral_coordinates(header, nwave)
    y, x = spatial_pixel_coordinates(ny, nx)
    return {
        "wavelength": ("wavelength", wavelength, {"units": wave_unit, "long_name": "wavelength"}),
        "y": ("y", y, {"long_name": "spatial y pixel index"}),
        "x": ("x", x, {"long_name": "spatial x pixel index"}),
    }
