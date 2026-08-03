"""Synthetic MUSE-like FITS datacube factory for tests and benchmarks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from numpy.typing import NDArray


def _wcs_cards(*, is_stat: bool = False, is_dq: bool = False) -> dict:
    if is_dq:
        bunit = ""
        hduclas2 = "QUALITY"
        object_name = "TEST (DQ)"
    elif is_stat:
        bunit = "(10**(-20)*erg/s/cm**2/Angstrom)**2"
        hduclas2 = "ERROR"
        object_name = "TEST (STAT)"
    else:
        bunit = "10**(-20)*erg/s/cm**2/Angstrom"
        hduclas2 = "DATA"
        object_name = "TEST (DATA)"

    cards = {
        "BUNIT": bunit,
        "CRPIX1": 12.5,
        "CRPIX2": 10.5,
        "CRPIX3": 1.0,
        "CRVAL1": 150.0,
        "CRVAL2": 2.0,
        "CRVAL3": 4750.0,
        "CD1_1": -5.55555555555556e-05,
        "CD1_2": 0.0,
        "CD2_1": 0.0,
        "CD2_2": 5.55555555555556e-05,
        "CD3_3": 1.25,
        "CTYPE1": "RA---TAN",
        "CTYPE2": "DEC--TAN",
        "CTYPE3": "AWAV",
        "CUNIT1": "deg",
        "CUNIT2": "deg",
        "CUNIT3": "Angstrom",
        "HDUCLASS": "ESO",
        "HDUDOC": "DICD",
        "HDUVERS": "DICD version 6",
        "HDUCLAS1": "IMAGE",
        "HDUCLAS2": hduclas2,
        "OBJECT": object_name,
    }
    if is_stat:
        cards["HDUCLAS3"] = "MSE"
        cards["SCIDATA"] = "DATA"
    return cards


def make_muse_cube_arrays(
    shape: tuple[int, int, int] = (50, 20, 25),
    *,
    seed: int = 0,
    include_nan: bool = True,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.int32]]:
    """Create synthetic flux, variance, and DQ arrays with shape ``(z, y, x)``."""
    rng = np.random.default_rng(seed)
    nz, ny, nx = shape
    flux = rng.normal(loc=1.0, scale=0.5, size=shape).astype(np.float32)
    # Add a compact emission feature for realistic reductions.
    z0, y0, x0 = nz // 3, ny // 2, nx // 2
    zz, yy, xx = np.ogrid[:nz, :ny, :nx]
    blob = np.exp(-(((zz - z0) / 2.0) ** 2 + ((yy - y0) / 1.5) ** 2 + ((xx - x0) / 1.5) ** 2))
    flux += (5.0 * blob).astype(np.float32)
    variance = (np.abs(rng.normal(size=shape)) * 0.05 + 0.01).astype(np.float32)
    dq = np.zeros(shape, dtype=np.int32)
    if include_nan:
        flux[min(5, nz - 1), min(3, ny - 1), min(4, nx - 1)] = np.nan
        dq[min(5, nz - 1), min(3, ny - 1), min(4, nx - 1)] = 1
    return flux, variance, dq


def write_muse_cube(
    path: str | Path,
    shape: tuple[int, int, int] = (50, 20, 25),
    *,
    seed: int = 0,
    include_stat: bool = True,
    include_dq: bool = False,
    include_nan: bool = True,
    primary_extra: dict | None = None,
) -> Path:
    """Write a MUSE-like multi-extension FITS datacube and return its path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    flux, variance, dq = make_muse_cube_arrays(shape, seed=seed, include_nan=include_nan)

    primary = fits.PrimaryHDU()
    primary.header["OBJECT"] = "TEST"
    primary.header["INSTRUME"] = "MUSE"
    primary.header["TELESCOP"] = "ESO-VLT-U4"
    primary.header["EXPTIME"] = 1200.0
    primary.header["ORIGIN"] = "ESO"
    primary.header["PIPELINE"] = "MUZarr-test"
    if primary_extra:
        for key, value in primary_extra.items():
            primary.header[key] = value

    hdus: list[fits.PrimaryHDU | fits.ImageHDU] = [primary]

    data_hdu = fits.ImageHDU(data=flux, name="DATA")
    for key, value in _wcs_cards(is_stat=False).items():
        data_hdu.header[key] = value
    hdus.append(data_hdu)

    if include_stat:
        stat_hdu = fits.ImageHDU(data=variance, name="STAT")
        for key, value in _wcs_cards(is_stat=True).items():
            stat_hdu.header[key] = value
        hdus.append(stat_hdu)

    if include_dq:
        dq_hdu = fits.ImageHDU(data=dq, name="DQ")
        for key, value in _wcs_cards(is_dq=True).items():
            dq_hdu.header[key] = value
        hdus.append(dq_hdu)

    fits.HDUList(hdus).writeto(path, overwrite=True)
    return path
