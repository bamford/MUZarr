"""Tests for spectral and spatial coordinates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from muzarr.coords import spectral_coordinates, wcs_from_header
from tests.fixtures.make_cube import write_muse_cube
import muzarr


def test_spectral_coordinates_match_header_formula(small_cube_path: Path) -> None:
    with fits.open(small_cube_path) as hdul:
        header = hdul["DATA"].header
        nwave = hdul["DATA"].data.shape[0]
    wave, unit = spectral_coordinates(header, nwave)
    assert unit == "Angstrom"
    expected = 4750.0 + np.arange(nwave) * 1.25
    np.testing.assert_allclose(wave, expected)


def test_open_cube_wavelength_coord(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path)
    expected = 4750.0 + np.arange(ds.sizes["wavelength"]) * 1.25
    np.testing.assert_allclose(ds.wavelength.values, expected)
    np.testing.assert_array_equal(ds.y.values, np.arange(ds.sizes["y"]))
    np.testing.assert_array_equal(ds.x.values, np.arange(ds.sizes["x"]))


def test_wavelength_selection(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path, load=True)
    band = ds.sel(wavelength=slice(4760, 4780))
    assert band.sizes["wavelength"] > 0
    assert float(band.wavelength.min()) >= 4760
    assert float(band.wavelength.max()) <= 4780


def test_wcs_from_header(small_cube_path: Path) -> None:
    with fits.open(small_cube_path) as hdul:
        wcs = wcs_from_header(hdul["DATA"].header)
    assert wcs.pixel_shape == (18, 16, 40) or wcs.array_shape == (40, 16, 18)


def test_cdelt_fallback(tmp_path: Path) -> None:
    path = write_muse_cube(tmp_path / "cdelt.fits", shape=(10, 4, 5))
    with fits.open(path, mode="update") as hdul:
        header = hdul["DATA"].header
        step = header["CD3_3"]
        # Replace the full CD matrix with CDELT-style WCS.
        for key in list(header.keys()):
            if key.startswith("CD"):
                del header[key]
        header["CDELT1"] = -5.55555555555556e-05
        header["CDELT2"] = 5.55555555555556e-05
        header["CDELT3"] = step
        hdul.flush()

    ds = muzarr.open_cube(path, load=True)
    assert float(ds.wavelength[1] - ds.wavelength[0]) == pytest.approx(1.25)
