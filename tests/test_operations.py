"""Tests for simple scientific operations on MUZarr Datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import muzarr


def test_white_light_image(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path, load=True)
    white = ds.flux.sum(dim="wavelength", skipna=True)
    assert white.dims == ("y", "x")
    assert white.shape == (ds.sizes["y"], ds.sizes["x"])
    assert np.isfinite(white.values).all() or np.isfinite(white.values).any()


def test_mean_spectrum(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path, load=True)
    spectrum = ds.flux.mean(dim=("y", "x"), skipna=True)
    assert spectrum.dims == ("wavelength",)
    assert spectrum.shape == (ds.sizes["wavelength"],)
    # Emission blob should raise the mean near the feature wavelength.
    peak_idx = int(np.argmax(spectrum.values))
    assert 5 <= peak_idx <= ds.sizes["wavelength"] - 5


def test_subcube_isel(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path, load=True)
    sub = ds.isel(wavelength=slice(10, 20), y=slice(2, 8), x=slice(3, 9))
    assert sub.flux.shape == (10, 6, 6)
    assert float(sub.wavelength[0]) == pytest.approx(float(ds.wavelength[10]))


def test_single_spaxel_spectrum(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path, load=True)
    spaxel = ds.flux.isel(y=ds.sizes["y"] // 2, x=ds.sizes["x"] // 2)
    assert spaxel.dims == ("wavelength",)
    assert spaxel.shape == (ds.sizes["wavelength"],)


def test_narrowband_image(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path, load=True)
    center = float(ds.wavelength[ds.sizes["wavelength"] // 3])
    narrow = ds.flux.sel(wavelength=slice(center - 5, center + 5)).mean("wavelength", skipna=True)
    assert narrow.shape == (ds.sizes["y"], ds.sizes["x"])
    # Peak should be near the injected blob center.
    ypeak, xpeak = np.unravel_index(np.nanargmax(narrow.values), narrow.shape)
    assert abs(ypeak - ds.sizes["y"] // 2) <= 2
    assert abs(xpeak - ds.sizes["x"] // 2) <= 2


def test_operations_agree_with_mpdaf(small_cube_path: Path) -> None:
    pytest.importorskip("mpdaf")
    from mpdaf.obj import Cube

    ds = muzarr.open_cube(small_cube_path, load=True)
    cube = Cube(str(small_cube_path))

    muzarr_white = ds.flux.sum(dim="wavelength", skipna=True).values
    mpdaf_white = cube.sum(axis=0).data.data
    np.testing.assert_allclose(muzarr_white, mpdaf_white, equal_nan=True, rtol=1e-5, atol=1e-5)

    muzarr_spec = ds.flux.mean(dim=("y", "x"), skipna=True).values
    mpdaf_spec = cube.mean(axis=(1, 2)).data.data
    np.testing.assert_allclose(muzarr_spec, mpdaf_spec, equal_nan=True, rtol=1e-5, atol=1e-5)

    muzarr_sub = ds.flux.isel(wavelength=slice(5, 15), y=slice(1, 10), x=slice(2, 12)).values
    mpdaf_sub = cube[5:15, 1:10, 2:12].data.data
    np.testing.assert_allclose(muzarr_sub, mpdaf_sub, equal_nan=True)
