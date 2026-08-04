"""Tests for Achlys-oriented FoV / sky / DQ / numpy helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

import muzarr
from tests.fixtures.make_cube import write_muse_cube


@pytest.fixture
def cube_path(tmp_path: Path) -> Path:
    return write_muse_cube(tmp_path / "cube.fits", shape=(40, 16, 18), include_dq=True, seed=1)


def test_mean_image_full_and_window(cube_path: Path) -> None:
    ds = muzarr.open_cube(cube_path, chunks=8)
    white = ds.muzarr.mean_image()
    assert white.dims == ("y", "x")
    assert white.shape == (16, 18)
    # Windowed mean should only use channels in range.
    band = ds.muzarr.mean_image(wave_min=4760, wave_max=4780)
    assert band.shape == (16, 18)
    assert band.attrs["wave_min"] == 4760
    assert float(band.mean()) != pytest.approx(float(white.mean()))


def test_band_image_mask_and_windows(cube_path: Path) -> None:
    ds = muzarr.open_cube(cube_path, chunks=8)
    wave = ds.wavelength.values
    mask = (wave >= 4760) & (wave <= 4770)
    img_mask = ds.muzarr.band_image(wavelength_mask=mask)
    img_win = ds.muzarr.band_image(windows=[(4760, 4770)])
    np.testing.assert_allclose(img_mask.values, img_win.values, equal_nan=True)
    assert img_mask.attrs["n_channels"] == int(mask.sum())


def test_flux_masked_sets_nonzero_dq_to_nan(cube_path: Path) -> None:
    ds = muzarr.open_cube(cube_path, load=True)
    # Fixture marks one bad voxel with dq=1 and flux NaN already; force another.
    ds["dq"].values[10, 2, 3] = 5
    ds["flux"].values[10, 2, 3] = 42.0
    masked = ds.muzarr.flux_masked
    assert np.isnan(masked.values[10, 2, 3])
    assert masked.values[0, 0, 0] == pytest.approx(ds.flux.values[0, 0, 0])


def test_apply_dq_on_open(cube_path: Path) -> None:
    ds = muzarr.open_cube(cube_path, apply_dq=True, load=True)
    assert ds.attrs["_muzarr"].get("apply_dq") is True
    # Bad DQ sample from fixture should be NaN in flux.
    assert np.isnan(ds.flux.values[5, 3, 4])


def test_sky_spectrum_quantiles(cube_path: Path) -> None:
    ds = muzarr.open_cube(cube_path, chunks=8, load=True)
    sky = np.zeros((16, 18), dtype=bool)
    sky[1:4, 1:5] = True
    # Put a distinct sky continuum in those spaxels.
    ds.flux.values[:, sky] = 3.0
    ds.flux.values[:, ~sky] = 100.0

    spec = ds.muzarr.sky_spectrum(sky, quantiles=(0.16, 0.5, 0.84), apply_dq=False)
    assert spec.dims == ("quantile", "wavelength")
    assert spec.shape == (3, 40)
    np.testing.assert_allclose(spec.sel(quantile=0.5).values, 3.0, atol=1e-5)


def test_sky_spectrum_rejects_empty_mask(cube_path: Path) -> None:
    ds = muzarr.open_cube(cube_path)
    with pytest.raises(ValueError, match="no spaxels"):
        ds.muzarr.sky_spectrum(np.zeros((16, 18), dtype=bool))


def test_to_numpy_materializes_and_masks(cube_path: Path) -> None:
    ds = muzarr.open_cube(cube_path)
    flux = ds.muzarr.to_numpy(variables=("flux",), apply_dq=True)
    assert isinstance(flux, np.ndarray)
    assert flux.shape == (40, 16, 18)
    assert np.isnan(flux[5, 3, 4])

    flux2, var = ds.muzarr.to_numpy(
        variables=("flux", "variance"), dtype=np.float64, apply_dq=True
    )
    assert flux2.dtype == np.float64
    assert var.shape == flux2.shape


def test_spectral_stride_thins_axis(cube_path: Path) -> None:
    full = muzarr.open_cube(cube_path, load=True)
    thin = muzarr.open_cube(cube_path, spectral_stride=2, load=True)
    assert thin.sizes["wavelength"] == 20
    np.testing.assert_allclose(thin.wavelength.values, full.wavelength.values[::2])
    np.testing.assert_allclose(thin.flux.values, full.flux.values[::2], equal_nan=True)
    assert thin.attrs["_muzarr"]["spectral_stride"] == 2
    # Stride path uses one-plane virtual chunks.
    assert thin.muzarr.wavelength_chunks == 1


def test_remap_wavelength_mask_nearest_and_windows(cube_path: Path) -> None:
    ds_a = muzarr.open_cube(cube_path)
    # Slightly shifted grid for cube B.
    path_b = cube_path.parent / "cube_b.fits"
    write_muse_cube(path_b, shape=(36, 16, 18), seed=2)
    ds_b = muzarr.open_cube(path_b)

    mask_a = (ds_a.wavelength.values >= 4760) & (ds_a.wavelength.values <= 4770)
    remapped = ds_b.muzarr.remap_mask_from(ds_a, mask_a, method="nearest")
    assert remapped.dims == ("wavelength",)
    assert remapped.any()

    windows = ds_b.muzarr.wavelength_mask_from_windows([(4760.0, 4770.0)])
    assert windows.sum() >= 1
