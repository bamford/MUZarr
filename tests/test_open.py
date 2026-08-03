"""Tests for opening MUSE cubes with MUZarr."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from astropy.io import fits

import muzarr
from tests.fixtures.make_cube import make_muse_cube_arrays, write_muse_cube


def test_open_cube_basic(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path)

    assert isinstance(ds, xr.Dataset)
    assert set(ds.data_vars) == {"flux", "variance", "dq"}
    assert ds.flux.dims == ("wavelength", "y", "x")
    assert ds.sizes["wavelength"] == 40
    assert ds.sizes["y"] == 16
    assert ds.sizes["x"] == 18
    assert "wavelength" in ds.coords
    assert float(ds.wavelength[0]) == pytest.approx(4750.0)
    assert float(ds.wavelength[1] - ds.wavelength[0]) == pytest.approx(1.25)
    assert ds.wavelength.attrs["units"] == "Angstrom"


def test_open_cube_values_match_fits(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path, load=True)
    with fits.open(small_cube_path) as hdul:
        expected_flux = hdul["DATA"].data
        expected_var = hdul["STAT"].data
        expected_dq = hdul["DQ"].data

    np.testing.assert_allclose(ds.flux.values, expected_flux, equal_nan=True)
    np.testing.assert_allclose(ds.variance.values, expected_var, equal_nan=True)
    np.testing.assert_array_equal(ds.dq.values, expected_dq)


def test_open_cube_matches_mpdaf(small_cube_path: Path) -> None:
    mpdaf = pytest.importorskip("mpdaf")
    from mpdaf.obj import Cube

    ds = muzarr.open_cube(small_cube_path, load=True)
    cube = Cube(str(small_cube_path))

    assert ds.flux.shape == cube.shape
    np.testing.assert_allclose(ds.flux.values, cube.data.data, equal_nan=True)
    np.testing.assert_allclose(ds.variance.values, cube.var.data, equal_nan=True)
    assert float(ds.wavelength[0]) == pytest.approx(cube.wave.coord(0))
    assert float(ds.wavelength[-1]) == pytest.approx(cube.wave.coord(cube.shape[0] - 1))


def test_open_without_renaming(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path, rename_vars=False, load=True)
    assert set(ds.data_vars) == {"DATA", "STAT", "DQ"}
    assert "DATA" in ds.muzarr.variable_map.values() or "DATA" in ds


def test_open_data_only(small_cube_no_stat_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_no_stat_path, load=True)
    assert list(ds.data_vars) == ["flux"]
    assert ds.muzarr.stat_header is None


def test_open_selected_extensions(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path, extensions=["DATA"], load=True)
    assert list(ds.data_vars) == ["flux"]


def test_open_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        muzarr.open_cube(tmp_path / "missing.fits")


def test_open_lazy_by_default(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path)
    # Prefer Dask-chunked arrays when dask is installed.
    assert ds.flux.chunks is not None or not ds.flux._in_memory
    white = ds.flux.sum(dim="wavelength")
    assert white.shape == (ds.sizes["y"], ds.sizes["x"])
    assert np.isfinite(white.values).any()


def test_open_virtual_cube(small_cube_path: Path) -> None:
    ds = muzarr.open_virtual_cube(small_cube_path)
    assert "flux" in ds
    assert ds.flux.dims == ("wavelength", "y", "x")
    # ManifestArray-backed virtual dataset still exposes shape/dtype.
    assert ds.flux.shape == (40, 16, 18)


def test_drop_variables(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path, drop_variables=["dq", "variance"], load=True)
    assert list(ds.data_vars) == ["flux"]


def test_custom_shape_roundtrip(tmp_path: Path) -> None:
    shape = (12, 7, 9)
    path = write_muse_cube(tmp_path / "custom.fits", shape=shape, seed=7)
    flux, variance, _ = make_muse_cube_arrays(shape, seed=7)
    ds = muzarr.open_cube(path, load=True)
    np.testing.assert_allclose(ds.flux.values, flux, equal_nan=True)
    np.testing.assert_allclose(ds.variance.values, variance, equal_nan=True)
