"""Tests for spectral chunking of virtualized MUSE cubes."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

import muzarr
from muzarr.chunking import auto_wavelength_chunk_size, resolve_wavelength_chunks
from tests.fixtures.make_cube import write_muse_cube


def test_auto_wavelength_chunk_size_scales_with_plane() -> None:
    # Large spatial plane -> fewer wavelength planes per chunk.
    small_plane = auto_wavelength_chunk_size((4000, 10, 10), itemsize=4)
    large_plane = auto_wavelength_chunk_size((4000, 300, 300), itemsize=4)
    assert small_plane > large_plane
    assert 16 <= large_plane <= 256
    assert small_plane <= 256


def test_resolve_wavelength_chunks_variants() -> None:
    shape = (400, 40, 40)
    assert resolve_wavelength_chunks(None, shape=shape) is None
    assert resolve_wavelength_chunks(32, shape=shape) == 32
    assert resolve_wavelength_chunks({"wavelength": 48}, shape=shape) == 48
    assert resolve_wavelength_chunks({"z": 24}, shape=shape) == 24
    assert resolve_wavelength_chunks("auto", shape=shape) == auto_wavelength_chunk_size(shape)


def test_open_cube_auto_chunks_are_spectral(tmp_path: Path) -> None:
    path = write_muse_cube(tmp_path / "cube.fits", shape=(100, 20, 25), seed=1)
    ds = muzarr.open_cube(path, chunks="auto")
    assert ds.flux.chunks is not None
    # More than one spectral chunk for this shape under auto settings.
    assert len(ds.flux.chunks[0]) > 1
    assert all(c <= 100 for c in ds.flux.chunks[0])
    # Full spatial planes in each chunk.
    assert ds.flux.chunks[1] == (20,)
    assert ds.flux.chunks[2] == (25,)


def test_open_cube_explicit_wavelength_chunks(tmp_path: Path) -> None:
    path = write_muse_cube(tmp_path / "cube.fits", shape=(100, 16, 18), seed=2)
    ds = muzarr.open_cube(path, chunks={"wavelength": 25})
    assert ds.flux.chunks[0] == (25, 25, 25, 25)
    assert ds.attrs["_muzarr"]["wavelength_chunks"] == 25


def test_chunk_size_snaps_to_divisor(tmp_path: Path) -> None:
    path = write_muse_cube(tmp_path / "cube.fits", shape=(100, 16, 18), seed=2)
    ds = muzarr.open_cube(path, chunks={"wavelength": 30})
    # 30 does not divide 100; snap down to 25.
    assert ds.flux.chunks[0] == (25, 25, 25, 25)
    assert ds.attrs["_muzarr"]["wavelength_chunks"] == 25


def test_chunked_values_match_fits(tmp_path: Path) -> None:
    path = write_muse_cube(tmp_path / "cube.fits", shape=(80, 12, 14), seed=3)
    ds = muzarr.open_cube(path, chunks=20, load=True)
    with fits.open(path) as hdul:
        expected = hdul["DATA"].data
    np.testing.assert_allclose(ds.flux.values, expected, equal_nan=True)


def test_single_chunk_layout_when_chunks_none(tmp_path: Path) -> None:
    path = write_muse_cube(tmp_path / "cube.fits", shape=(60, 10, 10), seed=4)
    ds = muzarr.open_cube(path, chunks=None)
    assert ds.flux.chunks is None or ds.flux.chunks[0] == (60,)


def test_virtual_cube_is_chunked(tmp_path: Path) -> None:
    path = write_muse_cube(tmp_path / "cube.fits", shape=(90, 10, 10), seed=5)
    ds = muzarr.open_virtual_cube(path, chunks=30)
    marr = ds.flux.data
    assert marr.metadata.chunk_grid.chunk_shape[0] == 30
    assert len(marr.manifest.dict()) == 3


def test_narrowband_uses_subset_of_partitions(tmp_path: Path) -> None:
    path = write_muse_cube(tmp_path / "cube.fits", shape=(100, 20, 20), seed=6)
    ds = muzarr.open_cube(path, chunks=25)
    band = ds.flux.isel(wavelength=slice(25, 50))
    assert band.data.npartitions == 1
    # Values still correct against FITS.
    with fits.open(path) as hdul:
        expected = hdul["DATA"].data[25:50].mean()
    assert float(band.mean().compute()) == pytest.approx(float(expected), rel=1e-5, abs=1e-5)
