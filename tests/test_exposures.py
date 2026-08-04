"""Tests for multi-exposure discovery and header peeking."""

from __future__ import annotations

from pathlib import Path

import pytest
from astropy.io import fits

import muzarr
from tests.fixtures.make_cube import write_muse_cube


def _write_named_cube(path: Path, *, object_name: str, exptime: float, seed: int) -> Path:
    path = write_muse_cube(
        path,
        shape=(20, 8, 9),
        seed=seed,
        include_dq=True,
        primary_extra={
            "OBJECT": object_name,
            "EXPTIME": exptime,
            "AIRMASS": 1.2 + 0.1 * seed,
            "SEEING": 0.8,
            "DATE-OBS": f"2020-01-0{seed}T00:00:00.000",
        },
    )
    return path


def test_peek_header_no_arrays(tmp_path: Path) -> None:
    path = _write_named_cube(tmp_path / "DATACUBE_A.fits", object_name="SRC", exptime=600, seed=1)
    info = muzarr.peek_header(path)
    assert info["OBJECT"] == "SRC"
    assert info["EXPTIME"] == 600
    assert info["NAXIS3"] == 20
    assert info["filename"].endswith("DATACUBE_A.fits")


def test_discover_and_open_exposures(tmp_path: Path) -> None:
    _write_named_cube(tmp_path / "DATACUBE_01.fits", object_name="A", exptime=100, seed=1)
    _write_named_cube(tmp_path / "DATACUBE_02.fits", object_name="B", exptime=200, seed=2)
    (tmp_path / "notes.txt").write_text("ignore")

    paths = muzarr.discover_cubes(tmp_path)
    assert len(paths) == 2

    with muzarr.open_exposures(tmp_path, chunks=5) as cat:
        assert len(cat) == 2
        summary = cat.summary()
        assert {row["OBJECT"] for row in summary} == {"A", "B"}
        ds0 = cat[0]
        assert "flux" in ds0
        white = ds0.muzarr.mean_image()
        assert white.shape == (8, 9)
        # Cached open returns same object.
        assert cat.open(0) is ds0
    # After close, cache cleared.
    assert cat._open == {}


def test_open_exposures_glob(tmp_path: Path) -> None:
    _write_named_cube(tmp_path / "DATACUBE_x.fits", object_name="X", exptime=1, seed=1)
    cat = muzarr.open_exposures(str(tmp_path / "DATA*.fits"))
    assert len(cat) == 1
    cat.close()


def test_open_exposures_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        muzarr.open_exposures(tmp_path)
