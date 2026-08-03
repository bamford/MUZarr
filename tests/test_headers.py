"""Tests for header exposure and the muzarr accessor."""

from __future__ import annotations

from pathlib import Path

import pytest
import xarray as xr
from astropy.io import fits

import muzarr
from muzarr.headers import dict_to_header, header_to_dict, merge_headers
from tests.fixtures.make_cube import write_muse_cube


def test_primary_and_data_headers(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path)
    assert ds.muzarr.primary_header["OBJECT"] == "TEST"
    assert ds.muzarr.primary_header["INSTRUME"] == "MUSE"
    assert ds.muzarr.primary_header["EXPTIME"] == 1200.0
    assert ds.muzarr.data_header["EXTNAME"] == "DATA" or "BUNIT" in ds.muzarr.data_header
    assert "erg" in str(ds.muzarr.data_header["BUNIT"])
    assert ds.muzarr.data_header["CTYPE3"] == "AWAV"


def test_merged_header_prefers_data_wcs(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path)
    header = ds.muzarr.header
    assert header["OBJECT"] == "TEST (DATA)" or header["INSTRUME"] == "MUSE"
    assert header["CRVAL3"] == 4750.0
    assert header["INSTRUME"] == "MUSE"
    assert ds.muzarr.get("EXPTIME") == 1200.0
    assert ds.muzarr.get("NOT_A_KEY", "fallback") == "fallback"


def test_stat_and_dq_headers(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path)
    assert ds.muzarr.stat_header is not None
    assert ds.muzarr.stat_header["HDUCLAS2"] == "ERROR"
    assert ds.muzarr.dq_header is not None
    assert ds.muzarr.dq_header["HDUCLAS2"] == "QUALITY"


def test_filename_and_summary(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path)
    assert Path(ds.muzarr.filename) == small_cube_path.resolve()
    text = ds.muzarr.summary()
    assert "MUZarr cube" in text
    assert "MUSE" in text
    assert "flux" in text


def test_wcs_accessor(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path)
    wcs = ds.muzarr.wcs
    assert wcs.naxis == 3
    assert wcs.wcs.ctype[2].startswith("AWAV")


def test_variable_attrs_from_extension_headers(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path)
    assert "BUNIT" in ds.flux.attrs
    assert ds.flux.attrs["CTYPE1"] == "RA---TAN"
    assert ds.variance.attrs["HDUCLAS2"] == "ERROR"


def test_dataset_attrs_expose_primary_cards(small_cube_path: Path) -> None:
    ds = muzarr.open_cube(small_cube_path)
    assert ds.attrs["INSTRUME"] == "MUSE"
    assert ds.attrs["TELESCOP"] == "ESO-VLT-U4"
    assert "_muzarr" in ds.attrs


def test_accessor_rejects_plain_dataset() -> None:
    ds = xr.Dataset({"a": ("x", [1, 2, 3])})
    # xarray wraps accessor AttributeError as RuntimeError.
    with pytest.raises(RuntimeError, match="error initializing 'muzarr' accessor"):
        _ = ds.muzarr.filename


def test_header_roundtrip_with_comment_history(tmp_path: Path) -> None:
    path = write_muse_cube(
        tmp_path / "comments.fits",
        shape=(8, 4, 5),
        primary_extra={"OBSERVER": "Tester"},
    )
    with fits.open(path, mode="update") as hdul:
        hdul[0].header["COMMENT"] = "first comment"
        hdul[0].header["COMMENT"] = "second comment"
        hdul[0].header["HISTORY"] = "processed by test"
        hdul.flush()

    ds = muzarr.open_cube(path)
    primary = ds.muzarr.primary_header
    assert primary["OBSERVER"] == "Tester"
    assert "COMMENT" in header_to_dict(primary)
    rebuilt = dict_to_header(header_to_dict(primary))
    assert rebuilt["OBSERVER"] == "Tester"


def test_merge_headers_order() -> None:
    a = fits.Header({"OBJECT": "primary", "EXPTIME": 1})
    b = fits.Header({"OBJECT": "data", "BUNIT": "adu"})
    merged = merge_headers(a, b)
    assert merged["OBJECT"] == "data"
    assert merged["EXPTIME"] == 1
    assert merged["BUNIT"] == "adu"
