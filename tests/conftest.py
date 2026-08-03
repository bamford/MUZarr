"""Shared pytest fixtures for MUZarr tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from tests.fixtures.make_cube import REALISTIC_MUSE_SHAPE, write_muse_cube

# Small cube for correctness tests.
SMALL_SHAPE = (40, 16, 18)

# Realistic reduced MUSE cube for benchmarks (wavelength, y, x).
BENCH_SHAPE = REALISTIC_MUSE_SHAPE


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "benchmark: realistic-scale MUZarr vs MPDAF benchmarks (large FITS cube)",
    )


@pytest.fixture
def small_cube_path(tmp_path: Path) -> Path:
    return write_muse_cube(tmp_path / "small_cube.fits", shape=SMALL_SHAPE, include_dq=True)


@pytest.fixture
def small_cube_no_stat_path(tmp_path: Path) -> Path:
    return write_muse_cube(
        tmp_path / "small_cube_data_only.fits",
        shape=SMALL_SHAPE,
        include_stat=False,
        include_dq=False,
    )


@pytest.fixture(scope="module")
def bench_cube_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create a realistic-scale synthetic MUSE cube for benchmarks.

    Override with ``MUZARR_BENCH_SHAPE=nz,ny,nx`` for smaller local runs.
    """
    shape = BENCH_SHAPE
    env = os.environ.get("MUZARR_BENCH_SHAPE")
    if env:
        parts = tuple(int(p) for p in env.split(","))
        if len(parts) != 3:
            raise ValueError("MUZARR_BENCH_SHAPE must be 'nz,ny,nx'")
        shape = parts  # type: ignore[assignment]

    path = tmp_path_factory.mktemp("bench") / "bench_cube.fits"
    return write_muse_cube(path, shape=shape, include_dq=False, seed=42)
