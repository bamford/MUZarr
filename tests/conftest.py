"""Shared pytest fixtures for MUZarr tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from tests.fixtures.make_cube import write_muse_cube

# Small cube for correctness tests.
SMALL_SHAPE = (40, 16, 18)
# Larger cube for benchmarks (still modest for CI).
BENCH_SHAPE = (400, 40, 40)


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
    path = tmp_path_factory.mktemp("bench") / "bench_cube.fits"
    return write_muse_cube(path, shape=BENCH_SHAPE, include_dq=False, seed=42)
