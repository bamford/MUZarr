"""Benchmarks comparing MUZarr and MPDAF time and memory usage.

These tests exercise simple, common datacube operations:

* open
* white-light image (spectral sum)
* mean spectrum (spatial mean)
* subcube extraction
* single-spaxel spectrum

Timing uses ``pytest-benchmark`` when available. Memory is measured as the
process RSS delta via :mod:`psutil` (capturing NumPy/C allocations that
``tracemalloc`` misses).

Note: kerchunk/VirtualiZarr expose each FITS image extension as a single
chunk, so partial reads may still touch the full extension payload. The
benchmarks therefore emphasize workflow cost (open + xarray ops vs MPDAF
object construction + ops), not idealized chunked cloud reads.
"""

from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import psutil
import pytest

import muzarr

mpdaf = pytest.importorskip("mpdaf")
from mpdaf.obj import Cube  # noqa: E402

pytestmark = pytest.mark.benchmark


@dataclass
class BenchResult:
    library: str
    operation: str
    seconds: float
    rss_delta_mib: float
    result_size_bytes: int = 0


def _rss_mib() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _measure(fn: Callable[[], Any], *, materialize: bool = True) -> tuple[Any, float, float]:
    """Return ``(result, elapsed_seconds, rss_delta_mib)`` for ``fn``."""
    gc.collect()
    baseline = _rss_mib()
    start = time.perf_counter()
    result = fn()
    if materialize:
        result = _materialize(result)
    elapsed = time.perf_counter() - start
    # Sample RSS after materialization; use a short pause-free second sample.
    gc.collect()
    delta = max(0.0, _rss_mib() - baseline)
    return result, elapsed, delta


def _materialize(result: Any) -> Any:
    if isinstance(result, tuple):
        return tuple(_materialize(item) for item in result)
    # Avoid Dataset.compute(), which materializes every variable.
    if hasattr(result, "data_vars"):
        for name in result.data_vars:
            _ = np.asarray(result[name].values)
        return result
    if hasattr(result, "compute") and callable(result.compute):
        result = result.compute()
    if hasattr(result, "values"):
        _ = np.asarray(result.values)
        return result
    if hasattr(result, "data"):
        _ = np.asarray(result.data)
    return result


def _nbytes(result: Any) -> int:
    if hasattr(result, "nbytes"):
        return int(result.nbytes)
    if hasattr(result, "data") and hasattr(result.data, "nbytes"):
        return int(np.asarray(result.data).nbytes)
    if hasattr(result, "values"):
        return int(np.asarray(result.values).nbytes)
    return 0


@pytest.fixture(scope="module")
def cube_path(bench_cube_path: Path) -> Path:
    return bench_cube_path


def test_benchmark_open(cube_path: Path, benchmark: Any) -> None:
    def muzarr_open() -> Any:
        return muzarr.open_cube(cube_path)

    def mpdaf_open() -> Any:
        return Cube(str(cube_path))

    mz_ds, mz_t, mz_mem = _measure(muzarr_open, materialize=False)
    mp_cube, mp_t, mp_mem = _measure(mpdaf_open, materialize=False)
    assert mz_ds.flux.shape == mp_cube.shape

    benchmark.pedantic(muzarr_open, iterations=1, rounds=5)
    _publish_results(
        "open",
        [
            BenchResult("muzarr", "open", mz_t, mz_mem),
            BenchResult("mpdaf", "open", mp_t, mp_mem),
        ],
    )


def test_benchmark_white_light(cube_path: Path, benchmark: Any) -> None:
    ds = muzarr.open_cube(cube_path)
    cube = Cube(str(cube_path))

    def muzarr_op() -> Any:
        return ds.flux.sum(dim="wavelength", skipna=True)

    def mpdaf_op() -> Any:
        return cube.sum(axis=0)

    mz_res, mz_t, mz_mem = _measure(muzarr_op)
    mp_res, mp_t, mp_mem = _measure(mpdaf_op)
    np.testing.assert_allclose(
        np.asarray(mz_res.values),
        np.asarray(mp_res.data.data),
        equal_nan=True,
        rtol=1e-5,
        atol=1e-4,
    )
    benchmark.pedantic(lambda: _materialize(muzarr_op()), iterations=1, rounds=5)
    _publish_results(
        "white_light",
        [
            BenchResult("muzarr", "white_light", mz_t, mz_mem, _nbytes(mz_res)),
            BenchResult("mpdaf", "white_light", mp_t, mp_mem, _nbytes(mp_res)),
        ],
    )


def test_benchmark_mean_spectrum(cube_path: Path, benchmark: Any) -> None:
    ds = muzarr.open_cube(cube_path)
    cube = Cube(str(cube_path))

    def muzarr_op() -> Any:
        return ds.flux.mean(dim=("y", "x"), skipna=True)

    def mpdaf_op() -> Any:
        return cube.mean(axis=(1, 2))

    mz_res, mz_t, mz_mem = _measure(muzarr_op)
    mp_res, mp_t, mp_mem = _measure(mpdaf_op)
    np.testing.assert_allclose(
        np.asarray(mz_res.values),
        np.asarray(mp_res.data.data),
        equal_nan=True,
        rtol=1e-5,
        atol=1e-4,
    )
    benchmark.pedantic(lambda: _materialize(muzarr_op()), iterations=1, rounds=5)
    _publish_results(
        "mean_spectrum",
        [
            BenchResult("muzarr", "mean_spectrum", mz_t, mz_mem, _nbytes(mz_res)),
            BenchResult("mpdaf", "mean_spectrum", mp_t, mp_mem, _nbytes(mp_res)),
        ],
    )


def test_benchmark_subcube(cube_path: Path, benchmark: Any) -> None:
    ds = muzarr.open_cube(cube_path)
    cube = Cube(str(cube_path))

    def muzarr_op() -> Any:
        return ds.flux.isel(wavelength=slice(50, 150), y=slice(5, 25), x=slice(5, 25))

    def mpdaf_op() -> Any:
        return cube[50:150, 5:25, 5:25]

    mz_res, mz_t, mz_mem = _measure(muzarr_op)
    mp_res, mp_t, mp_mem = _measure(mpdaf_op)
    np.testing.assert_allclose(
        np.asarray(mz_res.values),
        np.asarray(mp_res.data.data),
        equal_nan=True,
    )
    benchmark.pedantic(lambda: _materialize(muzarr_op()), iterations=1, rounds=5)
    _publish_results(
        "subcube",
        [
            BenchResult("muzarr", "subcube", mz_t, mz_mem, _nbytes(mz_res)),
            BenchResult("mpdaf", "subcube", mp_t, mp_mem, _nbytes(mp_res)),
        ],
    )


def test_benchmark_spaxel_spectrum(cube_path: Path, benchmark: Any) -> None:
    ds = muzarr.open_cube(cube_path)
    cube = Cube(str(cube_path))
    y = ds.sizes["y"] // 2
    x = ds.sizes["x"] // 2

    def muzarr_op() -> Any:
        return ds.flux.isel(y=y, x=x)

    def mpdaf_op() -> Any:
        return cube[:, y, x]

    mz_res, mz_t, mz_mem = _measure(muzarr_op)
    mp_res, mp_t, mp_mem = _measure(mpdaf_op)
    np.testing.assert_allclose(
        np.asarray(mz_res.values),
        np.asarray(mp_res.data.data),
        equal_nan=True,
    )
    benchmark.pedantic(lambda: _materialize(muzarr_op()), iterations=1, rounds=5)
    _publish_results(
        "spaxel_spectrum",
        [
            BenchResult("muzarr", "spaxel_spectrum", mz_t, mz_mem, _nbytes(mz_res)),
            BenchResult("mpdaf", "spaxel_spectrum", mp_t, mp_mem, _nbytes(mp_res)),
        ],
    )


def test_benchmark_report(cube_path: Path, tmp_path: Path) -> None:
    """Run a compact side-by-side report for README / CI artifacts."""
    report = run_comparison_report(cube_path)
    out = tmp_path / "muzarr_vs_mpdaf.json"
    out.write_text(json.dumps(report, indent=2))
    assert out.stat().st_size > 0
    assert "operations" in report
    assert set(report["operations"]) >= {
        "open",
        "white_light",
        "mean_spectrum",
        "subcube",
        "spaxel_spectrum",
    }
    artifacts = Path("/opt/cursor/artifacts")
    if artifacts.is_dir():
        target = artifacts / "muzarr_vs_mpdaf_benchmarks.json"
        target.write_text(json.dumps(report, indent=2))
        markdown = artifacts / "muzarr_vs_mpdaf_benchmarks.md"
        markdown.write_text(_report_to_markdown(report))


_RESULTS: dict[str, list[BenchResult]] = {}


def _publish_results(operation: str, results: list[BenchResult]) -> None:
    _RESULTS[operation] = results
    for item in results:
        print(
            f"[bench] {item.library:6s} {item.operation:16s} "
            f"time={item.seconds*1e3:8.2f} ms  "
            f"rss_delta={item.rss_delta_mib:8.2f} MiB"
        )


def run_comparison_report(cube_path: Path) -> dict[str, Any]:
    """Execute all comparison operations and return a structured report."""
    operations: dict[str, list[dict[str, Any]]] = {}

    mz_ds, mz_t, mz_mem = _measure(lambda: muzarr.open_cube(cube_path), materialize=False)
    mp_cube, mp_t, mp_mem = _measure(lambda: Cube(str(cube_path)), materialize=False)
    operations["open"] = [
        asdict(BenchResult("muzarr", "open", mz_t, mz_mem)),
        asdict(BenchResult("mpdaf", "open", mp_t, mp_mem)),
    ]

    specs: list[tuple[str, Callable[[], Any], Callable[[], Any]]] = [
        (
            "white_light",
            lambda: mz_ds.flux.sum(dim="wavelength", skipna=True),
            lambda: mp_cube.sum(axis=0),
        ),
        (
            "mean_spectrum",
            lambda: mz_ds.flux.mean(dim=("y", "x"), skipna=True),
            lambda: mp_cube.mean(axis=(1, 2)),
        ),
        (
            "subcube",
            lambda: mz_ds.flux.isel(wavelength=slice(50, 150), y=slice(5, 25), x=slice(5, 25)),
            lambda: mp_cube[50:150, 5:25, 5:25],
        ),
        (
            "spaxel_spectrum",
            lambda: mz_ds.flux.isel(y=mz_ds.sizes["y"] // 2, x=mz_ds.sizes["x"] // 2),
            lambda: mp_cube[:, mz_ds.sizes["y"] // 2, mz_ds.sizes["x"] // 2],
        ),
    ]

    for name, mz_fn, mp_fn in specs:
        mz_res, mz_t, mz_mem = _measure(mz_fn)
        mp_res, mp_t, mp_mem = _measure(mp_fn)
        operations[name] = [
            asdict(BenchResult("muzarr", name, mz_t, mz_mem, _nbytes(mz_res))),
            asdict(BenchResult("mpdaf", name, mp_t, mp_mem, _nbytes(mp_res))),
        ]

    file_size = cube_path.stat().st_size
    return {
        "cube": {
            "path": str(cube_path),
            "shape": list(mz_ds.flux.shape),
            "file_size_mib": file_size / (1024 * 1024),
            "dtype": str(mz_ds.flux.dtype),
        },
        "operations": operations,
        "notes": (
            "RSS deltas are process-level and include allocator overhead. "
            "FITS extensions are virtualized as one chunk each."
        ),
    }


def _report_to_markdown(report: dict[str, Any]) -> str:
    cube = report["cube"]
    lines = [
        "# MUZarr vs MPDAF benchmarks",
        "",
        f"Cube shape: `{cube['shape']}` ({cube['dtype']}), "
        f"file size: {cube['file_size_mib']:.2f} MiB",
        "",
        "| Operation | Library | Time (ms) | RSS delta (MiB) |",
        "|---|---|---:|---:|",
    ]
    for operation, rows in report["operations"].items():
        for row in rows:
            mem_key = "rss_delta_mib" if "rss_delta_mib" in row else "peak_memory_mib"
            lines.append(
                f"| {operation} | {row['library']} | {row['seconds']*1e3:.2f} | "
                f"{row[mem_key]:.2f} |"
            )
    lines.append("")
    if "notes" in report:
        lines.append(f"Notes: {report['notes']}")
        lines.append("")
    return "\n".join(lines)
