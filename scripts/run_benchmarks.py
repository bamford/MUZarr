#!/usr/bin/env python3
"""Run MUZarr vs MPDAF benchmarks and write JSON/Markdown reports.

Defaults to a typical reduced MUSE cube shape (3682, 308, 315).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.fixtures.make_cube import REALISTIC_MUSE_SHAPE, write_muse_cube
from tests.test_benchmarks import _report_to_markdown, run_comparison_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape",
        nargs=3,
        type=int,
        default=list(REALISTIC_MUSE_SHAPE),
        metavar=("NZ", "NY", "NX"),
        help=(
            "Cube shape (wavelength, y, x). "
            f"Default: {REALISTIC_MUSE_SHAPE[0]} {REALISTIC_MUSE_SHAPE[1]} "
            f"{REALISTIC_MUSE_SHAPE[2]} (typical MUSE)"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("benchmark_results"),
        help="Directory for JSON/Markdown reports",
    )
    parser.add_argument(
        "--cube",
        type=Path,
        default=None,
        help="Existing FITS cube (synthetic cube is created if omitted)",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.cube is None:
        cube_path = args.output_dir / "bench_cube.fits"
        print(
            f"Writing synthetic MUSE cube {tuple(args.shape)} -> {cube_path}",
            flush=True,
        )
        write_muse_cube(cube_path, shape=tuple(args.shape), seed=42)
        print(
            f"Wrote {cube_path.stat().st_size / (1024**3):.2f} GiB",
            flush=True,
        )
    else:
        cube_path = args.cube

    print("Running MUZarr vs MPDAF comparison...", flush=True)
    report = run_comparison_report(cube_path)
    json_path = args.output_dir / "muzarr_vs_mpdaf_benchmarks.json"
    md_path = args.output_dir / "muzarr_vs_mpdaf_benchmarks.md"
    json_path.write_text(json.dumps(report, indent=2))
    md_path.write_text(_report_to_markdown(report))
    print(md_path.read_text())
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
