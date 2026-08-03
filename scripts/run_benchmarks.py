#!/usr/bin/env python3
"""Run MUZarr vs MPDAF benchmarks and write JSON/Markdown reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.fixtures.make_cube import write_muse_cube
from tests.test_benchmarks import _report_to_markdown, run_comparison_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shape",
        nargs=3,
        type=int,
        default=(400, 40, 40),
        metavar=("NZ", "NY", "NX"),
        help="Cube shape (wavelength, y, x)",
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
        write_muse_cube(cube_path, shape=tuple(args.shape), seed=42)
    else:
        cube_path = args.cube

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
