"""Command-line interface for running the end-to-end night processing pipeline."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from astro_processor.config import load_config
from astro_processor.pipeline import format_night_summary_table, run_night_pipeline


def _parse_sessions_arg(raw: str | None) -> list[str] | None:
    if raw is None or not raw.strip():
        return None
    items = [tok.strip() for tok in raw.split(",") if tok.strip()]
    return items or None


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for ``astro-processor``."""
    parser = argparse.ArgumentParser(
        prog="astro-processor",
        description=(
            "Run the end-to-end astronomical night processing pipeline "
            "(calibration, source detection, WCS solving, multi-frame tracking, "
            "catalog O-C matching, and preview generation)."
        ),
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        dest="input_dir",
        help="Path to a single night directory (e.g. data/raw/2026_0703).",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        dest="output_dir",
        help="Output directory (default: data/outputs/<night_name>).",
    )
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        dest="config_path",
        help="Optional path to config.yaml.",
    )
    parser.add_argument(
        "--catalog",
        default=None,
        dest="catalog_path",
        help="Optional Mode 1 ephemeris or Mode 2 TKS_Conj .xlsx catalog path.",
    )
    parser.add_argument(
        "--sessions",
        default=None,
        help="Comma-separated list of session subdirectories to process (e.g. T6A,T4B).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Process only the first N chronological frames per session.",
    )
    parser.add_argument(
        "--no-flat",
        action="store_true",
        default=False,
        help="Skip flat-field correction during calibration.",
    )
    parser.add_argument(
        "--no-calibration",
        action="store_true",
        default=False,
        help="Skip CCD Bias/Dark/Flat calibration entirely and use raw frames.",
    )
    parser.add_argument(
        "--save-calibrated",
        action="store_true",
        default=False,
        help="Write calibrated *_cal.fit files to disk (default: in-memory only).",
    )
    parser.add_argument(
        "--preview-count",
        type=int,
        default=3,
        help="Number of per-frame PNG previews to render per session (0 disables previews; default: 3).",
    )
    parser.add_argument(
        "--force-wcs",
        action="store_true",
        default=False,
        help="Force fresh local WCS solving even when FITS headers already contain a WCS.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning exit code 0 on success."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be a positive integer.")
    if args.preview_count < 0:
        parser.error("--preview-count must be >= 0.")

    app_config = load_config(config_path=args.config_path)
    selected_sessions = _parse_sessions_arg(args.sessions)

    result = run_night_pipeline(
        args.input_dir,
        output_dir=args.output_dir,
        app_config=app_config,
        catalog_path=args.catalog_path,
        sessions=selected_sessions,
        max_frames=args.max_frames,
        use_flat=not args.no_flat,
        use_calibration=not args.no_calibration,
        save_calibrated=args.save_calibrated,
        preview_count=args.preview_count,
        force_wcs=args.force_wcs,
        emit_warnings=False,
    )

    print(format_night_summary_table(result))
    if result.warnings:
        print(f"\nWarnings ({len(result.warnings)}):")
        for msg in result.warnings[:10]:
            print(f"  - {msg}")
        if len(result.warnings) > 10:
            print(f"  ... and {len(result.warnings) - 10} more (see {result.summary_json_path})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
