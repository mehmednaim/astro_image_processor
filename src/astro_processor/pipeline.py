"""End-to-end night processing pipeline combining calibration, detection, WCS, tracking, and catalog matching."""

from __future__ import annotations

import csv
import json
import time
import warnings as py_warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import astropy.units as u
import ccdproc
import numpy as np
from astropy.nddata import CCDData

from astro_processor.calibration import (
    CalibrationFrameInfo,
    CalibrationResult,
    _night_key,
    _sanitize_token,
    _select_nearest_night_group,
    _sensor_compatible,
    _write_ccd_fits,
    build_master_bias,
    build_master_dark,
    build_master_flat,
    classify_calibration_frame,
)
from astro_processor.catalog_matcher import (
    LoadedCatalog,
    TrackPrediction,
    load_catalog,
    match_tracks_to_catalog,
    resolve_observer_location,
)
from astro_processor.config import AppConfig, CalibrationConfig, load_config
from astro_processor.detector import detect_sources
from astro_processor.fits_io import (
    DEFAULT_FITS_EXTENSIONS,
    FitsImage,
    FitsMetadata,
    _matches_extensions,
    load_fits_image,
    read_fits_metadata,
)
from astro_processor.preview import save_detection_preview, save_tracking_preview
from astro_processor.tracker import (
    FrameTrackingInput,
    MultiFrameTrackingResult,
    Track,
    save_tracks_csv,
    save_tracks_json,
    track_frames,
)
from astro_processor.wcs_solver import (
    WcsSolveResult,
    apply_wcs_to_detections,
    solve_wcs,
)

_CALIBRATION_DIR_NAMES: frozenset[str] = frozenset(
    {
        "dfb",
        "bdf",
        "cal",
        "calib",
        "calibration",
        "bias",
        "biases",
        "dark",
        "darks",
        "flat",
        "flats",
    }
)

_CAL_FRAME_TYPES: frozenset[str] = frozenset({"bias", "dark", "flat"})

FRAME_SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "frame",
    "date_obs",
    "jd_mid",
    "exptime_s",
    "calstat",
    "calibrated",
    "tracking_mode",
    "raw_sources",
    "targets",
    "stars",
    "wcs_solved",
    "wcs_method",
    "wcs_matched_stars",
    "wcs_rms_arcsec",
    "center_ra_deg",
    "center_dec_deg",
    "pixel_scale_arcsec",
    "warning_count",
)

TRACK_SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "session",
    "track_id",
    "num_points",
    "kinematic_class",
    "ra_rate_arcsec_s",
    "dec_rate_arcsec_s",
    "raw_ra_coord_rate_arcsec_s",
    "earth_fixed_drift_arcsec_s",
    "gap_count",
    "max_consecutive_missed",
    "matched_object",
    "matched_norad_id",
    "match_mode",
    "match_quality",
    "o_c_rms_arcsec",
    "quality_flags",
)

MATCH_SUMMARY_CSV_COLUMNS: tuple[str, ...] = (
    "session",
    "track_id",
    "matched_object",
    "matched_norad_id",
    "kinematic_class",
    "num_points",
    "match_mode",
    "match_quality",
    "o_c_rms_arcsec",
    "mean_o_c_ra_arcsec",
    "mean_o_c_dec_arcsec",
    "max_o_c_sep_arcsec",
    "quality_flags",
)


@dataclass(frozen=True)
class NightLayout:
    """Auto-discovered calibration directories and science observation sessions for one night."""

    night_dir: Path
    night_name: str
    calibration_dirs: tuple[Path, ...]
    calibration_frames: tuple[CalibrationFrameInfo, ...]
    sessions: dict[str, tuple[Path, ...]]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class FramePipelineSummary:
    """Compact per-frame detection and WCS summary stored in session reports."""

    frame: str
    date_obs: str | None
    jd_mid: float | None
    exptime_s: float | None
    calstat: str
    calibrated: bool
    tracking_mode: str
    raw_sources: int
    targets: int
    stars: int
    wcs_solved: bool
    wcs_method: str
    wcs_matched_stars: int | None
    wcs_rms_arcsec: float | None
    center_ra_deg: float | None
    center_dec_deg: float | None
    pixel_scale_arcsec: float | None
    warnings: tuple[str, ...]

    def to_record(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "date_obs": self.date_obs,
            "jd_mid": self.jd_mid,
            "exptime_s": self.exptime_s,
            "calstat": self.calstat,
            "calibrated": self.calibrated,
            "tracking_mode": self.tracking_mode,
            "raw_sources": self.raw_sources,
            "targets": self.targets,
            "stars": self.stars,
            "wcs_solved": self.wcs_solved,
            "wcs_method": self.wcs_method,
            "wcs_matched_stars": self.wcs_matched_stars,
            "wcs_rms_arcsec": (
                round(self.wcs_rms_arcsec, 4) if self.wcs_rms_arcsec is not None else None
            ),
            "center_ra_deg": (
                round(self.center_ra_deg, 6) if self.center_ra_deg is not None else None
            ),
            "center_dec_deg": (
                round(self.center_dec_deg, 6) if self.center_dec_deg is not None else None
            ),
            "pixel_scale_arcsec": (
                round(self.pixel_scale_arcsec, 4)
                if self.pixel_scale_arcsec is not None
                else None
            ),
            "warning_count": len(self.warnings),
        }


@dataclass(frozen=True)
class SessionPipelineResult:
    """End-to-end processing summary and output paths for one observation session."""

    session_name: str
    output_dir: Path
    total_frames: int
    calibrated_frames: int
    wcs_solved_frames: int
    wcs_solve_rate: float
    median_wcs_rms_arcsec: float | None
    total_tracks: int
    geo_tracks: int
    non_geo_tracks: int
    unknown_tracks: int
    matched_tracks: int
    matched_satellites: tuple[str, ...]
    median_oc_rms_arcsec: float | None
    frame_summaries: tuple[FramePipelineSummary, ...]
    tracking_result: MultiFrameTrackingResult
    predictions: dict[str, TrackPrediction]
    output_files: dict[str, str]
    preview_paths: tuple[Path, ...]
    elapsed_s: float
    warnings: tuple[str, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "session": self.session_name,
            "output_dir": str(self.output_dir),
            "total_frames": self.total_frames,
            "calibrated_frames": self.calibrated_frames,
            "wcs_solved_frames": self.wcs_solved_frames,
            "wcs_solve_rate": round(self.wcs_solve_rate, 4),
            "median_wcs_rms_arcsec": (
                round(self.median_wcs_rms_arcsec, 4)
                if self.median_wcs_rms_arcsec is not None
                else None
            ),
            "tracks": {
                "total": self.total_tracks,
                "geo": self.geo_tracks,
                "non_geo": self.non_geo_tracks,
                "unknown": self.unknown_tracks,
            },
            "catalog_matches": {
                "matched_tracks": self.matched_tracks,
                "matched_satellites": list(self.matched_satellites),
                "median_oc_rms_arcsec": (
                    round(self.median_oc_rms_arcsec, 4)
                    if self.median_oc_rms_arcsec is not None
                    else None
                ),
                "details": [
                    {
                        "track_id": t.track_id,
                        "matched_object": t.matched_object,
                        "matched_norad_id": t.matched_norad_id,
                        "kinematic_class": t.kinematic_class,
                        "match_mode": t.match_mode,
                        "match_quality": t.match_quality,
                        "o_c_rms_arcsec": (
                            round(t.o_c_rms_arcsec, 4)
                            if t.o_c_rms_arcsec is not None
                            else None
                        ),
                    }
                    for t in self.tracking_result.tracks
                    if t.matched_object is not None
                ],
            },
            "output_files": dict(self.output_files),
            "preview_files": [str(p) for p in self.preview_paths],
            "elapsed_s": round(self.elapsed_s, 3),
            "warnings": list(self.warnings),
            "frames": [fs.to_record() for fs in self.frame_summaries],
        }


@dataclass(frozen=True)
class NightPipelineResult:
    """Aggregate night processing result spanning calibration and all selected sessions."""

    night_name: str
    night_dir: Path
    output_dir: Path
    catalog_path: Path | None
    catalog_mode: str | None
    calibration_dirs: tuple[Path, ...]
    calibration_counts: dict[str, int]
    use_calibration: bool
    use_flat: bool
    save_calibrated: bool
    masters_written: tuple[Path, ...]
    sessions: tuple[SessionPipelineResult, ...]
    total_frames: int
    wcs_solved_frames: int
    wcs_solve_rate: float
    median_wcs_rms_arcsec: float | None
    total_tracks: int
    geo_tracks: int
    non_geo_tracks: int
    unknown_tracks: int
    matched_tracks: int
    matched_satellites: tuple[str, ...]
    median_oc_rms_arcsec: float | None
    summary_json_path: Path
    elapsed_s: float
    warnings: tuple[str, ...]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "night_name": self.night_name,
            "night_dir": str(self.night_dir),
            "output_dir": str(self.output_dir),
            "catalog_path": str(self.catalog_path) if self.catalog_path else None,
            "catalog_mode": self.catalog_mode,
            "calibration": {
                "enabled": self.use_calibration,
                "use_flat": self.use_flat,
                "save_calibrated": self.save_calibrated,
                "calibration_dirs": [str(p) for p in self.calibration_dirs],
                "indexed_counts": dict(self.calibration_counts),
                "masters_written": [str(p) for p in self.masters_written],
            },
            "totals": {
                "session_count": len(self.sessions),
                "total_frames": self.total_frames,
                "wcs_solved_frames": self.wcs_solved_frames,
                "wcs_solve_rate": round(self.wcs_solve_rate, 4),
                "median_wcs_rms_arcsec": (
                    round(self.median_wcs_rms_arcsec, 4)
                    if self.median_wcs_rms_arcsec is not None
                    else None
                ),
                "total_tracks": self.total_tracks,
                "geo_tracks": self.geo_tracks,
                "non_geo_tracks": self.non_geo_tracks,
                "unknown_tracks": self.unknown_tracks,
                "matched_tracks": self.matched_tracks,
                "matched_satellites": list(self.matched_satellites),
                "median_oc_rms_arcsec": (
                    round(self.median_oc_rms_arcsec, 4)
                    if self.median_oc_rms_arcsec is not None
                    else None
                ),
            },
            "elapsed_s": round(self.elapsed_s, 3),
            "warnings": list(self.warnings),
            "sessions": [s.to_summary_dict() for s in self.sessions],
        }


# ---------------------------------------------------------------------------
# Night directory discovery (calibration vs independent science sessions)
# ---------------------------------------------------------------------------


def _list_fits_files(
    directory: Path,
    extensions: Sequence[str],
    *,
    recursive: bool,
) -> list[Path]:
    iterator = directory.rglob("*") if recursive else directory.iterdir()
    return sorted(
        p for p in iterator if p.is_file() and _matches_extensions(p, extensions)
    )


def _sort_science_metadata(metas: Sequence[FitsMetadata]) -> list[FitsMetadata]:
    return sorted(
        metas,
        key=lambda m: (
            m.jd_mid if m.jd_mid is not None else float("inf"),
            m.path.name,
        ),
    )


def discover_night_layout(
    night_dir: str | Path,
    *,
    extensions: Sequence[str] = DEFAULT_FITS_EXTENSIONS,
    default_focal_length_mm: float | None = 4000.0,
    min_valid_focal_length_mm: float = 50.0,
    selected_sessions: Sequence[str] | None = None,
) -> NightLayout:
    """Inspect a night directory and separate calibration subdirectories from science sessions.

    A subdirectory is treated as calibration when its name matches a known calibration
    folder (e.g. ``dfb``) or when every FITS file inside it is classified as
    Bias/Dark/Flat via ``IMAGETYP``. Every other subdirectory containing FITS files
    becomes an independent science observation session.
    """
    root = Path(night_dir).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Night directory not found: {root}")

    warnings_list: list[str] = []
    cal_dirs: list[Path] = []
    cal_frames: list[CalibrationFrameInfo] = []
    raw_sessions: dict[str, list[FitsMetadata]] = {}

    def _read_dir_metas(paths: Sequence[Path]) -> list[FitsMetadata]:
        out: list[FitsMetadata] = []
        for fpath in paths:
            try:
                out.append(
                    read_fits_metadata(
                        fpath,
                        default_focal_length_mm=default_focal_length_mm,
                        min_valid_focal_length_mm=min_valid_focal_length_mm,
                        emit_warnings=False,
                    )
                )
            except Exception as exc:
                warnings_list.append(f"Skipping unreadable FITS file {fpath.name}: {exc}")
        return out

    # Check subdirectories first
    subdirs = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    for subdir in subdirs:
        fits_paths = _list_fits_files(subdir, extensions, recursive=True)
        if not fits_paths:
            continue
        metas = _read_dir_metas(fits_paths)
        if not metas:
            continue
        classified = [classify_calibration_frame(m) for m in metas]
        for info in classified:
            if info.type_mismatch_warning:
                warnings_list.append(info.type_mismatch_warning)

        name_is_cal = subdir.name.strip().lower() in _CALIBRATION_DIR_NAMES
        all_are_cal = all(info.frame_type in _CAL_FRAME_TYPES for info in classified)
        if name_is_cal or all_are_cal:
            cal_dirs.append(subdir)
            cal_frames.extend(info for info in classified if info.frame_type in _CAL_FRAME_TYPES)
            non_cal = [info for info in classified if info.frame_type not in _CAL_FRAME_TYPES]
            if non_cal:
                warnings_list.append(
                    f"Calibration directory '{subdir.name}' contained {len(non_cal)} "
                    "non-calibration FITS file(s); ignored during calibration."
                )
        else:
            session_metas: list[FitsMetadata] = []
            for info in classified:
                if info.frame_type in _CAL_FRAME_TYPES:
                    cal_frames.append(info)
                else:
                    session_metas.append(info.metadata)
            if session_metas:
                raw_sessions[subdir.name] = _sort_science_metadata(session_metas)

    # Also handle loose FITS files directly inside night_dir (flat single-session layout)
    root_fits = _list_fits_files(root, extensions, recursive=False)
    if root_fits:
        metas = _read_dir_metas(root_fits)
        classified = [classify_calibration_frame(m) for m in metas]
        root_science: list[FitsMetadata] = []
        for info in classified:
            if info.type_mismatch_warning:
                warnings_list.append(info.type_mismatch_warning)
            if info.frame_type in _CAL_FRAME_TYPES:
                cal_frames.append(info)
            else:
                root_science.append(info.metadata)
        if root_science:
            raw_sessions[root.name] = _sort_science_metadata(root_science)

    # Apply optional --sessions filter
    filtered_sessions: dict[str, tuple[Path, ...]] = {}
    if selected_sessions:
        requested = [s.strip() for s in selected_sessions if s and s.strip()]
        lower_lookup = {name.lower(): name for name in raw_sessions}
        for req in requested:
            matched_name = req if req in raw_sessions else lower_lookup.get(req.lower())
            if matched_name is None:
                warnings_list.append(
                    f"Requested session '{req}' not found in {root.name} "
                    f"(available: {', '.join(sorted(raw_sessions)) or 'none'})."
                )
                continue
            filtered_sessions[matched_name] = tuple(
                m.path for m in raw_sessions[matched_name]
            )
    else:
        for name in sorted(raw_sessions):
            filtered_sessions[name] = tuple(m.path for m in raw_sessions[name])

    return NightLayout(
        night_dir=root,
        night_name=root.name,
        calibration_dirs=tuple(cal_dirs),
        calibration_frames=tuple(cal_frames),
        sessions=filtered_sessions,
        warnings=tuple(dict.fromkeys(warnings_list)),
    )


# ---------------------------------------------------------------------------
# In-memory Master Calibration Cache (avoids rebuilding masters per frame)
# ---------------------------------------------------------------------------


class NightCalibrationCache:
    """Build Master Bias/Dark/Flat once per sensor/exposure/filter group and calibrate in memory."""

    def __init__(
        self,
        calibration_frames: Sequence[CalibrationFrameInfo],
        config: CalibrationConfig | None = None,
        *,
        masters_dir: Path | None = None,
        use_flat: bool = True,
    ) -> None:
        self.calibration_frames: tuple[CalibrationFrameInfo, ...] = tuple(calibration_frames)
        self.config: CalibrationConfig = config or CalibrationConfig()
        self.masters_dir: Path | None = (
            Path(masters_dir).expanduser().resolve()
            if (masters_dir is not None and self.config.save_masters)
            else None
        )
        self.use_flat: bool = use_flat

        self._bias_cache: dict[tuple[Any, ...], tuple[CCDData, int, Path | None]] = {}
        self._dark_cache: dict[tuple[Any, ...], tuple[CCDData, int, str | None, bool, Path | None]] = {}
        self._flat_cache: dict[tuple[Any, ...], tuple[CCDData, int, Path | None]] = {}
        self._masters_written: list[Path] = []

    @property
    def indexed_counts(self) -> dict[str, int]:
        return {
            "bias": sum(1 for f in self.calibration_frames if f.frame_type == "bias"),
            "dark": sum(1 for f in self.calibration_frames if f.frame_type == "dark"),
            "flat": sum(1 for f in self.calibration_frames if f.frame_type == "flat"),
        }

    @property
    def masters_written(self) -> tuple[Path, ...]:
        return tuple(dict.fromkeys(self._masters_written))

    def calibrate_image(
        self,
        fits_image: FitsImage,
        *,
        save_calibrated: bool = False,
        calibrated_output_dir: Path | None = None,
        emit_warnings: bool = False,
    ) -> CalibrationResult:
        """Apply Bias/Dark/(optional Flat) calibration in memory; write FITS only when requested."""
        cfg = self.config
        science_meta = fits_image.metadata
        warnings_list: list[str] = []

        def _finish_uncalibrated(reason: str) -> CalibrationResult:
            warnings_list.append(reason)
            if emit_warnings:
                py_warnings.warn(reason, UserWarning, stacklevel=2)
            return CalibrationResult(
                image=fits_image,
                calibrated=False,
                calstat="NONE",
                applied_bias=False,
                applied_dark=False,
                applied_flat=False,
                bias_count=0,
                dark_count=0,
                flat_count=0,
                selected_dark_night=None,
                output_path=None,
                master_bias_path=None,
                master_dark_path=None,
                master_flat_path=None,
                warnings=tuple(warnings_list),
            )

        if not cfg.enabled:
            return _finish_uncalibrated("Calibration is disabled; using raw image.")

        if not self.calibration_frames:
            return _finish_uncalibrated(
                f"No calibration frames available for {science_meta.path.name}; using raw image."
            )

        compatible = [
            f for f in self.calibration_frames if _sensor_compatible(f.metadata, science_meta)
        ]
        if not compatible:
            return _finish_uncalibrated(
                f"No calibration frames match {science_meta.path.name} "
                f"({science_meta.width}x{science_meta.height}, "
                f"bin {science_meta.x_binning}x{science_meta.y_binning}); continuing with raw image."
            )

        bias_candidates = [f for f in compatible if f.frame_type == "bias"]
        dark_candidates = [f for f in compatible if f.frame_type == "dark"]
        flat_candidates = (
            [
                f
                for f in compatible
                if f.frame_type == "flat"
                and (
                    not science_meta.filter_name
                    or (f.metadata.filter_name or "").strip().lower()
                    == science_meta.filter_name.strip().lower()
                )
            ]
            if self.use_flat
            else []
        )

        selected_bias, bias_night = _select_nearest_night_group(
            bias_candidates,
            science_meta,
            prefer_nearest_night=cfg.prefer_nearest_night,
            max_date_diff_days=cfg.max_date_diff_days,
        )

        exact_exp_darks = [
            f
            for f in dark_candidates
            if science_meta.exptime_s is not None
            and f.metadata.exptime_s is not None
            and abs(f.metadata.exptime_s - science_meta.exptime_s)
            <= max(0.05, 0.01 * science_meta.exptime_s)
        ]
        dark_pool = (
            exact_exp_darks
            if exact_exp_darks
            else (
                [f for f in dark_candidates if (f.metadata.exptime_s or 0) > 0]
                if cfg.scale_dark_by_exptime
                else []
            )
        )
        selected_dark, dark_night = _select_nearest_night_group(
            dark_pool,
            science_meta,
            prefer_nearest_night=cfg.prefer_nearest_night,
            max_date_diff_days=cfg.max_date_diff_days,
        )

        selected_flat: list[CalibrationFrameInfo] = []
        flat_night: str | None = None
        if self.use_flat:
            selected_flat, flat_night = _select_nearest_night_group(
                flat_candidates,
                science_meta,
                prefer_nearest_night=cfg.prefer_nearest_night,
                max_date_diff_days=cfg.max_date_diff_days,
            )

        if not selected_bias and not selected_dark and not selected_flat:
            return _finish_uncalibrated(
                f"No compatible calibration frames within {cfg.max_date_diff_days:.0f} days "
                f"for {science_meta.path.name}; continuing with raw image."
            )

        geom_key = (
            science_meta.width,
            science_meta.height,
            science_meta.x_binning,
            science_meta.y_binning,
            (science_meta.instrument or "").strip().lower(),
        )
        geom_tag = (
            f"{science_meta.width}x{science_meta.height}_"
            f"bin{science_meta.x_binning}x{science_meta.y_binning}"
        )

        master_bias: CCDData | None = None
        master_bias_path: Path | None = None
        bias_count = 0
        bias_cache_key: tuple[Any, ...] | None = None
        if selected_bias:
            bias_cache_key = (
                geom_key,
                bias_night,
                tuple(str(f.metadata.path) for f in selected_bias),
            )
            if bias_cache_key in self._bias_cache:
                master_bias, bias_count, master_bias_path = self._bias_cache[bias_cache_key]
            else:
                mb_out = (
                    self.masters_dir
                    / f"master_bias_{geom_tag}_{_sanitize_token(bias_night)}.fit"
                    if self.masters_dir is not None
                    else None
                )
                master_bias, master_bias_path = build_master_bias(
                    selected_bias, cfg, output_path=mb_out
                )
                bias_count = len(selected_bias)
                self._bias_cache[bias_cache_key] = (master_bias, bias_count, master_bias_path)
                if master_bias_path is not None:
                    self._masters_written.append(master_bias_path)

        master_dark: CCDData | None = None
        master_dark_path: Path | None = None
        dark_count = 0
        dark_is_bias_subtracted = master_bias is not None
        dark_cache_key: tuple[Any, ...] | None = None
        if selected_dark:
            dark_cache_key = (
                geom_key,
                dark_night,
                bias_cache_key,
                tuple(str(f.metadata.path) for f in selected_dark),
            )
            if dark_cache_key in self._dark_cache:
                (
                    master_dark,
                    dark_count,
                    dark_night,
                    dark_is_bias_subtracted,
                    master_dark_path,
                ) = self._dark_cache[dark_cache_key]
            else:
                dark_exp_tag = _sanitize_token(
                    f"{selected_dark[0].metadata.exptime_s:.1f}s"
                    if selected_dark[0].metadata.exptime_s is not None
                    else "dark"
                )
                md_out = (
                    self.masters_dir
                    / f"master_dark_{geom_tag}_{dark_exp_tag}_{_sanitize_token(dark_night)}.fit"
                    if self.masters_dir is not None
                    else None
                )
                master_dark, master_dark_path = build_master_dark(
                    selected_dark, cfg, master_bias=master_bias, output_path=md_out
                )
                dark_count = len(selected_dark)
                self._dark_cache[dark_cache_key] = (
                    master_dark,
                    dark_count,
                    dark_night,
                    dark_is_bias_subtracted,
                    master_dark_path,
                )
                if master_dark_path is not None:
                    self._masters_written.append(master_dark_path)

        master_flat: CCDData | None = None
        master_flat_path: Path | None = None
        flat_count = 0
        if self.use_flat and selected_flat:
            filt_norm = (science_meta.filter_name or "").strip().lower()
            flat_cache_key = (
                geom_key,
                filt_norm,
                flat_night,
                bias_cache_key,
                dark_cache_key,
                tuple(str(f.metadata.path) for f in selected_flat),
            )
            if flat_cache_key in self._flat_cache:
                master_flat, flat_count, master_flat_path = self._flat_cache[flat_cache_key]
            else:
                filt_tag = _sanitize_token(science_meta.filter_name, fallback="nofilter")
                mf_out = (
                    self.masters_dir
                    / f"master_flat_{geom_tag}_{filt_tag}_{_sanitize_token(flat_night)}.fit"
                    if self.masters_dir is not None
                    else None
                )
                master_flat, master_flat_path = build_master_flat(
                    selected_flat,
                    cfg,
                    master_bias=master_bias,
                    master_dark=master_dark,
                    dark_is_bias_subtracted=dark_is_bias_subtracted,
                    output_path=mf_out,
                )
                flat_count = len(selected_flat)
                self._flat_cache[flat_cache_key] = (master_flat, flat_count, master_flat_path)
                if master_flat_path is not None:
                    self._masters_written.append(master_flat_path)

        ccd = CCDData(
            fits_image.data.astype(np.float32),
            meta=fits_image.header.copy(),
            unit=u.adu,
        )
        applied_bias = False
        applied_dark = False
        applied_flat = False
        calstat_chars: list[str] = []

        if master_bias is not None:
            ccd = ccdproc.subtract_bias(ccd, master_bias)
            applied_bias = True
            calstat_chars.append("B")

        if master_dark is not None:
            sci_exp = science_meta.exptime_s
            dark_exp = master_dark.header.get("EXPTIME")
            if sci_exp is not None and dark_exp is not None and float(dark_exp) > 0:
                needs_scale = abs(float(sci_exp) - float(dark_exp)) > 1e-3
                if needs_scale and not dark_is_bias_subtracted:
                    warnings_list.append(
                        f"Skipping scaled dark subtraction for {science_meta.path.name}: "
                        "Master Bias is unavailable to separate bias before scaling dark exposure."
                    )
                elif needs_scale and not cfg.scale_dark_by_exptime:
                    warnings_list.append(
                        f"Skipping dark subtraction for {science_meta.path.name}: "
                        f"dark exposure ({dark_exp}s) != science exposure ({sci_exp}s)."
                    )
                else:
                    ccd = ccdproc.subtract_dark(
                        ccd,
                        master_dark,
                        exposure_time="EXPTIME",
                        exposure_unit=u.second,
                        scale=needs_scale,
                    )
                    applied_dark = True
                    calstat_chars.append("D")
            else:
                ccd = ccdproc.subtract_dark(
                    ccd,
                    master_dark,
                    exposure_time="EXPTIME",
                    exposure_unit=u.second,
                    scale=False,
                )
                applied_dark = True
                calstat_chars.append("D")

        if master_flat is not None:
            ccd = ccdproc.flat_correct(ccd, master_flat, min_value=cfg.min_flat_value)
            applied_flat = True
            calstat_chars.append("F")

        calstat = "".join(calstat_chars) or "NONE"
        ccd.header["CALSTAT"] = calstat
        ccd.header["CALBIAS"] = bias_count if applied_bias else 0
        ccd.header["CALDARK"] = dark_count if applied_dark else 0
        ccd.header["CALFLAT"] = flat_count if applied_flat else 0
        ccd.header.add_history(
            f"Calibrated in memory by astro_processor (CALSTAT={calstat}, "
            f"bias={bias_count if applied_bias else 0}, "
            f"dark={dark_count if applied_dark else 0}, "
            f"flat={flat_count if applied_flat else 0})"
        )

        output_path: Path | None = None
        if save_calibrated and calibrated_output_dir is not None:
            out_dir = Path(calibrated_output_dir).expanduser().resolve()
            output_path = _write_ccd_fits(ccd, out_dir / f"{science_meta.path.stem}_cal.fit")

        cal_data = np.ascontiguousarray(ccd.data, dtype=np.float32)
        calibrated_image = FitsImage(
            data=cal_data,
            header=ccd.header.copy(),
            metadata=science_meta,
        )

        if emit_warnings and warnings_list:
            for msg in warnings_list:
                py_warnings.warn(msg, UserWarning, stacklevel=2)

        return CalibrationResult(
            image=calibrated_image,
            calibrated=bool(calstat_chars),
            calstat=calstat,
            applied_bias=applied_bias,
            applied_dark=applied_dark,
            applied_flat=applied_flat,
            bias_count=bias_count if applied_bias else 0,
            dark_count=dark_count if applied_dark else 0,
            flat_count=flat_count if applied_flat else 0,
            selected_dark_night=dark_night if applied_dark else None,
            output_path=output_path,
            master_bias_path=master_bias_path,
            master_dark_path=master_dark_path,
            master_flat_path=master_flat_path,
            warnings=tuple(warnings_list),
        )


# ---------------------------------------------------------------------------
# CSV / JSON report writers
# ---------------------------------------------------------------------------


def _write_frames_summary_csv(
    summaries: Sequence[FramePipelineSummary],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FRAME_SUMMARY_CSV_COLUMNS)
        writer.writeheader()
        for item in summaries:
            row = item.to_record()
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return output_path


def _write_track_summary_csv(
    session_name: str,
    tracks: Sequence[Track],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TRACK_SUMMARY_CSV_COLUMNS)
        writer.writeheader()
        for trk in tracks:
            s = trk.to_summary_dict()
            row = {
                "session": session_name,
                "track_id": s["track_id"],
                "num_points": s["num_points"],
                "kinematic_class": s["kinematic_class"],
                "ra_rate_arcsec_s": s["ra_rate_arcsec_s"],
                "dec_rate_arcsec_s": s["dec_rate_arcsec_s"],
                "raw_ra_coord_rate_arcsec_s": s["raw_ra_coord_rate_arcsec_s"],
                "earth_fixed_drift_arcsec_s": s["earth_fixed_drift_arcsec_s"],
                "gap_count": s["gap_count"],
                "max_consecutive_missed": s["max_consecutive_missed"],
                "matched_object": s["matched_object"],
                "matched_norad_id": s["matched_norad_id"],
                "match_mode": s["match_mode"],
                "match_quality": s["match_quality"],
                "o_c_rms_arcsec": s["o_c_rms_arcsec"],
                "quality_flags": ";".join(s["quality_flags"]),
            }
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return output_path


def _write_matches_csv(
    session_name: str,
    tracks: Sequence[Track],
    output_path: Path,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MATCH_SUMMARY_CSV_COLUMNS)
        writer.writeheader()
        for trk in tracks:
            if trk.matched_object is None:
                continue
            ras = [p.o_c_ra_arcsec for p in trk.points if p.o_c_ra_arcsec is not None]
            decs = [p.o_c_dec_arcsec for p in trk.points if p.o_c_dec_arcsec is not None]
            seps = [p.o_c_sep_arcsec for p in trk.points if p.o_c_sep_arcsec is not None]
            row = {
                "session": session_name,
                "track_id": trk.track_id,
                "matched_object": trk.matched_object,
                "matched_norad_id": trk.matched_norad_id,
                "kinematic_class": trk.kinematic_class,
                "num_points": len(trk.points),
                "match_mode": trk.match_mode,
                "match_quality": trk.match_quality,
                "o_c_rms_arcsec": (
                    round(trk.o_c_rms_arcsec, 4) if trk.o_c_rms_arcsec is not None else None
                ),
                "mean_o_c_ra_arcsec": round(float(np.mean(ras)), 4) if ras else None,
                "mean_o_c_dec_arcsec": round(float(np.mean(decs)), 4) if decs else None,
                "max_o_c_sep_arcsec": round(float(np.max(seps)), 4) if seps else None,
                "quality_flags": ";".join(trk.quality_flags),
            }
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return output_path


def _select_preview_indices(total_frames: int, preview_count: int) -> list[int]:
    if total_frames <= 0 or preview_count <= 0:
        return []
    if preview_count >= total_frames:
        return list(range(total_frames))
    raw_idx = np.linspace(0, total_frames - 1, num=preview_count)
    return list(dict.fromkeys(int(round(v)) for v in raw_idx))


# ---------------------------------------------------------------------------
# Session & Night orchestration
# ---------------------------------------------------------------------------


def run_session(
    session_name: str,
    frame_paths: Sequence[Path],
    *,
    app_config: AppConfig,
    cal_cache: NightCalibrationCache,
    output_dir: Path,
    loaded_catalog: LoadedCatalog | None = None,
    max_frames: int | None = None,
    save_calibrated: bool = False,
    preview_count: int = 3,
    force_wcs: bool = False,
    emit_warnings: bool = False,
) -> SessionPipelineResult:
    """Process a single independent observation session end to end."""
    t0 = time.monotonic()
    session_dir = Path(output_dir).expanduser().resolve()
    session_dir.mkdir(parents=True, exist_ok=True)

    selected_paths = (
        list(frame_paths[:max_frames])
        if (max_frames is not None and max_frames > 0)
        else list(frame_paths)
    )

    frame_summaries: list[FramePipelineSummary] = []
    tracking_inputs: list[FrameTrackingInput] = []
    session_warnings: list[str] = []
    wcs_rms_values: list[float] = []
    calibrated_count = 0
    wcs_solved_count = 0

    cal_out_dir = (session_dir / "calibrated") if save_calibrated else None
    wcs_out_dir = (
        (session_dir / "wcs")
        if (app_config.astrometry.save_wcs_header or app_config.astrometry.save_wcs_fits)
        else None
    )

    for fpath in selected_paths:
        fits_img = load_fits_image(
            fpath,
            dtype=np.float32,
            default_focal_length_mm=app_config.telescope.default_focal_length_mm,
            min_valid_focal_length_mm=app_config.telescope.min_valid_focal_length_mm,
            emit_warnings=False,
        )
        cal_res = cal_cache.calibrate_image(
            fits_img,
            save_calibrated=save_calibrated,
            calibrated_output_dir=cal_out_dir,
            emit_warnings=False,
        )
        if cal_res.calibrated:
            calibrated_count += 1

        det_res = detect_sources(
            cal_res.image,
            config=app_config.detection,
            emit_warnings=False,
        )
        wcs_res: WcsSolveResult = solve_wcs(
            cal_res.image,
            detection_result=det_res,
            astrometry_config=app_config.astrometry,
            output_dir=wcs_out_dir,
            force_resolve=force_wcs,
            emit_warnings=False,
        )
        enriched_det = apply_wcs_to_detections(det_res, wcs_res)

        if wcs_res.solved:
            wcs_solved_count += 1
            if wcs_res.residual_rms_arcsec is not None:
                wcs_rms_values.append(wcs_res.residual_rms_arcsec)

        frame_warns = tuple(
            dict.fromkeys([*cal_res.warnings, *enriched_det.warnings])
        )
        session_warnings.extend(frame_warns)

        mode_label = (
            enriched_det.tracking_mode_detected.value
            if enriched_det.tracking_mode_detected is not None
            else "UNKNOWN"
        )
        frame_summaries.append(
            FramePipelineSummary(
                frame=fpath.name,
                date_obs=enriched_det.metadata.date_obs,
                jd_mid=enriched_det.metadata.jd_mid,
                exptime_s=enriched_det.metadata.exptime_s,
                calstat=cal_res.calstat,
                calibrated=cal_res.calibrated,
                tracking_mode=mode_label,
                raw_sources=enriched_det.raw_source_count,
                targets=enriched_det.target_count,
                stars=enriched_det.star_count,
                wcs_solved=wcs_res.solved,
                wcs_method=wcs_res.method,
                wcs_matched_stars=wcs_res.matched_stars,
                wcs_rms_arcsec=wcs_res.residual_rms_arcsec,
                center_ra_deg=wcs_res.center_ra_deg,
                center_dec_deg=wcs_res.center_dec_deg,
                pixel_scale_arcsec=wcs_res.pixel_scale_arcsec,
                warnings=frame_warns,
            )
        )
        tracking_inputs.append(FrameTrackingInput(enriched_det, wcs_res))
        # Release pixel arrays promptly to keep RAM bounded across long sessions
        del fits_img, cal_res

    tracking_result = track_frames(
        tracking_inputs,
        config=app_config.tracking,
        emit_warnings=False,
    )
    predictions: dict[str, TrackPrediction] = {}

    if loaded_catalog is not None:
        session_metas = [fr.metadata for fr in tracking_result.enriched_frames]
        obs_loc = resolve_observer_location(session_metas, app_config.observer)
        tracking_result, predictions = match_tracks_to_catalog(
            tracking_result,
            loaded_catalog,
            config=app_config.catalog_matching,
            observer_location=obs_loc,
            observer_config=app_config.observer,
            emit_warnings=False,
        )

    session_warnings.extend(tracking_result.warnings)
    unique_warnings = tuple(dict.fromkeys(session_warnings))

    # Persist structured session outputs
    frames_csv = _write_frames_summary_csv(
        frame_summaries, session_dir / "frames_summary.csv"
    )
    tracks_json = save_tracks_json(tracking_result, session_dir / "tracks.json")
    tracks_csv = _write_track_summary_csv(
        session_name, tracking_result.tracks, session_dir / "tracks.csv"
    )
    pod_csv = save_tracks_csv(tracking_result, session_dir / "pod_observations.csv")
    matches_csv = _write_matches_csv(
        session_name, tracking_result.tracks, session_dir / "matches.csv"
    )

    # Render selected headless PNG previews (reloading only chosen frames on the fly)
    preview_paths: list[Path] = []
    if preview_count > 0 and selected_paths:
        preview_dir = session_dir / "previews"
        chosen_indices = _select_preview_indices(len(selected_paths), preview_count)
        backdrop_images: list[FitsImage] = []
        for idx in chosen_indices:
            fpath = selected_paths[idx]
            img = load_fits_image(
                fpath,
                dtype=np.float32,
                default_focal_length_mm=app_config.telescope.default_focal_length_mm,
                min_valid_focal_length_mm=app_config.telescope.min_valid_focal_length_mm,
                emit_warnings=False,
            )
            cal_preview = cal_cache.calibrate_image(
                img, save_calibrated=False, emit_warnings=False
            )
            det_enriched = tracking_result.enriched_frames[idx]
            p_path = save_detection_preview(
                cal_preview.image,
                det_enriched,
                preview_dir / f"{fpath.stem}_preview.png",
            )
            preview_paths.append(p_path)
            backdrop_images.append(cal_preview.image)

        trk_preview_path = save_tracking_preview(
            tracking_result,
            preview_dir / "tracking_preview.png",
            fits_images=backdrop_images,
            predictions=predictions,
            title_override=(
                f"Session {session_name}  |  Frames: {len(selected_paths)}  |  "
                f"Tracks: {len(tracking_result.tracks)}  |  "
                f"Matched: {sum(1 for t in tracking_result.tracks if t.matched_object)}"
            ),
        )
        preview_paths.append(trk_preview_path)
        del backdrop_images

    total_frames = len(selected_paths)
    wcs_rate = (wcs_solved_count / total_frames) if total_frames > 0 else 0.0
    med_wcs_rms = float(np.median(wcs_rms_values)) if wcs_rms_values else None

    geo_tracks = sum(
        1
        for t in tracking_result.tracks
        if t.kinematic_class in ("geo_stationary_like", "geo_drifting")
    )
    non_geo_tracks = sum(
        1 for t in tracking_result.tracks if t.kinematic_class == "non_geo"
    )
    unknown_tracks = len(tracking_result.tracks) - geo_tracks - non_geo_tracks
    matched_track_list = [t for t in tracking_result.tracks if t.matched_object is not None]
    matched_sats = tuple(dict.fromkeys(str(t.matched_object) for t in matched_track_list))
    oc_rms_vals = [
        t.o_c_rms_arcsec for t in matched_track_list if t.o_c_rms_arcsec is not None
    ]
    med_oc_rms = float(np.median(oc_rms_vals)) if oc_rms_vals else None

    output_files = {
        "frames_summary_csv": str(frames_csv),
        "tracks_json": str(tracks_json),
        "tracks_csv": str(tracks_csv),
        "pod_observations_csv": str(pod_csv),
        "matches_csv": str(matches_csv),
        "session_summary_json": str(session_dir / "session_summary.json"),
    }

    session_result = SessionPipelineResult(
        session_name=session_name,
        output_dir=session_dir,
        total_frames=total_frames,
        calibrated_frames=calibrated_count,
        wcs_solved_frames=wcs_solved_count,
        wcs_solve_rate=wcs_rate,
        median_wcs_rms_arcsec=med_wcs_rms,
        total_tracks=len(tracking_result.tracks),
        geo_tracks=geo_tracks,
        non_geo_tracks=non_geo_tracks,
        unknown_tracks=unknown_tracks,
        matched_tracks=len(matched_track_list),
        matched_satellites=matched_sats,
        median_oc_rms_arcsec=med_oc_rms,
        frame_summaries=tuple(frame_summaries),
        tracking_result=tracking_result,
        predictions=predictions,
        output_files=output_files,
        preview_paths=tuple(preview_paths),
        elapsed_s=round(time.monotonic() - t0, 3),
        warnings=unique_warnings,
    )

    with (session_dir / "session_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(session_result.to_summary_dict(), handle, indent=2, ensure_ascii=False)

    if emit_warnings and unique_warnings:
        for msg in unique_warnings:
            py_warnings.warn(msg, UserWarning, stacklevel=2)

    return session_result


def run_night_pipeline(
    night_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
    app_config: AppConfig | None = None,
    catalog_path: str | Path | None = None,
    sessions: Sequence[str] | None = None,
    max_frames: int | None = None,
    use_flat: bool = True,
    use_calibration: bool = True,
    save_calibrated: bool = False,
    preview_count: int = 3,
    force_wcs: bool = False,
    emit_warnings: bool = False,
) -> NightPipelineResult:
    """Run the complete end-to-end night processing pipeline on a single night directory."""
    t0 = time.monotonic()
    cfg = app_config or load_config()
    night_root = Path(night_dir).expanduser().resolve()
    out_root = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (cfg.paths.data_dir / "outputs" / night_root.name).resolve()
    )
    out_root.mkdir(parents=True, exist_ok=True)

    layout = discover_night_layout(
        night_root,
        extensions=cfg.fits_extensions,
        default_focal_length_mm=cfg.telescope.default_focal_length_mm,
        min_valid_focal_length_mm=cfg.telescope.min_valid_focal_length_mm,
        selected_sessions=sessions,
    )
    night_warnings: list[str] = list(layout.warnings)

    effective_cal_cfg = (
        cfg.calibration if use_calibration else replace(cfg.calibration, enabled=False)
    )
    cal_cache = NightCalibrationCache(
        layout.calibration_frames,
        config=effective_cal_cfg,
        masters_dir=out_root / "masters",
        use_flat=use_flat,
    )

    # Resolve optional catalog once for the entire night
    effective_cat_path = (
        Path(catalog_path).expanduser().resolve()
        if catalog_path is not None
        else cfg.catalog_matching.catalog_path
    )
    loaded_catalog: LoadedCatalog | None = None
    if effective_cat_path is not None:
        # Resolve observer location from first available science frame header
        sample_meta: list[FitsMetadata] = []
        for paths in layout.sessions.values():
            if paths:
                sample_meta.append(
                    read_fits_metadata(
                        paths[0],
                        default_focal_length_mm=cfg.telescope.default_focal_length_mm,
                        min_valid_focal_length_mm=cfg.telescope.min_valid_focal_length_mm,
                        emit_warnings=False,
                    )
                )
                break
        obs_loc = resolve_observer_location(sample_meta, cfg.observer)
        loaded_catalog = load_catalog(
            effective_cat_path,
            catalog_timesys=cfg.catalog_matching.catalog_timesys,
            catalog_time_offset_s=cfg.catalog_matching.catalog_time_offset_s,
            catalog_frame=cfg.catalog_matching.catalog_frame,
            catalog_aberration_mode=cfg.catalog_matching.catalog_aberration_mode,
            observer_location=obs_loc,
            default_primary_geo_slots=cfg.catalog_matching.default_primary_geo_slots,
        )
        night_warnings.extend(loaded_catalog.warnings)

    session_results: list[SessionPipelineResult] = []
    if not layout.sessions:
        night_warnings.append(
            f"No science observation sessions found in {night_root}."
        )

    for session_name, frame_paths in layout.sessions.items():
        session_out = out_root / session_name
        s_res = run_session(
            session_name,
            frame_paths,
            app_config=cfg,
            cal_cache=cal_cache,
            output_dir=session_out,
            loaded_catalog=loaded_catalog,
            max_frames=max_frames,
            save_calibrated=save_calibrated,
            preview_count=preview_count,
            force_wcs=force_wcs,
            emit_warnings=False,
        )
        session_results.append(s_res)
        night_warnings.extend(s_res.warnings)

    total_frames = sum(s.total_frames for s in session_results)
    wcs_solved_frames = sum(s.wcs_solved_frames for s in session_results)
    wcs_rate = (wcs_solved_frames / total_frames) if total_frames > 0 else 0.0

    all_wcs_rms = [
        fs.wcs_rms_arcsec
        for s in session_results
        for fs in s.frame_summaries
        if fs.wcs_solved and fs.wcs_rms_arcsec is not None
    ]
    med_wcs_rms = float(np.median(all_wcs_rms)) if all_wcs_rms else None

    total_tracks = sum(s.total_tracks for s in session_results)
    geo_tracks = sum(s.geo_tracks for s in session_results)
    non_geo_tracks = sum(s.non_geo_tracks for s in session_results)
    unknown_tracks = sum(s.unknown_tracks for s in session_results)
    matched_tracks = sum(s.matched_tracks for s in session_results)
    matched_sats = tuple(
        dict.fromkeys(sat for s in session_results for sat in s.matched_satellites)
    )
    all_oc_rms = [
        t.o_c_rms_arcsec
        for s in session_results
        for t in s.tracking_result.tracks
        if t.matched_object is not None and t.o_c_rms_arcsec is not None
    ]
    med_oc_rms = float(np.median(all_oc_rms)) if all_oc_rms else None

    unique_warnings = tuple(dict.fromkeys(night_warnings))
    summary_json_path = out_root / "summary.json"

    night_result = NightPipelineResult(
        night_name=layout.night_name,
        night_dir=night_root,
        output_dir=out_root,
        catalog_path=effective_cat_path,
        catalog_mode=loaded_catalog.mode if loaded_catalog is not None else None,
        calibration_dirs=layout.calibration_dirs,
        calibration_counts=cal_cache.indexed_counts,
        use_calibration=use_calibration,
        use_flat=use_flat,
        save_calibrated=save_calibrated,
        masters_written=cal_cache.masters_written,
        sessions=tuple(session_results),
        total_frames=total_frames,
        wcs_solved_frames=wcs_solved_frames,
        wcs_solve_rate=wcs_rate,
        median_wcs_rms_arcsec=med_wcs_rms,
        total_tracks=total_tracks,
        geo_tracks=geo_tracks,
        non_geo_tracks=non_geo_tracks,
        unknown_tracks=unknown_tracks,
        matched_tracks=matched_tracks,
        matched_satellites=matched_sats,
        median_oc_rms_arcsec=med_oc_rms,
        summary_json_path=summary_json_path,
        elapsed_s=round(time.monotonic() - t0, 3),
        warnings=unique_warnings,
    )

    with summary_json_path.open("w", encoding="utf-8") as handle:
        json.dump(night_result.to_summary_dict(), handle, indent=2, ensure_ascii=False)

    if emit_warnings and unique_warnings:
        for msg in unique_warnings:
            py_warnings.warn(msg, UserWarning, stacklevel=2)

    return night_result


def format_night_summary_table(result: NightPipelineResult) -> str:
    """Format a human-readable console summary table for a processed night."""
    headers = [
        "Session",
        "Frames",
        "WCS Solved",
        "Med WCS RMS(\")",
        "GEO",
        "Non-GEO",
        "Matched Satellites",
        "Med O-C RMS(\")",
    ]
    rows: list[list[str]] = []
    for s in result.sessions:
        wcs_str = f"{s.wcs_solved_frames}/{s.total_frames} ({100.0 * s.wcs_solve_rate:.0f}%)"
        rms_str = f"{s.median_wcs_rms_arcsec:.2f}" if s.median_wcs_rms_arcsec is not None else "-"
        sats_str = ", ".join(s.matched_satellites) if s.matched_satellites else "-"
        oc_str = f"{s.median_oc_rms_arcsec:.2f}" if s.median_oc_rms_arcsec is not None else "-"
        rows.append(
            [
                s.session_name,
                str(s.total_frames),
                wcs_str,
                rms_str,
                str(s.geo_tracks),
                str(s.non_geo_tracks),
                sats_str,
                oc_str,
            ]
        )

    tot_wcs = f"{result.wcs_solved_frames}/{result.total_frames} ({100.0 * result.wcs_solve_rate:.0f}%)"
    tot_rms = (
        f"{result.median_wcs_rms_arcsec:.2f}"
        if result.median_wcs_rms_arcsec is not None
        else "-"
    )
    tot_sats = ", ".join(result.matched_satellites) if result.matched_satellites else "-"
    tot_oc = (
        f"{result.median_oc_rms_arcsec:.2f}"
        if result.median_oc_rms_arcsec is not None
        else "-"
    )
    total_row = [
        "TOTAL",
        str(result.total_frames),
        tot_wcs,
        tot_rms,
        str(result.geo_tracks),
        str(result.non_geo_tracks),
        tot_sats,
        tot_oc,
    ]

    all_rows = [headers, *rows, total_row]
    widths = [max(len(r[c]) for r in all_rows) for c in range(len(headers))]

    def _fmt(r: list[str]) -> str:
        return " | ".join(r[c].ljust(widths[c]) for c in range(len(headers)))

    sep = "-+-".join("-" * w for w in widths)
    lines = [
        f"Night Summary: {result.night_name}  (output: {result.output_dir})",
        (
            f"Calibration  : bias={result.calibration_counts.get('bias', 0)}, "
            f"dark={result.calibration_counts.get('dark', 0)}, "
            f"flat={result.calibration_counts.get('flat', 0)} "
            f"(enabled={result.use_calibration}, use_flat={result.use_flat}, "
            f"save_calibrated={result.save_calibrated})"
        ),
        (
            f"Catalog      : {result.catalog_path.name} ({result.catalog_mode})"
            if result.catalog_path is not None
            else "Catalog      : none"
        ),
        "",
        _fmt(headers),
        sep,
        *[_fmt(r) for r in rows],
        sep,
        _fmt(total_row),
        "",
        f"Summary JSON : {result.summary_json_path}  (elapsed: {result.elapsed_s:.2f}s)",
    ]
    return "\n".join(lines)
