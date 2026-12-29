"""Portable configuration loader combining config.yaml and .env overrides."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


@dataclass(frozen=True)
class PathsConfig:
    """Resolved filesystem paths for project data directories."""

    data_dir: Path
    raw_dir: Path
    calibration_dir: Path
    calibrated_dir: Path
    masters_dir: Path
    processed_dir: Path
    detections_dir: Path
    previews_dir: Path
    wcs_dir: Path
    tracks_dir: Path = Path("data/processed/tracks")
    catalogs_dir: Path = Path("data/catalogs")

    def ensure_directories(self) -> None:
        """Create configured data directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.raw_dir,
            self.calibration_dir,
            self.calibrated_dir,
            self.masters_dir,
            self.processed_dir,
            self.detections_dir,
            self.previews_dir,
            self.wcs_dir,
            self.tracks_dir,
            self.catalogs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class AstrometryConfig:
    """Configuration for local offline WCS solving via astrometry.net (solve-field)."""

    index_dir: Path
    solve_field_bin: str = "solve-field"
    search_radius_deg: float = 2.0
    scale_tolerance_pct: float = 15.0
    tweak_order: int = 2
    timeout_s: float = 60.0
    min_stars_for_xyls: int = 6
    max_stars_for_xyls: int = 120
    use_directional_nt_stars: bool = True
    nt_matched_filter_thresh_sigma: float = 5.0
    nt_edge_margin_extra_px: float = 4.0
    downsample: int = 2
    save_wcs_header: bool = False
    save_wcs_fits: bool = False
    min_matched_stars: int = 5
    max_residual_rms_arcsec: float = 5.0
    allow_nt_image_fallback: bool = False


@dataclass(frozen=True)
class TelescopeConfig:
    """Default telescope optical parameters used as safe fallbacks."""

    default_focal_length_mm: float
    min_valid_focal_length_mm: float


@dataclass(frozen=True)
class CalibrationConfig:
    """Parameters for optional CCD Bias/Dark/Flat calibration with ccdproc."""

    enabled: bool = True
    combine_method: str = "average"
    sigma_clip: bool = True
    sigma_clip_low_thresh: float = 3.0
    sigma_clip_high_thresh: float = 3.0
    scale_dark_by_exptime: bool = True
    prefer_nearest_night: bool = True
    max_date_diff_days: float = 30.0
    min_flat_value: float = 0.01
    save_masters: bool = True


@dataclass(frozen=True)
class DetectionConfig:
    """Parameters governing SEP background subtraction, extraction, and AUTO mode detection."""

    bkg_box_size: int = 64
    bkg_filter_size: int = 3
    calibrated_thresh_sigma: float = 2.0
    raw_thresh_sigma: float = 3.5
    deblend_cont: float = 1.0
    min_area_small_sensor: int = 12
    min_area_large_sensor: int = 25
    min_minor_axis_small_sensor: float = 0.85
    min_minor_axis_large_sensor: float = 1.2
    min_snr_for_tracking: float = 5.0
    elongation_threshold: float = 2.0
    nt_min_streak_fraction: float = 0.35
    min_sources_for_auto: int = 3
    edge_margin_px: float = 5.0
    saturation_adu: float | None = None
    default_saturation_adu: float = 62000.0


@dataclass(frozen=True)
class ObserverConfig:
    """Topocentric ICRS/J2000 observer defaults when FITS headers lack site fields."""

    default_lat_deg: float = 39.636389
    default_lon_deg: float = 32.804167
    default_elevation_m: float = 1050.0


@dataclass(frozen=True)
class TrackingConfig:
    """Parameters governing multi-layer star rejection, track linking, and kinematics."""

    star_celestial_tol_arcsec: float = 4.0
    star_wcs_rms_multiplier: float = 2.5
    max_star_celestial_tol_arcsec: float = 15.0
    corr_star_match_tol_arcsec: float = 4.5
    min_stationary_frames_for_star: int = 2
    nt_star_length_rel_tol: float = 0.35
    nt_star_angle_tol_deg: float = 10.0
    nt_rescue_min_frames: int = 3
    nt_rescue_exposure_vel_rel_tol: float = 0.35
    min_track_points: int = 2
    max_missed_frames: int = 2
    confirm_gate_arcsec: float = 25.0
    birth_nt_point_gate_arcsec: float = 45.0
    birth_nt_drift_tol_arcsec_s: float = 6.0
    max_angular_rate_arcsec_s: float = 600.0
    accel_allowance_arcsec_s2: float = 0.35
    velocity_smoothing_alpha: float = 0.65
    edge_or_saturated_gate_multiplier: float = 1.75
    edge_or_saturated_vel_weight: float = 0.25
    pixel_fallback_max_rate_px_s: float = 80.0
    pixel_fallback_gate_px: float = 20.0
    geo_stationary_max_drift_arcsec_s: float = 0.15
    geo_drifting_max_drift_arcsec_s: float = 5.5
    track_id_prefix: str = "TRK"


@dataclass(frozen=True)
class DefaultGeoSlotConfig:
    """Fallback nominal GEO slot definition for legacy TKS_Conj workbooks."""

    name: str
    longitude_deg: float
    box_tol_deg: float | None = 0.1


DEFAULT_PRIMARY_GEO_SLOTS: tuple[DefaultGeoSlotConfig, ...] = (
    DefaultGeoSlotConfig("TURKSAT-3A", 42.0, 0.1),
    DefaultGeoSlotConfig("TURKSAT-4A", 42.0, 0.1),
    DefaultGeoSlotConfig("TURKSAT-5B", 42.0, 0.1),
    DefaultGeoSlotConfig("TURKSAT-6A", 42.0, 0.1),
    DefaultGeoSlotConfig("TURKSAT-4B", 50.0, 0.1),
    DefaultGeoSlotConfig("TURKSAT-5A", 31.0, 0.1),
)


@dataclass(frozen=True)
class CatalogMatchingConfig:
    """Parameters for dual-mode ephemeris and conjunction workbook matching."""

    catalog_path: Path | None = None
    ephemeris_match_gate_arcsec: float = 120.0
    conjunction_match_gate_arcsec: float = 1500.0
    conjunction_tca_window_s: float = 3600.0
    max_extrapolation_s: float = 120.0
    catalog_timesys: str = "UTC"
    catalog_time_offset_s: float = 0.0
    catalog_frame: str = "topocentric_icrs"
    catalog_aberration_mode: str = "astrometric"
    prefer_sp_over_tle: bool = True
    default_primary_geo_slots: tuple[DefaultGeoSlotConfig, ...] = DEFAULT_PRIMARY_GEO_SLOTS


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    project_root: Path
    paths: PathsConfig
    astrometry: AstrometryConfig
    telescope: TelescopeConfig
    calibration: CalibrationConfig
    detection: DetectionConfig
    plotting_backend: str
    fits_extensions: tuple[str, ...]
    observer: ObserverConfig = ObserverConfig()
    tracking: TrackingConfig = TrackingConfig()
    catalog_matching: CatalogMatchingConfig = CatalogMatchingConfig()


def get_project_root() -> Path:
    """Return the repository root directory dynamically (no hardcoded paths)."""
    return Path(__file__).resolve().parents[2]


def _resolve_path(value: str | Path, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _read_env(name: str) -> str | None:
    value = os.getenv(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


def load_config(
    config_path: str | Path | None = None,
    env_path: str | Path | None = None,
) -> AppConfig:
    """Load application settings from config.yaml with .env / environment overrides.

    Precedence (highest to lowest):
    1. Existing OS environment variables (ideal for servers and CI)
    2. Values defined in the local .env file
    3. Defaults defined in config.yaml (resolved relative to project root)
    """
    project_root = get_project_root()

    dotenv_file = (
        _resolve_path(env_path, project_root)
        if env_path is not None
        else project_root / ".env"
    )
    if dotenv_file.is_file():
        load_dotenv(dotenv_path=dotenv_file, override=False)

    yaml_target = config_path or _read_env("ASTRO_CONFIG_PATH") or "config.yaml"
    yaml_file = _resolve_path(yaml_target, project_root)
    if not yaml_file.is_file():
        raise FileNotFoundError(f"Configuration file not found: {yaml_file}")

    with yaml_file.open("r", encoding="utf-8") as handle:
        raw_cfg: dict[str, Any] = yaml.safe_load(handle) or {}

    paths_cfg: dict[str, Any] = raw_cfg.get("paths", {})
    observer_cfg: dict[str, Any] = raw_cfg.get("observer", {})
    astrometry_cfg: dict[str, Any] = raw_cfg.get("astrometry", {})
    telescope_cfg: dict[str, Any] = raw_cfg.get("telescope", {})
    calibration_cfg: dict[str, Any] = raw_cfg.get("calibration", {})
    detection_cfg: dict[str, Any] = raw_cfg.get("detection", {})
    tracking_cfg: dict[str, Any] = raw_cfg.get("tracking", {})
    catalog_cfg: dict[str, Any] = raw_cfg.get("catalog_matching", {})
    plotting_cfg: dict[str, Any] = raw_cfg.get("plotting", {})
    fits_cfg: dict[str, Any] = raw_cfg.get("fits", {})

    data_dir_value = _read_env("ASTRO_DATA_DIR") or paths_cfg.get("data_dir", "data")
    data_dir = _resolve_path(data_dir_value, project_root)

    raw_dir = (
        _resolve_path(env_raw, project_root)
        if (env_raw := _read_env("ASTRO_RAW_DIR"))
        else _resolve_path(paths_cfg.get("raw_subdir", "raw"), data_dir)
    )
    calibration_dir = (
        _resolve_path(env_cal_in, project_root)
        if (env_cal_in := _read_env("ASTRO_CALIBRATION_DIR"))
        else _resolve_path(paths_cfg.get("calibration_subdir", "calibration"), data_dir)
    )
    calibrated_dir = (
        _resolve_path(env_cal, project_root)
        if (env_cal := _read_env("ASTRO_CALIBRATED_DIR"))
        else _resolve_path(paths_cfg.get("calibrated_subdir", "calibrated"), data_dir)
    )
    masters_dir = _resolve_path(
        paths_cfg.get("masters_subdir", "masters"), calibrated_dir
    )
    processed_dir = (
        _resolve_path(env_proc, project_root)
        if (env_proc := _read_env("ASTRO_PROCESSED_DIR"))
        else _resolve_path(paths_cfg.get("processed_subdir", "processed"), data_dir)
    )
    detections_dir = _resolve_path(
        paths_cfg.get("detections_subdir", "detections"), processed_dir
    )
    previews_dir = _resolve_path(
        paths_cfg.get("previews_subdir", "previews"), processed_dir
    )
    wcs_dir = _resolve_path(paths_cfg.get("wcs_subdir", "wcs"), processed_dir)
    tracks_dir = _resolve_path(paths_cfg.get("tracks_subdir", "tracks"), processed_dir)
    catalogs_dir = (
        _resolve_path(env_cat_dir, project_root)
        if (env_cat_dir := _read_env("ASTRO_CATALOGS_DIR"))
        else _resolve_path(paths_cfg.get("catalogs_subdir", "catalogs"), data_dir)
    )

    elev_env = _read_env("ASTRO_SITE_ELEVATION_M")
    observer = ObserverConfig(
        default_lat_deg=float(observer_cfg.get("default_lat_deg", 39.636389)),
        default_lon_deg=float(observer_cfg.get("default_lon_deg", 32.804167)),
        default_elevation_m=(
            float(elev_env)
            if elev_env is not None
            else float(observer_cfg.get("default_elevation_m", 1050.0))
        ),
    )

    astrometry_index_value = _read_env("ASTROMETRY_INDEX_DIR") or astrometry_cfg.get(
        "index_dir", "data/astrometry_indexes"
    )
    astrometry_index_dir = _resolve_path(astrometry_index_value, project_root)
    solve_field_bin = _read_env("ASTROMETRY_SOLVE_FIELD_BIN") or astrometry_cfg.get(
        "solve_field_bin", "solve-field"
    )
    astrometry = AstrometryConfig(
        index_dir=astrometry_index_dir,
        solve_field_bin=solve_field_bin,
        search_radius_deg=float(astrometry_cfg.get("search_radius_deg", 2.0)),
        scale_tolerance_pct=float(astrometry_cfg.get("scale_tolerance_pct", 15.0)),
        tweak_order=int(astrometry_cfg.get("tweak_order", 2)),
        timeout_s=float(astrometry_cfg.get("timeout_s", 60.0)),
        min_stars_for_xyls=int(astrometry_cfg.get("min_stars_for_xyls", 6)),
        max_stars_for_xyls=int(astrometry_cfg.get("max_stars_for_xyls", 120)),
        use_directional_nt_stars=bool(
            astrometry_cfg.get("use_directional_nt_stars", True)
        ),
        nt_matched_filter_thresh_sigma=float(
            astrometry_cfg.get("nt_matched_filter_thresh_sigma", 5.0)
        ),
        nt_edge_margin_extra_px=float(
            astrometry_cfg.get("nt_edge_margin_extra_px", 4.0)
        ),
        downsample=int(astrometry_cfg.get("downsample", 2)),
        save_wcs_header=bool(astrometry_cfg.get("save_wcs_header", False)),
        save_wcs_fits=bool(astrometry_cfg.get("save_wcs_fits", False)),
        min_matched_stars=int(astrometry_cfg.get("min_matched_stars", 5)),
        max_residual_rms_arcsec=float(
            astrometry_cfg.get("max_residual_rms_arcsec", 5.0)
        ),
        allow_nt_image_fallback=bool(
            astrometry_cfg.get("allow_nt_image_fallback", False)
        ),
    )

    default_focal_env = _read_env("ASTRO_DEFAULT_FOCAL_LENGTH_MM")
    default_focal_length_mm = (
        float(default_focal_env)
        if default_focal_env is not None
        else float(telescope_cfg.get("default_focal_length_mm", 4000.0))
    )
    min_valid_focal_length_mm = float(
        telescope_cfg.get("min_valid_focal_length_mm", 50.0)
    )

    calibration = CalibrationConfig(
        enabled=bool(calibration_cfg.get("enabled", True)),
        combine_method=str(calibration_cfg.get("combine_method", "average")),
        sigma_clip=bool(calibration_cfg.get("sigma_clip", True)),
        sigma_clip_low_thresh=float(calibration_cfg.get("sigma_clip_low_thresh", 3.0)),
        sigma_clip_high_thresh=float(
            calibration_cfg.get("sigma_clip_high_thresh", 3.0)
        ),
        scale_dark_by_exptime=bool(calibration_cfg.get("scale_dark_by_exptime", True)),
        prefer_nearest_night=bool(calibration_cfg.get("prefer_nearest_night", True)),
        max_date_diff_days=float(calibration_cfg.get("max_date_diff_days", 30.0)),
        min_flat_value=float(calibration_cfg.get("min_flat_value", 0.01)),
        save_masters=bool(calibration_cfg.get("save_masters", True)),
    )

    legacy_thresh = detection_cfg.get("thresh_sigma")
    calibrated_thresh_sigma = float(
        detection_cfg.get(
            "calibrated_thresh_sigma",
            legacy_thresh if legacy_thresh is not None else 2.0,
        )
    )
    raw_thresh_sigma = float(
        detection_cfg.get(
            "raw_thresh_sigma",
            legacy_thresh if legacy_thresh is not None else 3.5,
        )
    )

    raw_sat_adu = detection_cfg.get("saturation_adu")
    saturation_adu = float(raw_sat_adu) if raw_sat_adu is not None else None

    detection = DetectionConfig(
        bkg_box_size=int(detection_cfg.get("bkg_box_size", 64)),
        bkg_filter_size=int(detection_cfg.get("bkg_filter_size", 3)),
        calibrated_thresh_sigma=calibrated_thresh_sigma,
        raw_thresh_sigma=raw_thresh_sigma,
        deblend_cont=float(detection_cfg.get("deblend_cont", 1.0)),
        min_area_small_sensor=int(detection_cfg.get("min_area_small_sensor", 12)),
        min_area_large_sensor=int(detection_cfg.get("min_area_large_sensor", 25)),
        min_minor_axis_small_sensor=float(
            detection_cfg.get("min_minor_axis_small_sensor", 0.85)
        ),
        min_minor_axis_large_sensor=float(
            detection_cfg.get("min_minor_axis_large_sensor", 1.2)
        ),
        min_snr_for_tracking=float(detection_cfg.get("min_snr_for_tracking", 5.0)),
        elongation_threshold=float(detection_cfg.get("elongation_threshold", 2.0)),
        nt_min_streak_fraction=float(detection_cfg.get("nt_min_streak_fraction", 0.35)),
        min_sources_for_auto=int(detection_cfg.get("min_sources_for_auto", 3)),
        edge_margin_px=float(detection_cfg.get("edge_margin_px", 5.0)),
        saturation_adu=saturation_adu,
        default_saturation_adu=float(
            detection_cfg.get("default_saturation_adu", 62000.0)
        ),
    )

    tracking = TrackingConfig(
        star_celestial_tol_arcsec=float(
            tracking_cfg.get("star_celestial_tol_arcsec", 4.0)
        ),
        star_wcs_rms_multiplier=float(
            tracking_cfg.get("star_wcs_rms_multiplier", 2.5)
        ),
        max_star_celestial_tol_arcsec=float(
            tracking_cfg.get("max_star_celestial_tol_arcsec", 15.0)
        ),
        corr_star_match_tol_arcsec=float(
            tracking_cfg.get("corr_star_match_tol_arcsec", 4.5)
        ),
        min_stationary_frames_for_star=int(
            tracking_cfg.get("min_stationary_frames_for_star", 2)
        ),
        nt_star_length_rel_tol=float(tracking_cfg.get("nt_star_length_rel_tol", 0.35)),
        nt_star_angle_tol_deg=float(tracking_cfg.get("nt_star_angle_tol_deg", 10.0)),
        nt_rescue_min_frames=int(tracking_cfg.get("nt_rescue_min_frames", 3)),
        nt_rescue_exposure_vel_rel_tol=float(
            tracking_cfg.get("nt_rescue_exposure_vel_rel_tol", 0.35)
        ),
        min_track_points=int(tracking_cfg.get("min_track_points", 2)),
        max_missed_frames=int(tracking_cfg.get("max_missed_frames", 2)),
        confirm_gate_arcsec=float(tracking_cfg.get("confirm_gate_arcsec", 25.0)),
        birth_nt_point_gate_arcsec=float(
            tracking_cfg.get("birth_nt_point_gate_arcsec", 45.0)
        ),
        birth_nt_drift_tol_arcsec_s=float(
            tracking_cfg.get("birth_nt_drift_tol_arcsec_s", 6.0)
        ),
        max_angular_rate_arcsec_s=float(
            tracking_cfg.get("max_angular_rate_arcsec_s", 600.0)
        ),
        accel_allowance_arcsec_s2=float(
            tracking_cfg.get("accel_allowance_arcsec_s2", 0.35)
        ),
        velocity_smoothing_alpha=float(
            tracking_cfg.get("velocity_smoothing_alpha", 0.65)
        ),
        edge_or_saturated_gate_multiplier=float(
            tracking_cfg.get("edge_or_saturated_gate_multiplier", 1.75)
        ),
        edge_or_saturated_vel_weight=float(
            tracking_cfg.get("edge_or_saturated_vel_weight", 0.25)
        ),
        pixel_fallback_max_rate_px_s=float(
            tracking_cfg.get("pixel_fallback_max_rate_px_s", 80.0)
        ),
        pixel_fallback_gate_px=float(tracking_cfg.get("pixel_fallback_gate_px", 20.0)),
        geo_stationary_max_drift_arcsec_s=float(
            tracking_cfg.get("geo_stationary_max_drift_arcsec_s", 0.15)
        ),
        geo_drifting_max_drift_arcsec_s=float(
            tracking_cfg.get("geo_drifting_max_drift_arcsec_s", 5.5)
        ),
        track_id_prefix=str(tracking_cfg.get("track_id_prefix", "TRK")),
    )

    catalog_path_raw = _read_env("ASTRO_CATALOG_PATH") or catalog_cfg.get("catalog_path")
    catalog_path = (
        _resolve_path(catalog_path_raw, project_root)
        if catalog_path_raw is not None and str(catalog_path_raw).strip()
        else None
    )
    if "default_primary_geo_slots" in catalog_cfg:
        raw_slots = catalog_cfg.get("default_primary_geo_slots")
        parsed_slots: list[DefaultGeoSlotConfig] = []
        if isinstance(raw_slots, dict):
            for sat_name, spec in raw_slots.items():
                name_str = str(sat_name).strip()
                if not name_str:
                    continue
                if isinstance(spec, dict):
                    if "longitude_deg" not in spec:
                        continue
                    tol_raw = spec.get("box_tol_deg", 0.1)
                    parsed_slots.append(
                        DefaultGeoSlotConfig(
                            name=name_str,
                            longitude_deg=float(spec["longitude_deg"]),
                            box_tol_deg=float(tol_raw) if tol_raw is not None else None,
                        )
                    )
                elif isinstance(spec, (int, float)):
                    parsed_slots.append(
                        DefaultGeoSlotConfig(
                            name=name_str,
                            longitude_deg=float(spec),
                            box_tol_deg=0.1,
                        )
                    )
        elif isinstance(raw_slots, list):
            for item in raw_slots:
                if not isinstance(item, dict):
                    continue
                name_str = str(item.get("name", "")).strip()
                if not name_str or "longitude_deg" not in item:
                    continue
                tol_raw = item.get("box_tol_deg", 0.1)
                parsed_slots.append(
                    DefaultGeoSlotConfig(
                        name=name_str,
                        longitude_deg=float(item["longitude_deg"]),
                        box_tol_deg=float(tol_raw) if tol_raw is not None else None,
                    )
                )
        default_primary_geo_slots = tuple(parsed_slots)
    else:
        default_primary_geo_slots = DEFAULT_PRIMARY_GEO_SLOTS

    catalog_matching = CatalogMatchingConfig(
        catalog_path=catalog_path,
        ephemeris_match_gate_arcsec=float(
            catalog_cfg.get("ephemeris_match_gate_arcsec", 120.0)
        ),
        conjunction_match_gate_arcsec=float(
            catalog_cfg.get("conjunction_match_gate_arcsec", 1500.0)
        ),
        conjunction_tca_window_s=float(
            catalog_cfg.get("conjunction_tca_window_s", 3600.0)
        ),
        max_extrapolation_s=float(catalog_cfg.get("max_extrapolation_s", 120.0)),
        catalog_timesys=str(catalog_cfg.get("catalog_timesys", "UTC")),
        catalog_time_offset_s=float(catalog_cfg.get("catalog_time_offset_s", 0.0)),
        catalog_frame=str(catalog_cfg.get("catalog_frame", "topocentric_icrs")),
        catalog_aberration_mode=str(
            catalog_cfg.get("catalog_aberration_mode", "astrometric")
        ),
        prefer_sp_over_tle=bool(catalog_cfg.get("prefer_sp_over_tle", True)),
        default_primary_geo_slots=default_primary_geo_slots,
    )

    plotting_backend = _read_env("MPLBACKEND") or plotting_cfg.get("backend", "Agg")

    extensions = tuple(
        fits_cfg.get("extensions", [".fit", ".fits", ".fts", ".fits.gz", ".fit.fz"])
    )

    return AppConfig(
        project_root=project_root,
        paths=PathsConfig(
            data_dir=data_dir,
            raw_dir=raw_dir,
            calibration_dir=calibration_dir,
            calibrated_dir=calibrated_dir,
            masters_dir=masters_dir,
            processed_dir=processed_dir,
            detections_dir=detections_dir,
            previews_dir=previews_dir,
            wcs_dir=wcs_dir,
            tracks_dir=tracks_dir,
            catalogs_dir=catalogs_dir,
        ),
        astrometry=astrometry,
        telescope=TelescopeConfig(
            default_focal_length_mm=default_focal_length_mm,
            min_valid_focal_length_mm=min_valid_focal_length_mm,
        ),
        calibration=calibration,
        detection=detection,
        plotting_backend=plotting_backend,
        fits_extensions=extensions,
        observer=observer,
        tracking=tracking,
        catalog_matching=catalog_matching,
    )
