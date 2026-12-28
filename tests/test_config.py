"""Tests for portable configuration loading."""

from pathlib import Path

from astro_processor.config import get_project_root, load_config


def _clear_astro_env(monkeypatch) -> None:
    for var in (
        "ASTRO_CONFIG_PATH",
        "ASTRO_DATA_DIR",
        "ASTRO_RAW_DIR",
        "ASTRO_CALIBRATION_DIR",
        "ASTRO_CALIBRATED_DIR",
        "ASTRO_PROCESSED_DIR",
        "ASTRO_CATALOGS_DIR",
        "ASTRO_CATALOG_PATH",
        "ASTRO_SITE_ELEVATION_M",
        "ASTROMETRY_INDEX_DIR",
        "ASTROMETRY_SOLVE_FIELD_BIN",
        "ASTRO_DEFAULT_FOCAL_LENGTH_MM",
        "MPLBACKEND",
    ):
        monkeypatch.delenv(var, raising=False)


def test_default_config_uses_relative_project_paths(monkeypatch) -> None:
    _clear_astro_env(monkeypatch)

    cfg = load_config(env_path=Path("/nonexistent/.env"))
    root = get_project_root()

    assert cfg.project_root == root
    assert cfg.paths.data_dir == (root / "data").resolve()
    assert cfg.paths.raw_dir == (root / "data" / "raw").resolve()
    assert cfg.paths.calibration_dir == (root / "data" / "calibration").resolve()
    assert cfg.paths.calibrated_dir == (root / "data" / "calibrated").resolve()
    assert cfg.paths.masters_dir == (root / "data" / "calibrated" / "masters").resolve()
    assert cfg.paths.processed_dir == (root / "data" / "processed").resolve()
    assert cfg.paths.detections_dir == (root / "data" / "processed" / "detections").resolve()
    assert cfg.paths.previews_dir == (root / "data" / "processed" / "previews").resolve()
    assert cfg.paths.wcs_dir == (root / "data" / "processed" / "wcs").resolve()
    assert cfg.paths.tracks_dir == (root / "data" / "processed" / "tracks").resolve()
    assert cfg.paths.catalogs_dir == (root / "data" / "catalogs").resolve()
    assert cfg.observer.default_elevation_m == 1050.0
    assert cfg.tracking.max_missed_frames == 2
    assert cfg.tracking.track_id_prefix == "TRK"
    assert cfg.catalog_matching.catalog_path is None
    assert cfg.catalog_matching.catalog_frame == "topocentric_icrs"
    assert cfg.catalog_matching.catalog_aberration_mode == "astrometric"
    assert cfg.catalog_matching.prefer_sp_over_tle is True
    assert cfg.astrometry.index_dir == (root / "data" / "astrometry_indexes").resolve()
    assert cfg.astrometry.solve_field_bin == "solve-field"
    assert cfg.astrometry.search_radius_deg == 2.0
    assert cfg.astrometry.scale_tolerance_pct == 15.0
    assert cfg.astrometry.tweak_order == 2
    assert cfg.astrometry.min_stars_for_xyls == 6
    assert cfg.astrometry.use_directional_nt_stars is True
    assert cfg.astrometry.nt_matched_filter_thresh_sigma == 5.0
    assert cfg.astrometry.nt_edge_margin_extra_px == 4.0
    assert cfg.telescope.default_focal_length_mm == 4000.0
    assert cfg.telescope.min_valid_focal_length_mm == 50.0
    assert cfg.calibration.enabled is True
    assert cfg.calibration.prefer_nearest_night is True
    assert cfg.detection.calibrated_thresh_sigma == 2.0
    assert cfg.detection.raw_thresh_sigma == 3.5
    assert cfg.detection.elongation_threshold == 2.0
    assert cfg.detection.deblend_cont == 1.0
    assert cfg.plotting_backend == "Agg"
    assert ".fits" in cfg.fits_extensions
    assert ".fit" in cfg.fits_extensions


def test_env_data_dir_redirects_all_subdirectories(monkeypatch, tmp_path: Path) -> None:
    _clear_astro_env(monkeypatch)
    server_data = tmp_path / "server_storage"
    monkeypatch.setenv("ASTRO_DATA_DIR", str(server_data))

    cfg = load_config(env_path=tmp_path / "missing.env")

    assert cfg.paths.data_dir == server_data.resolve()
    assert cfg.paths.raw_dir == (server_data / "raw").resolve()
    assert cfg.paths.calibration_dir == (server_data / "calibration").resolve()
    assert cfg.paths.calibrated_dir == (server_data / "calibrated").resolve()
    assert cfg.paths.masters_dir == (server_data / "calibrated" / "masters").resolve()
    assert cfg.paths.processed_dir == (server_data / "processed").resolve()
    assert cfg.paths.detections_dir == (server_data / "processed" / "detections").resolve()
    assert cfg.paths.previews_dir == (server_data / "processed" / "previews").resolve()
    assert cfg.paths.wcs_dir == (server_data / "processed" / "wcs").resolve()
    assert cfg.paths.tracks_dir == (server_data / "processed" / "tracks").resolve()
    assert cfg.paths.catalogs_dir == (server_data / "catalogs").resolve()


def test_individual_subdir_and_astrometry_overrides(
    monkeypatch, tmp_path: Path
) -> None:
    _clear_astro_env(monkeypatch)
    server_data = tmp_path / "server_storage"
    custom_raw = tmp_path / "fast_nvme_raw"
    custom_cat_dir = tmp_path / "catalogs_mnt"
    custom_cat_file = custom_cat_dir / "TKS_Conj.xlsx"
    astrometry_indexes = tmp_path / "astrometry_indexes"

    monkeypatch.setenv("ASTRO_DATA_DIR", str(server_data))
    monkeypatch.setenv("ASTRO_RAW_DIR", str(custom_raw))
    monkeypatch.setenv("ASTRO_CATALOGS_DIR", str(custom_cat_dir))
    monkeypatch.setenv("ASTRO_CATALOG_PATH", str(custom_cat_file))
    monkeypatch.setenv("ASTRO_SITE_ELEVATION_M", "1125.5")
    monkeypatch.setenv("ASTROMETRY_INDEX_DIR", str(astrometry_indexes))
    monkeypatch.setenv("ASTROMETRY_SOLVE_FIELD_BIN", "/usr/bin/solve-field")

    cfg = load_config(env_path=tmp_path / "missing.env")

    assert cfg.paths.raw_dir == custom_raw.resolve()
    assert cfg.paths.processed_dir == (server_data / "processed").resolve()
    assert cfg.paths.catalogs_dir == custom_cat_dir.resolve()
    assert cfg.catalog_matching.catalog_path == custom_cat_file.resolve()
    assert cfg.observer.default_elevation_m == 1125.5
    assert cfg.astrometry.index_dir == astrometry_indexes.resolve()
    assert cfg.astrometry.solve_field_bin == "/usr/bin/solve-field"
