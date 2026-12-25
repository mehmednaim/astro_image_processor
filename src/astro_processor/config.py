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
    calibrated_dir: Path
    processed_dir: Path

    def ensure_directories(self) -> None:
        """Create configured data directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.raw_dir,
            self.calibrated_dir,
            self.processed_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class AstrometryConfig:
    """Configuration for local offline WCS solving via astrometry.net (solve-field)."""

    index_dir: Path
    solve_field_bin: str


@dataclass(frozen=True)
class TelescopeConfig:
    """Default telescope optical parameters used as safe fallbacks."""

    default_focal_length_mm: float
    min_valid_focal_length_mm: float


@dataclass(frozen=True)
class AppConfig:
    """Top-level application configuration."""

    project_root: Path
    paths: PathsConfig
    astrometry: AstrometryConfig
    telescope: TelescopeConfig
    plotting_backend: str
    fits_extensions: tuple[str, ...]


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
    astrometry_cfg: dict[str, Any] = raw_cfg.get("astrometry", {})
    telescope_cfg: dict[str, Any] = raw_cfg.get("telescope", {})
    plotting_cfg: dict[str, Any] = raw_cfg.get("plotting", {})
    fits_cfg: dict[str, Any] = raw_cfg.get("fits", {})

    data_dir_value = _read_env("ASTRO_DATA_DIR") or paths_cfg.get("data_dir", "data")
    data_dir = _resolve_path(data_dir_value, project_root)

    raw_dir = (
        _resolve_path(env_raw, project_root)
        if (env_raw := _read_env("ASTRO_RAW_DIR"))
        else _resolve_path(paths_cfg.get("raw_subdir", "raw"), data_dir)
    )
    calibrated_dir = (
        _resolve_path(env_cal, project_root)
        if (env_cal := _read_env("ASTRO_CALIBRATED_DIR"))
        else _resolve_path(paths_cfg.get("calibrated_subdir", "calibrated"), data_dir)
    )
    processed_dir = (
        _resolve_path(env_proc, project_root)
        if (env_proc := _read_env("ASTRO_PROCESSED_DIR"))
        else _resolve_path(paths_cfg.get("processed_subdir", "processed"), data_dir)
    )

    astrometry_index_value = _read_env("ASTROMETRY_INDEX_DIR") or astrometry_cfg.get(
        "index_dir", "data/astrometry_indexes"
    )
    astrometry_index_dir = _resolve_path(astrometry_index_value, project_root)
    solve_field_bin = _read_env("ASTROMETRY_SOLVE_FIELD_BIN") or astrometry_cfg.get(
        "solve_field_bin", "solve-field"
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

    plotting_backend = _read_env("MPLBACKEND") or plotting_cfg.get("backend", "Agg")

    extensions = tuple(
        fits_cfg.get("extensions", [".fit", ".fits", ".fts", ".fits.gz", ".fit.fz"])
    )

    return AppConfig(
        project_root=project_root,
        paths=PathsConfig(
            data_dir=data_dir,
            raw_dir=raw_dir,
            calibrated_dir=calibrated_dir,
            processed_dir=processed_dir,
        ),
        astrometry=AstrometryConfig(
            index_dir=astrometry_index_dir,
            solve_field_bin=solve_field_bin,
        ),
        telescope=TelescopeConfig(
            default_focal_length_mm=default_focal_length_mm,
            min_valid_focal_length_mm=min_valid_focal_length_mm,
        ),
        plotting_backend=plotting_backend,
        fits_extensions=extensions,
    )
