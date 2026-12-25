"""Astronomical FITS image processing package."""

from astro_processor.config import (
    AppConfig,
    AstrometryConfig,
    PathsConfig,
    get_project_root,
    load_config,
)

__all__ = [
    "AppConfig",
    "AstrometryConfig",
    "PathsConfig",
    "get_project_root",
    "load_config",
]
__version__ = "0.1.0"
