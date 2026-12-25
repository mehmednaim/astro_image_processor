"""Astronomical FITS image processing package."""

from astro_processor.config import (
    AppConfig,
    AstrometryConfig,
    PathsConfig,
    TelescopeConfig,
    get_project_root,
    load_config,
)
from astro_processor.fits_io import (
    FitsImage,
    FitsMetadata,
    TrackingHint,
    TrackingMode,
    format_metadata_summary,
    format_metadata_table,
    infer_tracking_hint,
    load_fits_image,
    read_fits_metadata,
    scan_fits_directory,
)

__all__ = [
    "AppConfig",
    "AstrometryConfig",
    "FitsImage",
    "FitsMetadata",
    "PathsConfig",
    "TelescopeConfig",
    "TrackingHint",
    "TrackingMode",
    "format_metadata_summary",
    "format_metadata_table",
    "get_project_root",
    "infer_tracking_hint",
    "load_config",
    "load_fits_image",
    "read_fits_metadata",
    "scan_fits_directory",
]
__version__ = "0.1.0"
