"""Astronomical FITS image processing package."""

from astro_processor.config import (
    AppConfig,
    AstrometryConfig,
    DetectionConfig,
    PathsConfig,
    TelescopeConfig,
    get_project_root,
    load_config,
)
from astro_processor.detector import (
    CSV_COLUMNS,
    Detection,
    FrameDetectionResult,
    detect_fits_file,
    detect_sources,
    save_detections_csv,
    save_detections_json,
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
from astro_processor.preview import save_detection_preview

__all__ = [
    "AppConfig",
    "AstrometryConfig",
    "CSV_COLUMNS",
    "Detection",
    "DetectionConfig",
    "FitsImage",
    "FitsMetadata",
    "FrameDetectionResult",
    "PathsConfig",
    "TelescopeConfig",
    "TrackingHint",
    "TrackingMode",
    "detect_fits_file",
    "detect_sources",
    "format_metadata_summary",
    "format_metadata_table",
    "get_project_root",
    "infer_tracking_hint",
    "load_config",
    "load_fits_image",
    "read_fits_metadata",
    "save_detection_preview",
    "save_detections_csv",
    "save_detections_json",
    "scan_fits_directory",
]
__version__ = "0.1.0"
