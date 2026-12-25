"""FITS image loading, header inspection, and metadata summarization."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.time import Time

DEFAULT_FITS_EXTENSIONS: tuple[str, ...] = (
    ".fit",
    ".fits",
    ".fts",
    ".fits.gz",
    ".fit.fz",
)

# Matches NT or TO tokens preceded by start/digit/separator and followed by end/separator/paren
# (e.g. "T3A4A-005NT (2019_08_06...)", "img_TO.fit"), avoiding accidental matches inside words.
_FILENAME_TRACKING_RE = re.compile(
    r"(?:^|[\d_\-\s])(NT|TO)(?=$|[\s_\-\.\(])",
    re.IGNORECASE,
)

_RADIANS_TO_ARCSEC = 206.26480624709636


class TrackingMode(str, Enum):
    """Telescope tracking mode affecting star vs. target morphology."""

    NO_TRACKING = "NT"  # Sidereal tracking off: stars are streaks, GEO/static targets are points
    TRACKING_ON = "TO"  # Sidereal tracking on: stars are points, moving targets are streaks
    AUTO = "AUTO"  # Default: determine actual tracking state from image elongation analysis


@dataclass(frozen=True)
class TrackingHint:
    """Advisory tracking mode hint inferred from metadata (header > filename > unknown).

    This hint is intentionally non-authoritative so that downstream image analysis
    can confirm it or emit a warning if the image morphology disagrees with a
    potentially mistyped filename.
    """

    mode: TrackingMode | None
    source: str  # "header", "filename", or "unknown"
    raw_value: str | None = None


@dataclass(frozen=True)
class FitsMetadata:
    """Normalized summary of an astronomical FITS image header."""

    path: Path
    file_size_bytes: int
    hdu_index: int
    width: int
    height: int
    x_binning: int
    y_binning: int
    sensor_width: int
    sensor_height: int
    pixel_size_um: float | None
    bitpix: int | None
    date_obs: str | None
    jd: float | None
    jd_mid: float | None
    exptime_s: float | None
    instrument: str | None
    telescope: str | None
    observer: str | None
    object_name: str | None
    filter_name: str | None
    image_type: str | None
    gain: float | None
    readout_mode: str | None
    ccd_temp_c: float | None
    focal_length_mm: float | None
    effective_focal_length_mm: float | None
    focal_length_is_fallback: bool
    aperture_mm: float | None
    estimated_pixel_scale_arcsec: float | None
    ra_str: str | None
    dec_str: str | None
    ra_deg: float | None
    dec_deg: float | None
    airmass: float | None
    site_lat: str | None
    site_lon: str | None
    has_wcs: bool
    tracking_mode: TrackingMode
    tracking_hint: TrackingHint


@dataclass
class FitsImage:
    """Loaded FITS image data together with its raw header and parsed metadata."""

    data: np.ndarray
    header: fits.Header
    metadata: FitsMetadata


def _first_present(header: fits.Header, keys: Sequence[str]) -> Any:
    """Return the first non-empty value found among candidate FITS header keys."""
    for key in keys:
        if key in header:
            val = header[key]
            if val is None:
                continue
            if isinstance(val, str):
                cleaned = val.strip()
                if cleaned:
                    return cleaned
                continue
            return val
    return None


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if np.isfinite(parsed) else None


def _to_int(value: Any, default: int | None = None) -> int | None:
    if value is None or isinstance(value, bool):
        return default
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return default


def _to_str(value: Any) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned if cleaned else None


def _parse_header_tracking_value(value: Any) -> TrackingMode | None:
    if isinstance(value, bool):
        return TrackingMode.TRACKING_ON if value else TrackingMode.NO_TRACKING

    text = _to_str(value)
    if text is None:
        return None

    normalized = text.upper().replace("-", "_").replace(" ", "_")
    if normalized in {"NT", "NO_TRACKING", "NOTRACKING", "OFF", "FALSE", "0", "STATIC"}:
        return TrackingMode.NO_TRACKING
    if normalized in {"TO", "TRACKING_ON", "TRACKING", "SIDEREAL", "ON", "TRUE", "1"}:
        return TrackingMode.TRACKING_ON
    return None


def infer_tracking_hint(file_path: str | Path, header: fits.Header) -> TrackingHint:
    """Infer an advisory tracking hint using precedence: header > filename > unknown."""
    for key in ("TRACKMOD", "TRACKING", "TRKMODE"):
        if key in header:
            raw_val = header[key]
            parsed = _parse_header_tracking_value(raw_val)
            if parsed is not None:
                return TrackingHint(
                    mode=parsed,
                    source="header",
                    raw_value=f"{key}={raw_val}",
                )

    stem = Path(file_path).name
    # Strip compound FITS extensions cleanly before matching
    lower_name = stem.lower()
    for ext in sorted(DEFAULT_FITS_EXTENSIONS, key=len, reverse=True):
        if lower_name.endswith(ext):
            stem = stem[: -len(ext)]
            break

    match = _FILENAME_TRACKING_RE.search(stem)
    if match:
        token = match.group(1).upper()
        mode = TrackingMode.NO_TRACKING if token == "NT" else TrackingMode.TRACKING_ON
        return TrackingHint(mode=mode, source="filename", raw_value=token)

    return TrackingHint(mode=None, source="unknown", raw_value=None)


def _parse_coordinates(
    ra_raw: Any, dec_raw: Any
) -> tuple[str | None, str | None, float | None, float | None]:
    """Parse nominal RA/Dec from either sexagesimal (OBJCTRA/OBJCTDEC) or decimal degrees."""
    ra_str = _to_str(ra_raw)
    dec_str = _to_str(dec_raw)
    if ra_str is None or dec_str is None:
        return ra_str, dec_str, None, None

    try:
        ra_num = _to_float(ra_raw)
        dec_num = _to_float(dec_raw)
        if ra_num is not None and dec_num is not None:
            coord = SkyCoord(ra=ra_num * u.deg, dec=dec_num * u.deg, frame="icrs")
        else:
            coord = SkyCoord(ra_str, dec_str, unit=(u.hourangle, u.deg), frame="icrs")
        return ra_str, dec_str, float(coord.ra.deg), float(coord.dec.deg)
    except Exception:
        return ra_str, dec_str, None, None


def _has_celestial_wcs(header: fits.Header) -> bool:
    """Return True if the header appears to contain a solved celestial WCS."""
    has_ref = "CTYPE1" in header and "CRVAL1" in header and "CRVAL2" in header
    has_scale = any(k in header for k in ("CD1_1", "CDELT1", "PC1_1"))
    return has_ref and has_scale


def find_image_hdu_index(hdul: fits.HDUList) -> int:
    """Locate the first HDU containing 2D (or higher-dimensional) image data.

    Handles both uncompressed PrimaryHDU (.fit/.fits) and compressed CompImageHDU
    (.fit.fz) where image data resides in HDU 1.
    """
    for idx, hdu in enumerate(hdul):
        naxis = _to_int(hdu.header.get("NAXIS"), default=0) or 0
        if naxis >= 2:
            return idx
        # Compressed FITS image HDUs store dimensions in ZNAXIS / ZNAXIS1 / ZNAXIS2
        znaxis = _to_int(hdu.header.get("ZNAXIS"), default=0) or 0
        if znaxis >= 2:
            return idx
    raise ValueError("No 2D image HDU found in FITS file.")


def _compute_jd_and_mid(
    header: fits.Header,
    date_obs: str | None,
    exptime_s: float | None,
) -> tuple[float | None, float | None]:
    """Compute exposure-start JD and mid-exposure JD (jd_mid).

    NOTE: This assumes FITS DATE-OBS and JD record the exposure START time
    (standard MaxIm DL / SBFITSEXT convention observed in our telescope files),
    so ``jd_mid = jd + (exptime_s / 2) / 86400.0``. If future cameras log
    exposure midpoint or end time, this reference convention can be made
    configurable via ``config.yaml``.
    """
    jd = _to_float(_first_present(header, ("JD",)))
    if jd is None:
        mjd = _to_float(_first_present(header, ("MJD-OBS",)))
        if mjd is not None:
            jd = mjd + 2400000.5
    if jd is None and date_obs is not None:
        try:
            jd = float(Time(date_obs, scale="utc").jd)
        except Exception:
            jd = None

    jd_mid: float | None = None
    if jd is not None and exptime_s is not None and exptime_s >= 0:
        jd_mid = jd + (exptime_s / 2.0) / 86400.0
    elif jd is not None:
        jd_mid = jd
    return jd, jd_mid


def _extract_metadata(
    path: Path,
    header: fits.Header,
    hdu_index: int,
    *,
    default_focal_length_mm: float | None,
    min_valid_focal_length_mm: float,
    tracking_mode: TrackingMode,
) -> FitsMetadata:
    width = _to_int(_first_present(header, ("ZNAXIS1", "NAXIS1")), default=0) or 0
    height = _to_int(_first_present(header, ("ZNAXIS2", "NAXIS2")), default=0) or 0
    x_binning = max(1, _to_int(_first_present(header, ("XBINNING", "BINX")), default=1) or 1)
    y_binning = max(1, _to_int(_first_present(header, ("YBINNING", "BINY")), default=1) or 1)

    pixel_size_um = _to_float(_first_present(header, ("XPIXSZ", "PIXSIZE1", "PIXSIZE")))
    bitpix = _to_int(_first_present(header, ("ZBITPIX", "BITPIX")))

    focal_raw = _to_float(_first_present(header, ("FOCALLEN", "FOCALLENGTH")))
    if focal_raw is not None and focal_raw >= min_valid_focal_length_mm:
        effective_focal = focal_raw
        focal_is_fallback = False
    elif default_focal_length_mm is not None and default_focal_length_mm > 0:
        effective_focal = float(default_focal_length_mm)
        focal_is_fallback = True
    else:
        effective_focal = None
        focal_is_fallback = False

    pixel_scale: float | None = None
    if pixel_size_um is not None and pixel_size_um > 0 and effective_focal:
        pixel_scale = round(_RADIANS_TO_ARCSEC * pixel_size_um / effective_focal, 4)

    ra_raw = _first_present(header, ("OBJCTRA", "RA"))
    dec_raw = _first_present(header, ("OBJCTDEC", "DEC"))
    ra_str, dec_str, ra_deg, dec_deg = _parse_coordinates(ra_raw, dec_raw)

    date_obs = _to_str(_first_present(header, ("DATE-OBS", "DATE")))
    exptime_s = _to_float(_first_present(header, ("EXPTIME", "EXPOSURE")))
    jd, jd_mid = _compute_jd_and_mid(header, date_obs, exptime_s)

    tracking_hint = infer_tracking_hint(path, header)

    return FitsMetadata(
        path=path,
        file_size_bytes=path.stat().st_size,
        hdu_index=hdu_index,
        width=width,
        height=height,
        x_binning=x_binning,
        y_binning=y_binning,
        sensor_width=width * x_binning,
        sensor_height=height * y_binning,
        pixel_size_um=pixel_size_um,
        bitpix=bitpix,
        date_obs=date_obs,
        jd=jd,
        jd_mid=jd_mid,
        exptime_s=exptime_s,
        instrument=_to_str(_first_present(header, ("INSTRUME", "CAMERA"))),
        telescope=_to_str(_first_present(header, ("TELESCOP",))),
        observer=_to_str(_first_present(header, ("OBSERVER",))),
        object_name=_to_str(_first_present(header, ("OBJECT",))),
        filter_name=_to_str(_first_present(header, ("FILTER", "FILTER1", "FILTNAM"))),
        image_type=_to_str(_first_present(header, ("IMAGETYP", "OBSTYPE", "FRAME"))),
        gain=_to_float(_first_present(header, ("EGAIN", "GAIN"))),
        readout_mode=_to_str(_first_present(header, ("READOUTM", "READMODE"))),
        ccd_temp_c=_to_float(_first_present(header, ("CCD-TEMP", "SET-TEMP"))),
        focal_length_mm=focal_raw,
        effective_focal_length_mm=effective_focal,
        focal_length_is_fallback=focal_is_fallback,
        aperture_mm=_to_float(_first_present(header, ("APTDIA",))),
        estimated_pixel_scale_arcsec=pixel_scale,
        ra_str=ra_str,
        dec_str=dec_str,
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        airmass=_to_float(_first_present(header, ("AIRMASS",))),
        site_lat=_to_str(_first_present(header, ("SITELAT",))),
        site_lon=_to_str(_first_present(header, ("SITELONG",))),
        has_wcs=_has_celestial_wcs(header),
        tracking_mode=tracking_mode,
        tracking_hint=tracking_hint,
    )


def read_fits_metadata(
    path: str | Path,
    *,
    default_focal_length_mm: float | None = 4000.0,
    min_valid_focal_length_mm: float = 50.0,
    tracking_mode: TrackingMode = TrackingMode.AUTO,
) -> FitsMetadata:
    """Read FITS header metadata without loading pixel arrays into memory."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"FITS file not found: {file_path}")

    with fits.open(file_path, memmap=True) as hdul:
        hdu_index = find_image_hdu_index(hdul)
        header = hdul[hdu_index].header.copy()

    return _extract_metadata(
        file_path,
        header,
        hdu_index,
        default_focal_length_mm=default_focal_length_mm,
        min_valid_focal_length_mm=min_valid_focal_length_mm,
        tracking_mode=tracking_mode,
    )


def load_fits_image(
    path: str | Path,
    *,
    dtype: np.dtype | type | None = np.float32,
    default_focal_length_mm: float | None = 4000.0,
    min_valid_focal_length_mm: float = 50.0,
    tracking_mode: TrackingMode = TrackingMode.AUTO,
) -> FitsImage:
    """Load a FITS image array, raw header, and normalized metadata.

    By default, returns a C-contiguous native-endian ``float32`` array ready for
    ``sep``, ``photutils``, ``scipy``, and ``ccdproc``. Pass ``dtype=None`` to
    preserve the native FITS array dtype.
    """
    file_path = Path(path).expanduser().resolve()
    if not file_path.is_file():
        raise FileNotFoundError(f"FITS file not found: {file_path}")

    with fits.open(file_path, memmap=False) as hdul:
        hdu_index = find_image_hdu_index(hdul)
        hdu = hdul[hdu_index]
        header = hdu.header.copy()
        raw_data = hdu.data
        if raw_data is None:
            raise ValueError(f"HDU {hdu_index} in {file_path} contains no image data.")
        data = (
            np.ascontiguousarray(raw_data, dtype=dtype)
            if dtype is not None
            else np.ascontiguousarray(raw_data)
        )

    metadata = _extract_metadata(
        file_path,
        header,
        hdu_index,
        default_focal_length_mm=default_focal_length_mm,
        min_valid_focal_length_mm=min_valid_focal_length_mm,
        tracking_mode=tracking_mode,
    )
    return FitsImage(data=data, header=header, metadata=metadata)


def _matches_extensions(path: Path, extensions: Sequence[str]) -> bool:
    name_lower = path.name.lower()
    return any(name_lower.endswith(ext.lower()) for ext in extensions)


def scan_fits_directory(
    directory: str | Path,
    *,
    extensions: Sequence[str] = DEFAULT_FITS_EXTENSIONS,
    recursive: bool = False,
    default_focal_length_mm: float | None = 4000.0,
    min_valid_focal_length_mm: float = 50.0,
) -> list[FitsMetadata]:
    """Scan a directory for FITS files and return sorted metadata summaries."""
    target_dir = Path(directory).expanduser().resolve()
    if not target_dir.is_dir():
        raise NotADirectoryError(f"Directory not found: {target_dir}")

    iterator = target_dir.rglob("*") if recursive else target_dir.iterdir()
    fits_files = sorted(
        p for p in iterator if p.is_file() and _matches_extensions(p, extensions)
    )
    return [
        read_fits_metadata(
            fits_file,
            default_focal_length_mm=default_focal_length_mm,
            min_valid_focal_length_mm=min_valid_focal_length_mm,
        )
        for fits_file in fits_files
    ]


def format_metadata_summary(meta: FitsMetadata) -> str:
    """Format a single FitsMetadata object into a human-readable multi-line summary."""
    hint_label = (
        f"{meta.tracking_hint.mode.value} ({meta.tracking_hint.source})"
        if meta.tracking_hint.mode is not None
        else f"none ({meta.tracking_hint.source})"
    )
    focal_note = (
        f"{meta.effective_focal_length_mm:.1f} mm (fallback; header={meta.focal_length_mm})"
        if meta.focal_length_is_fallback and meta.effective_focal_length_mm is not None
        else (f"{meta.effective_focal_length_mm:.1f} mm" if meta.effective_focal_length_mm else "N/A")
    )
    scale_note = (
        f'{meta.estimated_pixel_scale_arcsec:.3f}"/px'
        if meta.estimated_pixel_scale_arcsec is not None
        else "N/A"
    )
    return "\n".join(
        [
            f"File          : {meta.path.name}",
            f"Image / Sensor: {meta.width}x{meta.height} (bin {meta.x_binning}x{meta.y_binning} -> sensor {meta.sensor_width}x{meta.sensor_height})",
            f"Date (UT)     : {meta.date_obs or 'N/A'}",
            f"Exposure      : {f'{meta.exptime_s:.2f} s' if meta.exptime_s is not None else 'N/A'}",
            f"Filter / Type : {meta.filter_name or 'N/A'} | {meta.image_type or 'N/A'}",
            f"Instrument    : {meta.instrument or 'N/A'} (Temp: {f'{meta.ccd_temp_c:.1f} C' if meta.ccd_temp_c is not None else 'N/A'}, Gain: {meta.gain if meta.gain is not None else 'N/A'})",
            f"Optics / Scale: Focal={focal_note} | Scale={scale_note}",
            f"Coords (RA/Dec): {meta.ra_str or 'N/A'} / {meta.dec_str or 'N/A'} (WCS: {'Yes' if meta.has_wcs else 'No'})",
            f"Tracking      : mode={meta.tracking_mode.value} | hint={hint_label}",
        ]
    )


def format_metadata_table(items: Sequence[FitsMetadata]) -> str:
    """Format a sequence of FitsMetadata records into an aligned plain-text table."""
    if not items:
        return "No FITS files found."

    headers = [
        "File",
        "Image",
        "Sensor",
        "Date (UT)",
        "Exp(s)",
        "Filter",
        "Scale(\"/px)",
        "Mode",
        "Hint",
    ]
    rows: list[list[str]] = []
    for meta in items:
        hint_str = (
            f"{meta.tracking_hint.mode.value}({meta.tracking_hint.source})"
            if meta.tracking_hint.mode is not None
            else "-"
        )
        scale_str = (
            f"{meta.estimated_pixel_scale_arcsec:.3f}{'*' if meta.focal_length_is_fallback else ''}"
            if meta.estimated_pixel_scale_arcsec is not None
            else "-"
        )
        rows.append(
            [
                meta.path.name,
                f"{meta.width}x{meta.height}",
                f"{meta.sensor_width}x{meta.sensor_height}",
                meta.date_obs or "-",
                f"{meta.exptime_s:.1f}" if meta.exptime_s is not None else "-",
                meta.filter_name or "-",
                scale_str,
                meta.tracking_mode.value,
                hint_str,
            ]
        )

    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) for i in range(len(headers))
    ]
    header_line = " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep_line = "-+-".join("-" * widths[i] for i in range(len(headers)))
    body_lines = [
        " | ".join(row[i].ljust(widths[i]) for i in range(len(headers))) for row in rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])
