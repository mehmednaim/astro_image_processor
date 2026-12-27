"""Local offline WCS plate-solving via astrometry.net (solve-field)."""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
import time
import warnings as py_warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import FITSFixedWarning, WCS
from astropy.wcs.utils import proj_plane_pixel_scales

from astro_processor.config import AppConfig, AstrometryConfig
from astro_processor.detector import (
    Detection,
    FrameDetectionResult,
    save_detections_csv,
    save_detections_json,
)
from astro_processor.fits_io import FitsImage, FitsMetadata, TrackingMode
from astro_processor.streak_detector import (
    detect_nt_star_midpoints,
    estimate_expected_streak_length_px,
)

_NON_WCS_HEADER_KEYS: frozenset[str] = frozenset(
    {
        "",
        "SIMPLE",
        "BITPIX",
        "NAXIS",
        "NAXIS1",
        "NAXIS2",
        "EXTEND",
        "BSCALE",
        "BZERO",
        "COMMENT",
        "HISTORY",
        "END",
    }
)


@dataclass(frozen=True)
class WcsSolveResult:
    """Outcome of local astrometry.net WCS plate solving."""

    solved: bool
    wcs: WCS | None
    wcs_header: fits.Header | None
    method: str  # "xyls_directional", "xyls", "image", "existing_header", or "failed"
    center_ra_deg: float | None
    center_dec_deg: float | None
    pixel_scale_arcsec: float | None
    rotation_deg: float | None
    solve_time_s: float
    wcs_header_path: Path | None
    wcs_fits_path: Path | None
    warnings: tuple[str, ...]
    matched_stars: int | None = None
    residual_rms_arcsec: float | None = None
    residual_rms_px: float | None = None
    tweak_order_used: int | None = None
    corr_stars_radec_deg: tuple[tuple[float, float], ...] = ()


def _resolve_solve_field_binary(binary: str) -> str | None:
    candidate = Path(binary).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    return shutil.which(binary)


def _has_index_files(index_dir: Path) -> bool:
    if not index_dir.is_dir():
        return False
    for item in index_dir.iterdir():
        if not item.is_file():
            continue
        lower = item.name.lower()
        if lower.endswith((".fits", ".fit", ".fts")) or lower.startswith("index-"):
            return True
    return False


def select_dynamic_tweak_order(configured_order: int, star_count: int | None) -> int:
    """Cap SIP polynomial distortion order when available star count is low.

    Quadratic (order 2) SIP distortion adds 12 nonlinear terms on top of the 6 linear
    TAN parameters and overfits severely when solved against < 16 stars.
    """
    if configured_order <= 0:
        return 0
    if star_count is None:
        return configured_order
    if star_count < 10:
        return 0
    if star_count < 16:
        return min(configured_order, 1)
    if star_count < 30:
        return min(configured_order, 2)
    return configured_order


def evaluate_corr_quality(
    corr_path: str | Path,
    pixel_scale_arcsec: float | None = None,
) -> tuple[int, float | None, float | None]:
    """Read an astrometry.net ``.corr`` table and return ``(n_matched, rms_arcsec, rms_px)``."""
    cpath = Path(corr_path)
    if not cpath.is_file():
        return 0, None, None

    with fits.open(cpath) as hdul:
        if len(hdul) < 2 or hdul[1].data is None:
            return 0, None, None
        tbl = hdul[1].data
        n_matched = int(len(tbl))
        if n_matched == 0:
            return 0, None, None
        col_map = {name.upper(): name for name in (tbl.columns.names or ())}

        rms_px: float | None = None
        if {"FIELD_X", "FIELD_Y", "INDEX_X", "INDEX_Y"}.issubset(col_map):
            dx = np.asarray(tbl[col_map["FIELD_X"]], dtype=np.float64) - np.asarray(
                tbl[col_map["INDEX_X"]], dtype=np.float64
            )
            dy = np.asarray(tbl[col_map["FIELD_Y"]], dtype=np.float64) - np.asarray(
                tbl[col_map["INDEX_Y"]], dtype=np.float64
            )
            finite_xy = np.isfinite(dx) & np.isfinite(dy)
            if np.any(finite_xy):
                rms_px = float(
                    np.sqrt(np.mean(dx[finite_xy] ** 2 + dy[finite_xy] ** 2))
                )

        rms_arcsec: float | None = None
        if {"FIELD_RA", "FIELD_DEC", "INDEX_RA", "INDEX_DEC"}.issubset(col_map):
            f_ra = np.asarray(tbl[col_map["FIELD_RA"]], dtype=np.float64)
            f_dec = np.asarray(tbl[col_map["FIELD_DEC"]], dtype=np.float64)
            i_ra = np.asarray(tbl[col_map["INDEX_RA"]], dtype=np.float64)
            i_dec = np.asarray(tbl[col_map["INDEX_DEC"]], dtype=np.float64)
            finite_sky = (
                np.isfinite(f_ra)
                & np.isfinite(f_dec)
                & np.isfinite(i_ra)
                & np.isfinite(i_dec)
            )
            if np.any(finite_sky):
                c_field = SkyCoord(
                    ra=f_ra[finite_sky] * u.deg, dec=f_dec[finite_sky] * u.deg
                )
                c_index = SkyCoord(
                    ra=i_ra[finite_sky] * u.deg, dec=i_dec[finite_sky] * u.deg
                )
                sep_arcsec = np.asarray(c_field.separation(c_index).arcsec, dtype=np.float64)
                rms_arcsec = float(np.sqrt(np.mean(sep_arcsec**2)))
        elif (
            rms_px is not None
            and pixel_scale_arcsec is not None
            and pixel_scale_arcsec > 0.0
        ):
            rms_arcsec = float(rms_px * pixel_scale_arcsec)

    return n_matched, rms_arcsec, rms_px


def extract_corr_star_coords(
    corr_path: str | Path,
) -> tuple[tuple[float, float], ...]:
    """Read catalog star coordinates ``(ra_deg, dec_deg)`` from an astrometry.net ``.corr`` table.

    Prefers ``INDEX_RA`` / ``INDEX_DEC`` (catalog coordinates), falling back to
    ``FIELD_RA`` / ``FIELD_DEC`` when index columns are absent. Normalizes RA to ``[0, 360)``.
    """
    cpath = Path(corr_path)
    if not cpath.is_file():
        return ()

    with fits.open(cpath) as hdul:
        if len(hdul) < 2 or hdul[1].data is None:
            return ()
        tbl = hdul[1].data
        if len(tbl) == 0:
            return ()
        col_map = {name.upper(): name for name in (tbl.columns.names or ())}
        if {"INDEX_RA", "INDEX_DEC"}.issubset(col_map):
            ra_col = col_map["INDEX_RA"]
            dec_col = col_map["INDEX_DEC"]
        elif {"FIELD_RA", "FIELD_DEC"}.issubset(col_map):
            ra_col = col_map["FIELD_RA"]
            dec_col = col_map["FIELD_DEC"]
        else:
            return ()

        ras = np.asarray(tbl[ra_col], dtype=np.float64)
        decs = np.asarray(tbl[dec_col], dtype=np.float64)
        finite = np.isfinite(ras) & np.isfinite(decs)
        return tuple(
            (float(ra) % 360.0, float(dec))
            for ra, dec in zip(ras[finite], decs[finite], strict=True)
        )


def write_xy_flux_xyls(
    xs_zero_based: Sequence[float],
    ys_zero_based: Sequence[float],
    fluxes: Sequence[float],
    output_path: str | Path,
) -> int:
    """Write 0-based (x, y) star coordinates and flux weights as a 1-based FITS XYLS table."""
    if not xs_zero_based:
        return 0
    xs = np.array(xs_zero_based, dtype=np.float64) + 1.0
    ys = np.array(ys_zero_based, dtype=np.float64) + 1.0
    fl = np.array(fluxes, dtype=np.float64)

    cols = [
        fits.Column(name="X", format="D", array=xs),
        fits.Column(name="Y", format="D", array=ys),
        fits.Column(name="FLUX", format="D", array=fl),
    ]
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    hdul = fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(cols)])
    hdul.writeto(out, overwrite=True)
    return len(xs)


def write_stars_xyls(
    detections: Sequence[Detection],
    output_path: str | Path,
    *,
    max_stars: int = 120,
    include_unknown: bool = False,
    exclude_near_edge: bool = True,
    exclude_saturated: bool = False,
    image_width: int | None = None,
    image_height: int | None = None,
    edge_margin_x_px: float = 0.0,
    edge_margin_y_px: float = 0.0,
) -> int:
    """Write detected interior star positions to a 1-based FITS XYLS table for solve-field.

    SEP coordinates are 0-based (bottom-left pixel center = 0, 0), whereas
    FITS / astrometry.net XYLS expects 1-based coordinates (center = 1, 1).
    In NT (No Tracking) frames, each interior star streak's centroid corresponds
    to the exact midpoint of the exposure (``jd_mid``); border-clipped streaks are
    excluded via ``exclude_near_edge`` and ``edge_margin_{x,y}_px``.
    """
    allowed = {"star", "unknown"} if include_unknown else {"star"}
    stars: list[Detection] = []
    for det in detections:
        if det.object_class not in allowed:
            continue
        if exclude_near_edge and det.near_edge:
            continue
        if exclude_saturated and det.is_saturated:
            continue
        if (
            image_width is not None
            and image_height is not None
            and (edge_margin_x_px > 0.0 or edge_margin_y_px > 0.0)
        ):
            if (
                det.x < edge_margin_x_px
                or det.x > (image_width - 1 - edge_margin_x_px)
                or det.y < edge_margin_y_px
                or det.y > (image_height - 1 - edge_margin_y_px)
            ):
                continue
        stars.append(det)

    stars.sort(key=lambda d: d.flux, reverse=True)
    if max_stars > 0:
        stars = stars[:max_stars]

    return write_xy_flux_xyls(
        [d.x for d in stars],
        [d.y for d in stars],
        [d.flux for d in stars],
        output_path,
    )


def build_solve_field_command(
    input_path: Path,
    *,
    binary_path: str,
    astrometry_cfg: AstrometryConfig,
    metadata: FitsMetadata,
    config_file: Path,
    out_dir: Path,
    out_prefix: str,
    wcs_path: Path,
    solved_path: Path,
    mode: str,
    corr_path: Path | None = None,
    star_count: int | None = None,
) -> list[str]:
    """Construct a fast, self-contained solve-field CLI invocation."""
    corr_arg = str(corr_path) if corr_path is not None else "none"
    cmd: list[str] = [
        binary_path,
        "--config",
        str(config_file),
        "--dir",
        str(out_dir),
        "--out",
        out_prefix,
        "--wcs",
        str(wcs_path),
        "--solved",
        str(solved_path),
        "--no-plots",
        "--overwrite",
        "--new-fits",
        "none",
        "--corr",
        corr_arg,
        "--match",
        "none",
        "--rdls",
        "none",
        "--index-xyls",
        "none",
    ]

    effective_tweak = select_dynamic_tweak_order(astrometry_cfg.tweak_order, star_count)
    if effective_tweak > 0:
        cmd.extend(["--tweak-order", str(effective_tweak)])
    else:
        cmd.append("--no-tweak")

    if (
        metadata.ra_deg is not None
        and metadata.dec_deg is not None
        and astrometry_cfg.search_radius_deg > 0
    ):
        cmd.extend(
            [
                "--ra",
                f"{metadata.ra_deg:.6f}",
                "--dec",
                f"{metadata.dec_deg:.6f}",
                "--radius",
                f"{astrometry_cfg.search_radius_deg:.4f}",
            ]
        )

    if (
        metadata.estimated_pixel_scale_arcsec is not None
        and metadata.estimated_pixel_scale_arcsec > 0
        and astrometry_cfg.scale_tolerance_pct > 0
    ):
        tol = astrometry_cfg.scale_tolerance_pct / 100.0
        scale_low = max(0.01, metadata.estimated_pixel_scale_arcsec * (1.0 - tol))
        scale_high = metadata.estimated_pixel_scale_arcsec * (1.0 + tol)
        cmd.extend(
            [
                "--scale-units",
                "arcsecperpix",
                "--scale-low",
                f"{scale_low:.4f}",
                "--scale-high",
                f"{scale_high:.4f}",
            ]
        )

    if mode == "xyls":
        cmd.extend(
            [
                "--width",
                str(metadata.width),
                "--height",
                str(metadata.height),
                "--x-column",
                "X",
                "--y-column",
                "Y",
                "--sort-column",
                "FLUX",
            ]
        )
    elif mode == "image":
        if astrometry_cfg.downsample > 1:
            cmd.extend(["--downsample", str(astrometry_cfg.downsample)])
    else:
        raise ValueError(f"Unsupported solve-field mode: {mode!r}")

    cmd.append(str(input_path))
    return cmd


def extract_wcs_metrics(
    wcs: WCS,
    width: int,
    height: int,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Extract frame center (RA, Dec), pixel scale (arcsec/px), and North rotation (deg)."""
    try:
        cx = max(0.0, (width - 1) / 2.0)
        cy = max(0.0, (height - 1) / 2.0)
        ra_c, dec_c = wcs.all_pix2world(cx, cy, 0)
        center_ra = float(ra_c) % 360.0 if np.isfinite(ra_c) else None
        center_dec = float(dec_c) if np.isfinite(dec_c) else None
    except Exception:
        center_ra, center_dec = None, None

    try:
        scales_deg = proj_plane_pixel_scales(wcs.celestial)
        pixel_scale_arcsec = float(np.mean(scales_deg) * 3600.0)
    except Exception:
        pixel_scale_arcsec = None

    try:
        cd = wcs.celestial.pixel_scale_matrix
        rotation_deg = float(math.degrees(math.atan2(cd[0, 1], cd[1, 1])))
    except Exception:
        rotation_deg = None

    return center_ra, center_dec, pixel_scale_arcsec, rotation_deg


def _validate_existing_header_wcs(
    fits_image: FitsImage,
    existing_wcs: WCS,
    detection_result: FrameDetectionResult | None,
) -> tuple[bool, str | None, list[str]]:
    """Verify that a pre-existing FITS header WCS is complete, dimension-matched, and sane.

    Returns ``(is_valid, rejection_reason, advisory_warnings)``.
    """
    hdr = fits_image.header
    meta = fits_image.metadata
    advisories: list[str] = []

    for flag_key in ("WCSVALID", "PLTSOLVD"):
        if flag_key in hdr and hdr[flag_key] is False:
            return False, f"FITS header marks {flag_key}=False (unsolved mount WCS).", advisories

    missing_keys = [k for k in ("CTYPE1", "CTYPE2", "CRPIX1", "CRPIX2") if k not in hdr]
    if missing_keys:
        return (
            False,
            f"Existing header WCS is incomplete (missing {', '.join(missing_keys)}).",
            advisories,
        )

    if "IMAGEW" in hdr and meta.width > 0:
        try:
            img_w = int(round(float(hdr["IMAGEW"])))
            if img_w != meta.width:
                return (
                    False,
                    f"Existing WCS IMAGEW ({img_w}) does not match frame width ({meta.width}).",
                    advisories,
                )
        except (TypeError, ValueError):
            pass

    if "IMAGEH" in hdr and meta.height > 0:
        try:
            img_h = int(round(float(hdr["IMAGEH"])))
            if img_h != meta.height:
                return (
                    False,
                    f"Existing WCS IMAGEH ({img_h}) does not match frame height ({meta.height}).",
                    advisories,
                )
        except (TypeError, ValueError):
            pass

    if meta.width > 0 and meta.height > 0:
        try:
            crpix1 = float(hdr["CRPIX1"])
            crpix2 = float(hdr["CRPIX2"])
            if (
                not np.isfinite(crpix1)
                or not np.isfinite(crpix2)
                or crpix1 < -0.5 * meta.width
                or crpix1 > 1.5 * meta.width
                or crpix2 < -0.5 * meta.height
                or crpix2 > 1.5 * meta.height
            ):
                return (
                    False,
                    f"Existing WCS CRPIX=({crpix1:.1f}, {crpix2:.1f}) lies far outside "
                    f"{meta.width}x{meta.height} image bounds.",
                    advisories,
                )
        except (TypeError, ValueError):
            return False, "Existing WCS CRPIX1/CRPIX2 values are non-numeric.", advisories

    cra, cdec, pscale, _ = extract_wcs_metrics(existing_wcs, meta.width, meta.height)
    if (
        cra is None
        or cdec is None
        or pscale is None
        or not np.isfinite(pscale)
        or pscale <= 0.0
    ):
        return False, "Existing header WCS has degenerate or non-positive pixel scale.", advisories

    if (
        meta.estimated_pixel_scale_arcsec is not None
        and meta.estimated_pixel_scale_arcsec > 0.0
        and not meta.focal_length_is_fallback
    ):
        ratio = pscale / meta.estimated_pixel_scale_arcsec
        if ratio < 0.5 or ratio > 2.0:
            return (
                False,
                f"Existing WCS pixel scale ({pscale:.3f}\"/px) disagrees with optical "
                f"pixel scale ({meta.estimated_pixel_scale_arcsec:.3f}\"/px).",
                advisories,
            )

    is_nt = (
        detection_result is not None
        and detection_result.tracking_mode_detected == TrackingMode.NO_TRACKING
    ) or (
        detection_result is None
        and meta.tracking_hint.mode == TrackingMode.NO_TRACKING
    )
    if is_nt:
        history_text = " ".join(str(x) for x in hdr.get("HISTORY", ()))
        has_midpoint_provenance = "astro_processor" in history_text or any(
            k in hdr for k in ("DATE-AVG", "MJD-AVG", "JD-MID", "JD_MID", "WCS_EPOCH")
        )
        if not has_midpoint_provenance:
            advisories.append(
                f"Pre-existing header WCS on NT frame {meta.path.name} has unverified "
                "exposure epoch (start vs jd_mid); pass force_resolve=True to re-solve on "
                "streak midpoints."
            )

    return True, None, advisories


def _estimate_nt_fallback_margins(
    meta: FitsMetadata,
    detection_result: FrameDetectionResult,
    extra_margin_px: float,
) -> tuple[float, float]:
    """Compute (edge_margin_x_px, edge_margin_y_px) to reject clipped NT streaks in fallback XYLS."""
    expected_len = estimate_expected_streak_length_px(meta)
    if expected_len is None:
        star_as = [
            d.a
            for d in detection_result.detections
            if d.object_class == "star" and d.a > 1.5
        ]
        expected_len = (
            float(max(5.0, math.sqrt(12.0) * float(np.median(star_as))))
            if star_as
            else 25.0
        )
    if meta.width > 0 and meta.height > 0:
        expected_len = float(
            min(expected_len, max(5.0, 0.4 * min(meta.width, meta.height)))
        )
    angle_deg = (
        float(detection_result.dominant_streak_angle_deg)
        if detection_result.dominant_streak_angle_deg is not None
        else 0.0
    )
    angle_rad = math.radians(angle_deg)
    margin_x = abs(0.5 * expected_len * math.cos(angle_rad)) + float(extra_margin_px)
    margin_y = max(
        6.0,
        abs(0.5 * expected_len * math.sin(angle_rad)) + float(extra_margin_px),
    )
    return margin_x, margin_y


def merge_wcs_into_header(
    base_header: fits.Header,
    wcs_header: fits.Header,
) -> fits.Header:
    """Merge solved WCS/SIP keywords from ``wcs_header`` onto a copy of ``base_header``."""
    merged = base_header.copy()
    for card in wcs_header.cards:
        key = card.keyword.strip().upper()
        if key in _NON_WCS_HEADER_KEYS:
            continue
        merged[card.keyword] = (card.value, card.comment)
    merged.add_history("WCS solved locally by astro_processor via astrometry.net")
    return merged


def _persist_wcs_outputs(
    fits_image: FitsImage,
    wcs_header: fits.Header,
    *,
    output_dir: Path | None,
    save_wcs_header: bool,
    save_wcs_fits: bool,
) -> tuple[Path | None, Path | None]:
    if output_dir is None or (not save_wcs_header and not save_wcs_fits):
        return None, None

    out_dir = output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = fits_image.metadata.path.stem

    header_path: Path | None = None
    if save_wcs_header:
        header_path = out_dir / f"{stem}.wcs"
        fits.PrimaryHDU(header=wcs_header).writeto(header_path, overwrite=True)

    fits_path: Path | None = None
    if save_wcs_fits:
        fits_path = out_dir / f"{stem}_wcs.fit"
        merged_header = merge_wcs_into_header(fits_image.header, wcs_header)
        for bad_key in ("BSCALE", "BZERO"):
            merged_header.pop(bad_key, None)
        fits.PrimaryHDU(
            data=np.asarray(fits_image.data, dtype=np.float32), header=merged_header
        ).writeto(fits_path, overwrite=True)

    return header_path, fits_path


def _run_solve_field(cmd: Sequence[str], timeout_s: float) -> tuple[bool, str]:
    """Execute solve-field and return (ok, diagnostic_message)."""
    try:
        proc = subprocess.run(
            list(cmd),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"solve-field timed out after {timeout_s:.1f}s."
    except OSError as exc:
        return False, f"Failed to launch solve-field: {exc}"

    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-3:]
        snippet = " | ".join(line.strip() for line in tail if line.strip())
        return False, f"solve-field exited with code {proc.returncode}: {snippet}"
    return True, ""


def solve_wcs(
    fits_image: FitsImage,
    *,
    detection_result: FrameDetectionResult | None = None,
    astrometry_config: AstrometryConfig | None = None,
    output_dir: str | Path | None = None,
    save_wcs_header: bool | None = None,
    save_wcs_fits: bool | None = None,
    force_resolve: bool = False,
    allow_image_fallback: bool = True,
    emit_warnings: bool = True,
) -> WcsSolveResult:
    """Solve celestial WCS locally using astrometry.net (solve-field).

    Prefers fast XYLS star-list solving when ``detection_result`` provides enough
    detected stars (essential for NT frames where stars are elongated streaks),
    validates solutions via ``.corr`` residuals and geometric checks, and avoids
    unsafe raw ``image2xy`` fallback on confirmed NT frames by default.
    """
    t0 = time.monotonic()
    meta = fits_image.metadata
    cfg = astrometry_config or AstrometryConfig(index_dir=Path("data/astrometry_indexes"))
    persist_header = cfg.save_wcs_header if save_wcs_header is None else save_wcs_header
    persist_fits = cfg.save_wcs_fits if save_wcs_fits is None else save_wcs_fits
    out_root = Path(output_dir) if output_dir is not None else None
    warnings_list: list[str] = []

    def _fail(reason: str) -> WcsSolveResult:
        warnings_list.append(reason)
        if emit_warnings:
            for msg in warnings_list:
                py_warnings.warn(msg, UserWarning, stacklevel=2)
        return WcsSolveResult(
            solved=False,
            wcs=None,
            wcs_header=None,
            method="failed",
            center_ra_deg=None,
            center_dec_deg=None,
            pixel_scale_arcsec=None,
            rotation_deg=None,
            solve_time_s=round(time.monotonic() - t0, 3),
            wcs_header_path=None,
            wcs_fits_path=None,
            warnings=tuple(warnings_list),
        )

    # Validate and reuse existing WCS in FITS header unless caller forces a fresh solve
    if meta.has_wcs and not force_resolve:
        try:
            with py_warnings.catch_warnings():
                py_warnings.simplefilter("ignore", FITSFixedWarning)
                existing_wcs = WCS(fits_image.header)
            if existing_wcs.has_celestial:
                valid_hdr_wcs, reject_reason, advisories = _validate_existing_header_wcs(
                    fits_image, existing_wcs, detection_result
                )
                if valid_hdr_wcs:
                    warnings_list.extend(advisories)
                    if emit_warnings and warnings_list:
                        for msg in warnings_list:
                            py_warnings.warn(msg, UserWarning, stacklevel=2)
                    wcs_hdr = existing_wcs.to_header(relax=True)
                    cra, cdec, pscale, rot = extract_wcs_metrics(
                        existing_wcs, meta.width, meta.height
                    )
                    hdr_path, fits_path = _persist_wcs_outputs(
                        fits_image,
                        wcs_hdr,
                        output_dir=out_root,
                        save_wcs_header=persist_header,
                        save_wcs_fits=persist_fits,
                    )
                    return WcsSolveResult(
                        solved=True,
                        wcs=existing_wcs,
                        wcs_header=wcs_hdr,
                        method="existing_header",
                        center_ra_deg=cra,
                        center_dec_deg=cdec,
                        pixel_scale_arcsec=pscale,
                        rotation_deg=rot,
                        solve_time_s=round(time.monotonic() - t0, 3),
                        wcs_header_path=hdr_path,
                        wcs_fits_path=fits_path,
                        warnings=tuple(warnings_list),
                    )
                warnings_list.append(
                    f"{reject_reason} Attempting fresh astrometry.net solve."
                )
        except Exception as exc:
            warnings_list.append(
                f"Existing header WCS could not be parsed ({exc}); attempting fresh solve."
            )

    binary_path = _resolve_solve_field_binary(cfg.solve_field_bin)
    if binary_path is None:
        return _fail(
            f"astrometry.net executable '{cfg.solve_field_bin}' not found on PATH; "
            "skipping WCS solve (install via 'sudo apt-get install astrometry.net')."
        )

    index_dir = Path(cfg.index_dir).expanduser().resolve()
    if not _has_index_files(index_dir):
        return _fail(
            f"No astrometry.net index files found in ASTROMETRY_INDEX_DIR ({index_dir}); "
            "skipping WCS solve."
        )

    is_nt_detected = (
        detection_result is not None
        and detection_result.tracking_mode_detected == TrackingMode.NO_TRACKING
    )

    with tempfile.TemporaryDirectory(prefix="astro_wcs_") as tmp:
        tmp_dir = Path(tmp)
        tmp_cfg = tmp_dir / "astrometry.cfg"
        tmp_cfg.write_text(
            f"inparallel\nadd_path {index_dir}\nautoindex\n",
            encoding="utf-8",
        )

        # Each attempt is (method_label, cli_mode, input_path, star_count_or_none)
        attempts: list[tuple[str, str, Path, int | None]] = []
        nt_margin_x = 0.0
        nt_margin_y = 0.0

        if detection_result is not None:
            if is_nt_detected and cfg.use_directional_nt_stars:
                mf_res = detect_nt_star_midpoints(
                    fits_image,
                    detection_result,
                    thresh_sigma=cfg.nt_matched_filter_thresh_sigma,
                    edge_margin_extra_px=cfg.nt_edge_margin_extra_px,
                    max_stars=cfg.max_stars_for_xyls,
                )
                nt_margin_x = mf_res.edge_margin_x_px
                nt_margin_y = mf_res.edge_margin_y_px
                if len(mf_res.stars) >= cfg.min_stars_for_xyls:
                    nt_xyls_path = tmp_dir / "stars_nt_directional.xyls"
                    n_dir = write_xy_flux_xyls(
                        [s.x for s in mf_res.stars],
                        [s.y for s in mf_res.stars],
                        [s.peak for s in mf_res.stars],
                        nt_xyls_path,
                    )
                    attempts.append(("xyls_directional", "xyls", nt_xyls_path, n_dir))
            elif is_nt_detected:
                nt_margin_x, nt_margin_y = _estimate_nt_fallback_margins(
                    meta, detection_result, cfg.nt_edge_margin_extra_px
                )

            xyls_path = tmp_dir / "stars.xyls"
            n_stars = write_stars_xyls(
                detection_result.detections,
                xyls_path,
                max_stars=cfg.max_stars_for_xyls,
                include_unknown=(detection_result.tracking_mode_detected is None),
                exclude_near_edge=True,
                image_width=meta.width if is_nt_detected else None,
                image_height=meta.height if is_nt_detected else None,
                edge_margin_x_px=nt_margin_x if is_nt_detected else 0.0,
                edge_margin_y_px=nt_margin_y if is_nt_detected else 0.0,
            )
            if n_stars >= cfg.min_stars_for_xyls:
                attempts.append(("xyls", "xyls", xyls_path, n_stars))
            elif not attempts:
                warnings_list.append(
                    f"Only {n_stars} interior star(s) available for XYLS mode "
                    f"(minimum {cfg.min_stars_for_xyls})."
                )

        can_use_image_fallback = allow_image_fallback and (
            not is_nt_detected or cfg.allow_nt_image_fallback
        )
        if is_nt_detected and allow_image_fallback and not cfg.allow_nt_image_fallback:
            if not attempts:
                warnings_list.append(
                    "Skipping direct image-mode WCS fallback on NT streaked frame "
                    "(raw image2xy locks onto streak endpoints; set allow_nt_image_fallback=True to override)."
                )
        elif not attempts or can_use_image_fallback:
            if meta.path.is_file():
                img_input = meta.path
            else:
                img_input = tmp_dir / "input.fit"
                fits.PrimaryHDU(
                    data=np.asarray(fits_image.data, dtype=np.float32),
                    header=fits_image.header,
                ).writeto(img_input, overwrite=True)
            attempts.append(("image", "image", img_input, None))

        for method_label, cli_mode, input_path, star_count in attempts:
            out_prefix = f"solve_{method_label}"
            wcs_path = tmp_dir / f"{out_prefix}.wcs"
            solved_path = tmp_dir / f"{out_prefix}.solved"
            corr_path = tmp_dir / f"{out_prefix}.corr"
            tweak_used = select_dynamic_tweak_order(cfg.tweak_order, star_count)

            cmd = build_solve_field_command(
                input_path,
                binary_path=binary_path,
                astrometry_cfg=cfg,
                metadata=meta,
                config_file=tmp_cfg,
                out_dir=tmp_dir,
                out_prefix=out_prefix,
                wcs_path=wcs_path,
                solved_path=solved_path,
                mode=cli_mode,
                corr_path=corr_path,
                star_count=star_count,
            )
            ok, diag = _run_solve_field(cmd, timeout_s=cfg.timeout_s)
            if ok and wcs_path.is_file():
                try:
                    wcs_header = fits.getheader(wcs_path)
                    with py_warnings.catch_warnings():
                        py_warnings.simplefilter("ignore", FITSFixedWarning)
                        wcs_obj = WCS(wcs_header)
                    if not wcs_obj.has_celestial:
                        raise ValueError("Solved WCS header has no celestial axes.")
                except Exception as exc:
                    warnings_list.append(
                        f"solve-field ({method_label}) produced an unreadable WCS header: {exc}"
                    )
                    continue

                cra, cdec, pscale, rot = extract_wcs_metrics(
                    wcs_obj, meta.width, meta.height
                )

                # Geometric sanity checks on solved pixel scale and pointing cone
                if pscale is None or not np.isfinite(pscale) or pscale <= 0.0:
                    warnings_list.append(
                        f"WCS QA rejected ({method_label}): invalid solved pixel scale ({pscale})."
                    )
                    continue

                if (
                    meta.estimated_pixel_scale_arcsec is not None
                    and meta.estimated_pixel_scale_arcsec > 0.0
                    and cfg.scale_tolerance_pct > 0.0
                ):
                    tol = cfg.scale_tolerance_pct / 100.0
                    s_low = max(0.01, meta.estimated_pixel_scale_arcsec * (1.0 - tol)) * 0.85
                    s_high = meta.estimated_pixel_scale_arcsec * (1.0 + tol) * 1.15
                    if pscale < s_low or pscale > s_high:
                        warnings_list.append(
                            f"WCS QA rejected ({method_label}): solved pixel scale "
                            f"({pscale:.3f}\"/px) outside expected window "
                            f"[{s_low:.3f}, {s_high:.3f}]\"/px."
                        )
                        continue

                if (
                    meta.ra_deg is not None
                    and meta.dec_deg is not None
                    and cfg.search_radius_deg > 0.0
                    and cra is not None
                    and cdec is not None
                ):
                    c_nom = SkyCoord(ra=meta.ra_deg * u.deg, dec=meta.dec_deg * u.deg)
                    c_sol = SkyCoord(ra=cra * u.deg, dec=cdec * u.deg)
                    fov_rad_deg = (
                        0.5 * math.hypot(meta.width, meta.height) * pscale / 3600.0
                    )
                    max_sep_deg = cfg.search_radius_deg + fov_rad_deg + 0.5
                    sep_deg = float(c_nom.separation(c_sol).deg)
                    if sep_deg > max_sep_deg:
                        warnings_list.append(
                            f"WCS QA rejected ({method_label}): solved center is "
                            f"{sep_deg:.2f} deg from nominal pointing "
                            f"(max allowed {max_sep_deg:.2f} deg)."
                        )
                        continue

                matched_stars: int | None = None
                rms_arcsec: float | None = None
                rms_px: float | None = None
                corr_stars: tuple[tuple[float, float], ...] = ()
                if corr_path.is_file():
                    try:
                        matched_stars, rms_arcsec, rms_px = evaluate_corr_quality(
                            corr_path, pixel_scale_arcsec=pscale
                        )
                        corr_stars = extract_corr_star_coords(corr_path)
                    except Exception as exc:
                        warnings_list.append(
                            f"Could not parse .corr table for ({method_label}): {exc}"
                        )
                    else:
                        if cfg.min_matched_stars > 0 and matched_stars < cfg.min_matched_stars:
                            warnings_list.append(
                                f"WCS QA rejected ({method_label}): only {matched_stars} "
                                f"matched star(s) in .corr (minimum {cfg.min_matched_stars})."
                            )
                            continue
                        if (
                            rms_arcsec is not None
                            and cfg.max_residual_rms_arcsec > 0.0
                            and rms_arcsec > cfg.max_residual_rms_arcsec
                        ):
                            warnings_list.append(
                                f"WCS QA rejected ({method_label}): astrometric residual RMS "
                                f"{rms_arcsec:.2f}\" exceeds max_residual_rms_arcsec "
                                f"({cfg.max_residual_rms_arcsec:.2f}\")."
                            )
                            continue

                hdr_path, fits_path = _persist_wcs_outputs(
                    fits_image,
                    wcs_header,
                    output_dir=out_root,
                    save_wcs_header=persist_header,
                    save_wcs_fits=persist_fits,
                )
                if emit_warnings and warnings_list:
                    for msg in warnings_list:
                        py_warnings.warn(msg, UserWarning, stacklevel=2)
                return WcsSolveResult(
                    solved=True,
                    wcs=wcs_obj,
                    wcs_header=wcs_header,
                    method=method_label,
                    center_ra_deg=cra,
                    center_dec_deg=cdec,
                    pixel_scale_arcsec=pscale,
                    rotation_deg=rot,
                    solve_time_s=round(time.monotonic() - t0, 3),
                    wcs_header_path=hdr_path,
                    wcs_fits_path=fits_path,
                    warnings=tuple(warnings_list),
                    matched_stars=matched_stars,
                    residual_rms_arcsec=(
                        round(rms_arcsec, 4) if rms_arcsec is not None else None
                    ),
                    residual_rms_px=(
                        round(rms_px, 4) if rms_px is not None else None
                    ),
                    tweak_order_used=tweak_used,
                    corr_stars_radec_deg=corr_stars,
                )

            if diag:
                warnings_list.append(f"WCS attempt ({method_label}) failed: {diag}")
            else:
                warnings_list.append(
                    f"WCS attempt ({method_label}) did not converge for {meta.path.name}."
                )

    return _fail(f"Could not solve WCS for {meta.path.name}; continuing without ra_deg/dec_deg.")


def apply_wcs_to_detections(
    detection_result: FrameDetectionResult,
    wcs_result: WcsSolveResult,
) -> FrameDetectionResult:
    """Populate ``ra_deg`` and ``dec_deg`` on every detection using a solved WCS."""
    if not wcs_result.solved or wcs_result.wcs is None:
        merged_warnings = tuple(
            dict.fromkeys([*detection_result.warnings, *wcs_result.warnings])
        )
        return replace(detection_result, warnings=merged_warnings)

    if not detection_result.detections:
        updated_meta = replace(detection_result.metadata, has_wcs=True)
        return replace(detection_result, metadata=updated_meta)

    xs = np.array([d.x for d in detection_result.detections], dtype=np.float64)
    ys = np.array([d.y for d in detection_result.detections], dtype=np.float64)
    # SEP uses 0-based pixel coordinates -> origin=0 aligns with 1-based FITS WCS
    ra_vals, dec_vals = wcs_result.wcs.all_pix2world(xs, ys, 0)

    updated_detections: list[Detection] = []
    for det, ra_v, dec_v in zip(detection_result.detections, ra_vals, dec_vals, strict=True):
        ra_clean = round(float(ra_v) % 360.0, 7) if np.isfinite(ra_v) else None
        dec_clean = round(float(dec_v), 7) if np.isfinite(dec_v) else None
        updated_detections.append(replace(det, ra_deg=ra_clean, dec_deg=dec_clean))

    updated_meta = replace(
        detection_result.metadata,
        has_wcs=True,
        ra_deg=(
            wcs_result.center_ra_deg
            if wcs_result.center_ra_deg is not None
            else detection_result.metadata.ra_deg
        ),
        dec_deg=(
            wcs_result.center_dec_deg
            if wcs_result.center_dec_deg is not None
            else detection_result.metadata.dec_deg
        ),
    )
    merged_warnings = tuple(
        dict.fromkeys([*detection_result.warnings, *wcs_result.warnings])
    )
    return replace(
        detection_result,
        metadata=updated_meta,
        warnings=merged_warnings,
        detections=tuple(updated_detections),
    )


def solve_and_enrich_detections(
    fits_image: FitsImage,
    detection_result: FrameDetectionResult,
    *,
    app_config: AppConfig | None = None,
    save_csv: bool = False,
    save_json: bool = False,
    save_wcs_header: bool | None = None,
    save_wcs_fits: bool | None = None,
    force_resolve: bool = False,
    emit_warnings: bool = True,
) -> tuple[FrameDetectionResult, WcsSolveResult]:
    """Solve WCS for a frame, populate detection sky coordinates, and optionally save outputs."""
    astrometry_cfg = app_config.astrometry if app_config else None
    wcs_out_dir = app_config.paths.wcs_dir if app_config else None

    wcs_res = solve_wcs(
        fits_image,
        detection_result=detection_result,
        astrometry_config=astrometry_cfg,
        output_dir=wcs_out_dir,
        save_wcs_header=save_wcs_header,
        save_wcs_fits=save_wcs_fits,
        force_resolve=force_resolve,
        emit_warnings=emit_warnings,
    )
    enriched = apply_wcs_to_detections(detection_result, wcs_res)

    if save_csv or save_json:
        det_dir = (
            app_config.paths.detections_dir
            if app_config
            else Path("data/processed/detections")
        )
        stem = fits_image.metadata.path.stem
        if save_csv:
            save_detections_csv(enriched, det_dir / f"{stem}_detections.csv")
        if save_json:
            save_detections_json(enriched, det_dir / f"{stem}_detections.json")

    return enriched, wcs_res
