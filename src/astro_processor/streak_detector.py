"""Directional matched-filter star streak midpoint extractor for NT (No Tracking) frames.

In sidereal-off (NT) observations, stars drift across the sensor during the exposure,
forming parallel streaks whose length is determined by exposure duration, declination,
and pixel scale. Convolving the background-subtracted image with a matched 2D streak
kernel boosts faint-streak SNR by ~sqrt(L), collapses each streak to a sharp peak at
its exact mid-exposure position (``jd_mid``), and allows excluding edge-clipped streaks
whose centroids would otherwise bias astrometry.net WCS quads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import sep
from scipy.ndimage import rotate
from scipy.signal import fftconvolve

from astro_processor.detector import FrameDetectionResult
from astro_processor.fits_io import FitsImage, FitsMetadata

SIDEREAL_RATE_ARCSEC_PER_SEC: float = 15.041067


@dataclass(frozen=True)
class StreakStarMidpoint:
    """Detected star streak midpoint at exposure center (``jd_mid``) for WCS XYLS."""

    x: float
    y: float
    flux: float
    peak: float
    snr: float
    npix: int


@dataclass(frozen=True)
class DirectionalStreakResult:
    """Output of directional matched-filter star extraction on an NT frame."""

    expected_length_px: float
    angle_deg: float
    edge_margin_x_px: float
    edge_margin_y_px: float
    matched_filter_rms: float
    stars: tuple[StreakStarMidpoint, ...]
    edge_clipped_count: int


def estimate_expected_streak_length_px(metadata: FitsMetadata) -> float | None:
    """Estimate sidereal star streak length in pixels from exposure, declination, and scale."""
    scale = metadata.estimated_pixel_scale_arcsec
    exptime = metadata.exptime_s
    if scale is None or scale <= 0 or exptime is None or exptime <= 0:
        return None
    dec_rad = math.radians(metadata.dec_deg) if metadata.dec_deg is not None else 0.0
    length_px = SIDEREAL_RATE_ARCSEC_PER_SEC * exptime * abs(math.cos(dec_rad)) / scale
    max_sensible = max(5.0, 0.5 * float(max(metadata.width, metadata.height, 10)))
    return float(min(max(length_px, 5.0), max_sensible))


def _fallback_streak_length_from_detections(
    detection_result: FrameDetectionResult,
) -> float | None:
    """Estimate streak length from SEP semi-major axes (L ≈ sqrt(12) * a for a uniform trail)."""
    star_as = [
        d.a for d in detection_result.detections if d.object_class == "star" and d.a > 1.5
    ]
    if not star_as:
        return None
    return float(max(5.0, math.sqrt(12.0) * float(np.median(star_as))))


def build_streak_matched_kernel(
    length_px: float,
    *,
    sigma_perp: float = 1.2,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """Build an L2-normalized 2D matched-filter kernel for a sidereal star streak.

    The kernel is a uniform trail of ``length_px`` along the drift axis with a Gaussian
    cross-section of width ``sigma_perp``, rotated by ``angle_deg`` (CCW from +X).
    """
    length_int = max(5, int(round(length_px)) | 1)
    sigma = max(0.5, float(sigma_perp))
    half_y = max(2, int(math.ceil(3.0 * sigma)))
    y = np.arange(2 * half_y + 1, dtype=np.float32) - float(half_y)
    prof_y = np.exp(-0.5 * (y / sigma) ** 2)
    kernel = np.outer(prof_y, np.ones(length_int, dtype=np.float32))

    if abs(angle_deg) > 0.15:
        kernel = rotate(
            kernel,
            angle=float(angle_deg),
            reshape=True,
            order=1,
            mode="constant",
            cval=0.0,
        )
    kernel = np.maximum(kernel, 0.0)
    l2_norm = float(np.sqrt(np.sum(kernel**2)))
    if l2_norm > 0.0:
        kernel /= l2_norm
    return kernel.astype(np.float32)


def detect_nt_star_midpoints(
    fits_image: FitsImage,
    detection_result: FrameDetectionResult,
    *,
    thresh_sigma: float = 5.0,
    edge_margin_extra_px: float = 4.0,
    bkg_box_size: int = 64,
    bkg_filter_size: int = 3,
    max_stars: int = 120,
) -> DirectionalStreakResult:
    """Extract interior star-streak midpoints on an NT frame for accurate WCS solving.

    Steps:
    1. Subtract 2D SEP background and mask detected round point targets (satellites)
       so they never leak into the star catalog.
    2. Convolve with a physics-matched 2D streak kernel aligned to the dominant drift
       angle, boosting faint-streak SNR and centering each streak on ``jd_mid``.
    3. Extract peaks via SEP and discard any streak within ``L/2 + edge_margin_extra_px``
       of the sensor borders so truncated streaks cannot corrupt WCS quads.
    """
    meta = fits_image.metadata
    data = np.ascontiguousarray(fits_image.data, dtype=np.float32)
    height, width = data.shape[:2]

    expected_len = estimate_expected_streak_length_px(meta)
    if expected_len is None:
        expected_len = _fallback_streak_length_from_detections(detection_result) or 25.0
    # Clamp length safely for small synthetic test images
    expected_len = float(min(expected_len, max(5.0, 0.4 * min(width, height))))

    angle_deg = (
        float(detection_result.dominant_streak_angle_deg)
        if detection_result.dominant_streak_angle_deg is not None
        else 0.0
    )

    bw = min(bkg_box_size, max(8, width // 4))
    bh = min(bkg_box_size, max(8, height // 4))
    fw = min(bkg_filter_size, max(1, (width // bw) | 1))
    fh = min(bkg_filter_size, max(1, (height // bh) | 1))

    sep.set_extract_pixstack(1_000_000)
    bkg = sep.Background(data, bw=bw, bh=bh, fw=fw, fh=fh)
    sub = (data - bkg.back()).astype(np.float32)

    # Mask known round point targets (GEO satellites) so they do not spawn star peaks
    targets = [d for d in detection_result.detections if d.object_class == "target"]
    is_large_sensor = max(width, height) >= 2048
    base_mask_r = 14.0 if is_large_sensor else 7.0
    sub_masked = sub.copy()
    if targets:
        yy, xx = np.ogrid[:height, :width]
        for pt in targets:
            rad = min(28.0, max(base_mask_r, 3.0 * max(pt.a, pt.b)))
            sub_masked[(xx - pt.x) ** 2 + (yy - pt.y) ** 2 <= (2.0 * rad) ** 2] = 0.0

    sigma_perp = 2.5 if is_large_sensor else 1.2
    kernel = build_streak_matched_kernel(
        expected_len, sigma_perp=sigma_perp, angle_deg=angle_deg
    )
    # Correlation == convolution with flipped kernel
    mf = fftconvolve(sub_masked, kernel[::-1, ::-1], mode="same").astype(np.float32)

    med = float(np.median(mf))
    mf_sub = np.ascontiguousarray(mf - med, dtype=np.float32)
    mad_rms = float(1.4826 * np.median(np.abs(mf_sub)))
    if not np.isfinite(mad_rms) or mad_rms <= 1e-6:
        std_val = float(np.std(mf_sub))
        mad_rms = std_val if np.isfinite(std_val) and std_val > 1e-6 else 0.0

    angle_rad = math.radians(angle_deg)
    edge_margin_x = abs(0.5 * expected_len * math.cos(angle_rad)) + float(
        edge_margin_extra_px
    )
    edge_margin_y = max(
        max(6.0, 3.0 * sigma_perp),
        abs(0.5 * expected_len * math.sin(angle_rad)) + float(edge_margin_extra_px),
    )

    if mad_rms <= 0.0:
        return DirectionalStreakResult(
            expected_length_px=expected_len,
            angle_deg=angle_deg,
            edge_margin_x_px=edge_margin_x,
            edge_margin_y_px=edge_margin_y,
            matched_filter_rms=0.0,
            stars=(),
            edge_clipped_count=0,
        )

    minarea = 15 if is_large_sensor else 6
    objs = sep.extract(
        mf_sub,
        thresh=float(thresh_sigma),
        err=mad_rms,
        minarea=minarea,
        filter_kernel=None,
        deblend_nthresh=32,
        deblend_cont=0.01,
    )

    interior: list[StreakStarMidpoint] = []
    edge_clipped = 0
    for obj in objs:
        x = float(obj["x"])
        y = float(obj["y"])
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        # Exclude any residual peak sitting on a masked point target
        if any(math.hypot(x - p.x, y - p.y) <= base_mask_r * 1.5 for p in targets):
            continue
        if (
            x < edge_margin_x
            or x > (width - 1 - edge_margin_x)
            or y < edge_margin_y
            or y > (height - 1 - edge_margin_y)
        ):
            edge_clipped += 1
            continue
        peak = float(obj["peak"])
        flux = float(obj["flux"])
        if peak <= 0.0 or flux <= 0.0:
            continue
        snr = peak / mad_rms
        interior.append(
            StreakStarMidpoint(
                x=x,
                y=y,
                flux=flux,
                peak=peak,
                snr=snr,
                npix=int(obj["npix"]),
            )
        )

    # Sort by matched-filter peak SNR (directly reflects integrated trail flux without blend bias)
    interior.sort(key=lambda s: s.peak, reverse=True)
    if max_stars > 0:
        interior = interior[:max_stars]

    return DirectionalStreakResult(
        expected_length_px=expected_len,
        angle_deg=angle_deg,
        edge_margin_x_px=edge_margin_x,
        edge_margin_y_px=edge_margin_y,
        matched_filter_rms=mad_rms,
        stars=tuple(interior),
        edge_clipped_count=edge_clipped,
    )
