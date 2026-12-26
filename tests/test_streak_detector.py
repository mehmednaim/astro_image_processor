"""Unit tests for directional matched-filter NT star streak midpoint detection."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astro_processor.config import DetectionConfig
from astro_processor.detector import detect_sources
from astro_processor.fits_io import TrackingMode, load_fits_image
from astro_processor.streak_detector import (
    build_streak_matched_kernel,
    detect_nt_star_midpoints,
    estimate_expected_streak_length_px,
)


def _add_streak(
    img: np.ndarray,
    cx: float,
    cy: float,
    length: float,
    amp: float,
    sigma_y: float = 1.2,
) -> None:
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    dx = np.maximum(0.0, np.abs(xx - cx) - length / 2.0)
    img += amp * np.exp(-(dx**2 + (yy - cy) ** 2) / (2.0 * sigma_y**2))


def _add_point(
    img: np.ndarray, cx: float, cy: float, amp: float, sigma: float = 1.6
) -> None:
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    img += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))


def _write_nt_fits(path: Path, data: np.ndarray, *, exptime: float = 5.0) -> Path:
    header = fits.Header(
        {
            "DATE-OBS": "2019-08-06T17:52:55",
            "JD": 2458702.2450810187,
            "EXPTIME": exptime,
            "XBINNING": 2,
            "YBINNING": 2,
            "XPIXSZ": 27.0,
            "FOCALLEN": 4000.0,
            "FILTER": "CLEAR",
            "IMAGETYP": "Light Frame",
            "OBJCTRA": "17 44 25",
            "OBJCTDEC": "-06 12 30",
            "CALSTAT": "BDF",
        }
    )
    fits.PrimaryHDU(data=data.astype(np.float32), header=header).writeto(
        path, overwrite=True
    )
    return path


def test_estimate_expected_streak_length_and_l2_kernel(tmp_path: Path) -> None:
    fits_path = _write_nt_fits(tmp_path / "T3A4A-005NT.fit", np.zeros((512, 512), dtype=np.float32))
    img = load_fits_image(fits_path)

    expected = estimate_expected_streak_length_px(img.metadata)
    assert expected is not None
    # 15.041 * 5.0 * cos(-6.2 deg) / 1.3923 ≈ 53.7 px
    assert expected == pytest.approx(53.7, abs=0.5)

    kernel = build_streak_matched_kernel(53.7, sigma_perp=1.2, angle_deg=1.5)
    assert kernel.dtype == np.float32
    assert float(np.sqrt(np.sum(kernel**2))) == pytest.approx(1.0, abs=1e-4)
    assert np.all(kernel >= 0.0)


def test_detect_nt_star_midpoints_recovers_faint_streaks_excludes_edges_and_masks_satellites(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(7)
    img = rng.normal(loc=500.0, scale=10.0, size=(512, 512)).astype(np.float32)

    # 5 bright interior horizontal star streaks (54 px long)
    bright_centers = [
        (120.0, 90.0),
        (360.0, 110.0),
        (160.0, 260.0),
        (370.0, 310.0),
        (240.0, 420.0),
    ]
    for cx, cy in bright_centers:
        _add_streak(img, cx, cy, length=54.0, amp=120.0)

    # 3 very faint interior horizontal star streaks (peak only ~1.5 sigma -> invisible to raw SEP,
    # but strong ~10+ sigma after 54px matched filtering!)
    faint_centers = [
        (140.0, 175.0),
        (340.0, 200.0),
        (270.0, 360.0),
    ]
    for cx, cy in faint_centers:
        _add_streak(img, cx, cy, length=54.0, amp=16.0)

    # 2 edge-clipped bright streaks touching left & right borders (must be excluded!)
    _add_streak(img, 12.0, 200.0, length=54.0, amp=150.0)
    _add_streak(img, 498.0, 350.0, length=54.0, amp=150.0)

    # 2 bright round GEO satellite targets in the center (must be masked out!)
    sat_centers = [(255.0, 240.0), (265.0, 275.0)]
    for sx, sy in sat_centers:
        _add_point(img, sx, sy, amp=1200.0, sigma=1.6)

    fits_path = _write_nt_fits(tmp_path / "T3A4A-005NT_cal.fit", img)
    loaded = load_fits_image(fits_path)
    base_det = detect_sources(loaded, config=DetectionConfig(), emit_warnings=False)
    assert base_det.tracking_mode_detected == TrackingMode.NO_TRACKING

    mf_res = detect_nt_star_midpoints(
        loaded,
        base_det,
        thresh_sigma=5.0,
        edge_margin_extra_px=4.0,
    )

    assert mf_res.edge_clipped_count >= 2
    assert len(mf_res.stars) >= len(bright_centers) + len(faint_centers)

    # Bright interior stars must achieve sub-pixel (< 1.0 px) midpoint accuracy
    for tx, ty in bright_centers:
        nearest = min(math.hypot(s.x - tx, s.y - ty) for s in mf_res.stars)
        assert nearest < 1.0, f"Expected bright star near ({tx}, {ty}), nearest was {nearest:.2f} px"

    # Ultra-faint (1.6-sigma per pixel) streaks must be recovered near their true midpoints
    for tx, ty in faint_centers:
        nearest = min(math.hypot(s.x - tx, s.y - ty) for s in mf_res.stars)
        assert nearest < 6.0, f"Expected faint star near ({tx}, {ty}), nearest was {nearest:.2f} px"

    # Neither satellite target should appear in the star midpoint list
    for sx, sy in sat_centers:
        nearest_sat = min(math.hypot(s.x - sx, s.y - sy) for s in mf_res.stars)
        assert nearest_sat > 10.0

    # No returned star should lie inside the edge-clipping exclusion margin
    for s in mf_res.stars:
        assert mf_res.edge_margin_x_px <= s.x <= (511.0 - mf_res.edge_margin_x_px)
        assert mf_res.edge_margin_y_px <= s.y <= (511.0 - mf_res.edge_margin_y_px)


def _add_tilted_streak(
    img: np.ndarray,
    cx: float,
    cy: float,
    length: float,
    angle_deg: float,
    amp: float,
    sigma_perp: float = 1.2,
) -> None:
    """Render an analytic tilted trail at ``angle_deg`` (+X toward +Y row index)."""
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]].astype(np.float32)
    theta = math.radians(angle_deg)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    u = (xx - cx) * cos_t + (yy - cy) * sin_t
    v = -(xx - cx) * sin_t + (yy - cy) * cos_t
    du = np.maximum(0.0, np.abs(u) - 0.5 * length)
    img += (amp * np.exp(-(du**2 + v**2) / (2.0 * sigma_perp**2))).astype(np.float32)


def _kernel_moment_angle_deg(kernel: np.ndarray) -> float:
    yy, xx = np.indices(kernel.shape, dtype=np.float64)
    w = kernel.astype(np.float64) / float(np.sum(kernel))
    cx = float(np.sum(w * xx))
    cy = float(np.sum(w * yy))
    mxx = float(np.sum(w * (xx - cx) ** 2))
    myy = float(np.sum(w * (yy - cy) ** 2))
    mxy = float(np.sum(w * (xx - cx) * (yy - cy)))
    return 0.5 * math.degrees(math.atan2(2.0 * mxy, mxx - myy))


@pytest.mark.parametrize("angle_deg", [30.0, 45.0, -30.0, 10.0, 33.0])
def test_tilted_streak_kernel_orientation_odd_dimensions_and_subpixel_centering(
    tmp_path: Path,
    angle_deg: float,
) -> None:
    kernel = build_streak_matched_kernel(53.7, sigma_perp=1.2, angle_deg=angle_deg)
    # Guaranteed odd dimensions and exact central symmetry (eliminates 0.5 px FFT phase shift)
    assert kernel.shape[0] % 2 == 1
    assert kernel.shape[1] % 2 == 1
    assert np.allclose(kernel, kernel[::-1, ::-1], atol=1e-6)
    assert _kernel_moment_angle_deg(kernel) == pytest.approx(angle_deg, abs=0.6)

    # Full end-to-end midpoint accuracy test at 30 deg and 45 deg with fractional pixel centers
    if angle_deg in (30.0, 45.0):
        img = np.full((512, 512), 500.0, dtype=np.float32)
        true_centers = [
            (150.35, 130.65),
            (350.20, 140.80),
            (160.75, 340.25),
            (345.40, 355.60),
            (255.15, 250.85),
        ]
        for cx, cy in true_centers:
            _add_tilted_streak(img, cx, cy, length=53.7, angle_deg=angle_deg, amp=200.0)

        fits_path = _write_nt_fits(tmp_path / f"tilted_{int(angle_deg)}_NT.fit", img)
        loaded = load_fits_image(fits_path)
        det_res = detect_sources(loaded, config=DetectionConfig(), emit_warnings=False)
        assert det_res.dominant_streak_angle_deg == pytest.approx(angle_deg, abs=1.0)

        mf_res = detect_nt_star_midpoints(loaded, det_res, thresh_sigma=5.0)
        assert len(mf_res.stars) == len(true_centers)
        for tx, ty in true_centers:
            best = min(mf_res.stars, key=lambda s: math.hypot(s.x - tx, s.y - ty))
            err = math.hypot(best.x - tx, best.y - ty)
            assert err < 0.20, (
                f"Angle {angle_deg} deg midpoint shift too large: {err:.3f} px "
                f"(got ({best.x:.3f}, {best.y:.3f}) vs ({tx}, {ty}))"
            )


def test_nt_star_midpoints_excludes_streaks_intersecting_target_mask_and_handles_nan_inf(
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(19)
    img = rng.normal(loc=500.0, scale=10.0, size=(512, 512)).astype(np.float32)

    clean_stars = [(140.0, 120.0), (360.0, 130.0), (150.0, 370.0), (360.0, 380.0)]
    for cx, cy in clean_stars:
        _add_streak(img, cx, cy, length=54.0, amp=150.0)

    # Bright GEO satellite target at (255, 244) with a faint (1.4-sigma/px) background star
    # streak at (235, 251) whose right half passes through the satellite's circular mask:
    # raw SEP detects the bright round satellite as target_count == 1, matched filtering
    # boosts the notched faint streak above 5-sigma, and _streak_intersects_target_mask rejects it!
    _add_point(img, 255.0, 244.0, amp=1500.0, sigma=1.6)
    _add_streak(img, 235.0, 251.0, length=54.0, amp=14.0)

    # Inject NaN and Inf bad pixels that would otherwise poison fftconvolve
    img[50, 50] = np.nan
    img[200, 300] = np.inf
    img[410, 100] = -np.inf

    fits_path = _write_nt_fits(tmp_path / "nan_mask_NT.fit", img)
    loaded = load_fits_image(fits_path)
    det_res = detect_sources(loaded, config=DetectionConfig(), emit_warnings=False)
    assert det_res.target_count == 1

    mf_res = detect_nt_star_midpoints(loaded, det_res, thresh_sigma=5.0)
    assert mf_res.matched_filter_rms > 0.0
    assert mf_res.target_masked_count >= 1
    assert len(mf_res.stars) == len(clean_stars)
    for tx, ty in clean_stars:
        assert min(math.hypot(s.x - tx, s.y - ty) for s in mf_res.stars) < 1.0
    # Verify the target-grazing streak near (245, 250) was excluded
    assert all(math.hypot(s.x - 245.0, s.y - 250.0) > 30.0 for s in mf_res.stars)
