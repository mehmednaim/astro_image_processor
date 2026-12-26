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
