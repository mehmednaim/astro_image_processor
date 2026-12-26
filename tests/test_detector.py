"""Unit tests for SEP detection, AUTO tracking verification, CSV/JSON export, and previews."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astro_processor.config import DetectionConfig
from astro_processor.detector import (
    CSV_COLUMNS,
    detect_fits_file,
    detect_sources,
    save_detections_csv,
    save_detections_json,
)
from astro_processor.fits_io import TrackingMode, load_fits_image
from astro_processor.preview import save_detection_preview


def _add_gaussian_point(
    img: np.ndarray, cx: float, cy: float, amp: float, sigma: float = 1.6
) -> None:
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    img += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))


def _add_horizontal_streak(
    img: np.ndarray,
    cx: float,
    cy: float,
    length: float,
    amp: float,
    sigma_y: float = 1.3,
) -> None:
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    dx = np.maximum(0.0, np.abs(xx - cx) - length / 2.0)
    img += amp * np.exp(-(dx**2 + (yy - cy) ** 2) / (2.0 * sigma_y**2))


def _write_synthetic_frame(
    path: Path,
    image: np.ndarray,
    header_cards: dict | None = None,
) -> Path:
    header = fits.Header(
        {
            "DATE-OBS": "2026-06-26T18:30:20",
            "JD": 2461218.2710648146,
            "EXPTIME": 5.0,
            "XBINNING": 1,
            "YBINNING": 1,
            "XPIXSZ": 9.0,
            "FOCALLEN": 4000.0,
            "FILTER": "CLEAR",
            "IMAGETYP": "Light Frame",
        }
    )
    if header_cards:
        for key, value in header_cards.items():
            header[key] = value
    fits.PrimaryHDU(data=image.astype(np.float32), header=header).writeto(
        path, overwrite=True
    )
    return path


def _make_background(shape: tuple[int, int] = (256, 256), seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(loc=1000.0, scale=10.0, size=shape).astype(np.float32)


def test_detect_nt_frame_classifies_points_as_targets_and_rejects_hot_pixels(
    tmp_path: Path,
) -> None:
    img = _make_background((256, 256), seed=1)
    # 6 parallel star streaks
    for cx, cy in [(60, 45), (170, 60), (80, 120), (190, 140), (70, 200), (180, 215)]:
        _add_horizontal_streak(img, cx, cy, length=24.0, amp=600.0)
    # 2 round GEO satellite point targets
    _add_gaussian_point(img, 125.0, 95.0, amp=1500.0, sigma=1.8)
    _add_gaussian_point(img, 132.0, 165.0, amp=1200.0, sigma=1.8)
    # 3 single-pixel hot pixels that must be filtered out
    img[20, 20] += 5000.0
    img[30, 230] += 4500.0
    img[240, 40] += 4000.0

    fits_path = _write_synthetic_frame(tmp_path / "T3A4A-005NT.fit", img)
    loaded = load_fits_image(fits_path)
    result = detect_sources(loaded, config=DetectionConfig())

    assert result.tracking_mode_detected == TrackingMode.NO_TRACKING
    assert result.tracking_confidence >= 0.75
    assert result.warnings == ()
    assert result.target_count == 2
    assert result.star_count == 6
    # All 3 single-pixel hot pixels (npix=9 after 3x3 filter) are rejected by minarea=12
    assert len(result.detections) == 8
    # Even if minarea is lowered to 5, the minor-axis filter (b >= 0.85) rejects them
    permissive_area_result = detect_sources(
        loaded, config=DetectionConfig(min_area_small_sensor=5)
    )
    assert permissive_area_result.filtered_hot_pixel_count >= 3
    assert len(permissive_area_result.detections) == 8

    targets = [d for d in result.detections if d.object_class == "target"]
    assert all(d.shape_class == "point" for d in targets)
    assert all(d.track_id is None for d in targets)
    assert all(d.jd_mid is not None and d.jd is not None and d.jd_mid > d.jd for d in targets)
    assert all(d.x_err is not None and d.x_err > 0 for d in targets)
    assert all(d.y_err is not None and d.y_err > 0 for d in targets)
    # Targets are sorted first by descending flux -> DET_0001 is brightest satellite
    assert targets[0].detection_id == "DET_0001"
    assert targets[0].x == pytest.approx(125.0, abs=0.5)
    assert targets[0].y == pytest.approx(95.0, abs=0.5)


def test_detect_to_frame_classifies_streaks_as_targets(tmp_path: Path) -> None:
    img = _make_background((256, 256), seed=2)
    # 7 round stars
    for cx, cy in [
        (45, 45),
        (120, 50),
        (205, 55),
        (60, 130),
        (195, 135),
        (55, 210),
        (185, 210),
    ]:
        _add_gaussian_point(img, cx, cy, amp=900.0, sigma=1.7)
    # 1 moving target streak
    _add_horizontal_streak(img, 128.0, 128.0, length=26.0, amp=800.0)

    fits_path = _write_synthetic_frame(tmp_path / "T3A4A-005TO.fit", img)
    loaded = load_fits_image(fits_path)
    result = detect_sources(loaded, config=DetectionConfig())

    assert result.tracking_mode_detected == TrackingMode.TRACKING_ON
    assert result.warnings == ()
    assert result.target_count == 1
    assert result.star_count == 7

    target = next(d for d in result.detections if d.object_class == "target")
    assert target.shape_class == "streak"
    assert target.elongation >= 2.0
    assert target.x == pytest.approx(128.0, abs=1.0)
    assert target.y == pytest.approx(128.0, abs=1.0)


def test_conflicting_filename_hint_emits_warning_and_keeps_auto_result(
    tmp_path: Path,
) -> None:
    # Build an NT image (streaked stars + 1 point target) but mislabel filename as TO
    img = _make_background((256, 256), seed=3)
    for cx, cy in [(60, 50), (175, 65), (75, 135), (185, 150), (80, 210)]:
        _add_horizontal_streak(img, cx, cy, length=24.0, amp=650.0)
    _add_gaussian_point(img, 130.0, 110.0, amp=1400.0, sigma=1.8)

    fits_path = _write_synthetic_frame(tmp_path / "MISLABELED-001TO.fit", img)
    loaded = load_fits_image(fits_path)

    with pytest.warns(UserWarning, match="Tracking mode mismatch"):
        result = detect_sources(loaded, config=DetectionConfig(), emit_warnings=True)

    assert result.metadata.tracking_hint.mode == TrackingMode.TRACKING_ON
    assert result.tracking_mode_detected == TrackingMode.NO_TRACKING
    assert len(result.warnings) == 1
    assert "Tracking mode mismatch" in result.warnings[0]
    assert result.target_count == 1


def test_csv_json_export_and_headless_preview_png(tmp_path: Path) -> None:
    img = _make_background((256, 256), seed=4)
    for cx, cy in [(65, 50), (180, 70), (70, 145), (185, 195)]:
        _add_horizontal_streak(img, cx, cy, length=24.0, amp=650.0)
    _add_gaussian_point(img, 128.0, 120.0, amp=1400.0, sigma=1.8)

    fits_path = _write_synthetic_frame(tmp_path / "T6A-999.fit", img)
    det_dir = tmp_path / "detections"
    result = detect_fits_file(
        fits_path, save_csv=True, save_json=True, output_dir=det_dir
    )

    csv_path = det_dir / "T6A-999_detections.csv"
    json_path = det_dir / "T6A-999_detections.json"
    assert csv_path.is_file()
    assert json_path.is_file()

    # Validate CSV header & row schema
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == len(result.detections)
    assert rows[0]["class"] == "target"
    assert rows[0]["track_id"] == ""
    assert rows[0]["tracking_mode_detected"] == "NT"
    assert float(rows[0]["jd_mid"]) > float(rows[0]["jd"])
    assert float(rows[0]["x_err"]) > 0.0

    # Validate JSON structure
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    assert payload["tracking_mode_detected"] == "NT"
    assert payload["counts"]["targets"] == 1
    assert payload["counts"]["stars"] == 4
    assert len(payload["detections"]) == 5

    # Explicit save helpers + headless Agg PNG preview
    loaded = load_fits_image(fits_path)
    png_path = save_detection_preview(
        loaded, result, tmp_path / "previews" / "T6A-999_preview.png", dpi=100
    )
    assert png_path.is_file()
    # Verify PNG magic bytes
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Also test direct CSV/JSON helper return paths
    assert save_detections_csv(result, tmp_path / "custom.csv").is_file()
    assert save_detections_json(result, tmp_path / "custom.json").is_file()


def test_calibrated_vs_raw_thresh_selection_and_override(tmp_path: Path) -> None:
    img = _make_background((256, 256), seed=5)
    for cx, cy in [(60, 50), (175, 65), (75, 140), (185, 195)]:
        _add_horizontal_streak(img, cx, cy, length=24.0, amp=600.0)
    _add_gaussian_point(img, 128.0, 120.0, amp=1200.0, sigma=1.8)

    raw_path = _write_synthetic_frame(tmp_path / "raw_frame.fit", img)
    cal_path = _write_synthetic_frame(
        tmp_path / "cal_frame.fit", img, header_cards={"CALSTAT": "BDF"}
    )

    raw_res = detect_sources(load_fits_image(raw_path), config=DetectionConfig())
    cal_res = detect_sources(load_fits_image(cal_path), config=DetectionConfig())
    override_res = detect_sources(
        load_fits_image(cal_path), config=DetectionConfig(), thresh_sigma=4.2
    )

    assert raw_res.is_calibrated is False
    assert raw_res.thresh_sigma_used == pytest.approx(3.5)
    assert cal_res.is_calibrated is True
    assert cal_res.thresh_sigma_used == pytest.approx(2.0)
    assert override_res.is_calibrated is True
    assert override_res.thresh_sigma_used == pytest.approx(4.2)
    assert override_res.to_dict()["thresh_sigma_used"] == pytest.approx(4.2)


def test_nan_inf_masking_and_edge_saturation_flags(tmp_path: Path) -> None:
    img = _make_background((256, 256), seed=9)
    # 5 clean interior round stars + 1 saturated round star peaking at 65535 ADU
    for cx, cy in [(60, 60), (190, 65), (65, 190), (190, 195), (128, 80)]:
        _add_gaussian_point(img, cx, cy, amp=1100.0, sigma=1.7)
    _add_gaussian_point(img, 128.0, 180.0, amp=65000.0, sigma=2.0)
    img = np.clip(img, 0.0, 65535.0)

    # 1 edge-clipped TO target streak right against the right border (x ~ 247)
    _add_horizontal_streak(img, 248.0, 130.0, length=28.0, amp=900.0)

    # Inject NaN and +/-Inf defective pixels and a dead NaN patch
    img[15:18, 15:18] = np.nan
    img[100, 30] = np.inf
    img[220, 220] = -np.inf

    fits_path = _write_synthetic_frame(
        tmp_path / "edge_sat_TO.fit",
        img,
        header_cards={"TIMESYS": "TAI", "SATURATE": 64000.0},
    )
    loaded = load_fits_image(fits_path)
    res = detect_sources(loaded, config=DetectionConfig(), emit_warnings=False)

    assert res.nonfinite_pixel_count == 11
    assert res.tracking_mode_detected == TrackingMode.TRACKING_ON
    assert all(d.timesys == "TAI" for d in res.detections)

    # Clipped target streak near x~248 must be flagged near_edge=True
    targets = [d for d in res.detections if d.object_class == "target"]
    assert len(targets) == 1
    assert targets[0].near_edge is True
    assert targets[0].edge_distance_px is not None and targets[0].edge_distance_px < 15.0

    # Interior stars must have near_edge=False, and only the 65535 ADU star has is_saturated=True
    stars = [d for d in res.detections if d.object_class == "star"]
    assert len(stars) == 6
    assert all(d.near_edge is False for d in stars)
    sat_stars = [d for d in stars if d.is_saturated]
    unsat_stars = [d for d in stars if not d.is_saturated]
    assert len(sat_stars) == 1
    assert len(unsat_stars) == 5
    assert sat_stars[0].y == pytest.approx(180.0, abs=1.0)

