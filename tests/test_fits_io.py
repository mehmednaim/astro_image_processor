"""Unit tests for FITS image loading, header summarization, and tracking hints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astro_processor.fits_io import (
    TrackingMode,
    format_metadata_summary,
    format_metadata_table,
    infer_tracking_hint,
    load_fits_image,
    read_fits_metadata,
    scan_fits_directory,
)


def _write_synthetic_fits(
    path: Path,
    shape: tuple[int, int] = (64, 64),
    header_cards: dict | None = None,
    compressed: bool = False,
) -> Path:
    data = np.arange(shape[0] * shape[1], dtype=np.uint16).reshape(shape)
    header = fits.Header()
    if header_cards:
        for key, value in header_cards.items():
            header[key] = value

    if compressed:
        primary = fits.PrimaryHDU()
        comp = fits.CompImageHDU(data=data, header=header)
        fits.HDUList([primary, comp]).writeto(path, overwrite=True)
    else:
        fits.PrimaryHDU(data=data, header=header).writeto(path, overwrite=True)
    return path


def test_read_binned_old_sensor_and_filename_nt_hint(tmp_path: Path) -> None:
    fits_path = _write_synthetic_fits(
        tmp_path / "T3A4A-005NT (2019_08_06 18_16_22 UTC).fit",
        shape=(128, 128),
        header_cards={
            "DATE-OBS": "2019-08-06T17:52:55",
            "EXPTIME": 5.0,
            "XBINNING": 2,
            "YBINNING": 2,
            "XPIXSZ": 27.0,
            "FILTER": "CLEAR",
            "IMAGETYP": "Light Frame",
            "INSTRUME": "FLI",
            "TELESCOP": "TURKSAT",
            "READOUTM": "2.0 MHz",
            "CCD-TEMP": -20.0,
            "FOCALLEN": 4000.0,
            "APTDIA": 500.0,
            "OBJCTRA": "17 44 25",
            "OBJCTDEC": "-06 12 30",
            "OBJECT": "",
        },
    )

    meta = read_fits_metadata(fits_path)

    assert meta.width == 128
    assert meta.height == 128
    assert meta.x_binning == 2
    assert meta.y_binning == 2
    assert meta.sensor_width == 256
    assert meta.sensor_height == 256
    assert meta.instrument == "FLI"
    assert meta.telescope == "TURKSAT"
    assert meta.object_name is None  # empty string normalized to None
    assert meta.gain is None
    assert meta.readout_mode == "2.0 MHz"
    assert meta.focal_length_is_fallback is False
    assert meta.effective_focal_length_mm == pytest.approx(4000.0)
    assert meta.estimated_pixel_scale_arcsec == pytest.approx(1.3923, abs=1e-3)
    assert meta.ra_deg == pytest.approx(266.1042, abs=1e-3)
    assert meta.dec_deg == pytest.approx(-6.2083, abs=1e-3)
    assert meta.jd is not None
    assert meta.jd_mid == pytest.approx(meta.jd + (5.0 / 2.0) / 86400.0, abs=1e-9)
    assert meta.has_wcs is False

    # Operational default is always AUTO; filename provides an advisory hint only
    assert meta.tracking_mode == TrackingMode.AUTO
    assert meta.tracking_hint.mode == TrackingMode.NO_TRACKING
    assert meta.tracking_hint.source == "filename"
    assert meta.tracking_hint.raw_value == "NT"


def test_placeholder_focal_length_triggers_fallback_and_egain(tmp_path: Path) -> None:
    fits_path = _write_synthetic_fits(
        tmp_path / "T5B-006_5sn__CL.fit",
        shape=(64, 64),
        header_cards={
            "DATE-OBS": "2023-12-20T18:07:53",
            "EXPTIME": 5.0,
            "XBINNING": 1,
            "YBINNING": 1,
            "XPIXSZ": 9.0,
            "FILTER": "Filter 12",
            "IMAGETYP": "Light Frame",
            "INSTRUME": "ASCOM Camera Driver for FLI Kepler",
            "EGAIN": 1.5,
            "CCD-TEMP": -10.0,
            "FOCALLEN": 1.0,  # placeholder value seen in 2023 T5B files
            "APTDIA": 1.0,
            "OBJCTRA": "02 55 47",
            "OBJCTDEC": "-06 20 50",
        },
    )

    meta = read_fits_metadata(
        fits_path, default_focal_length_mm=4000.0, min_valid_focal_length_mm=50.0
    )

    assert meta.gain == pytest.approx(1.5)
    assert meta.focal_length_mm == pytest.approx(1.0)
    assert meta.effective_focal_length_mm == pytest.approx(4000.0)
    assert meta.focal_length_is_fallback is True
    assert meta.estimated_pixel_scale_arcsec == pytest.approx(0.4641, abs=1e-3)
    assert meta.tracking_mode == TrackingMode.AUTO
    assert meta.tracking_hint.mode is None
    assert meta.tracking_hint.source == "unknown"


def test_tracking_hint_precedence_header_over_filename_and_no_false_positives() -> None:
    # Header overrides conflicting filename
    header_override = fits.Header({"TRACKMOD": "TO"})
    hint = infer_tracking_hint(Path("T3A4A-005NT.fit"), header_override)
    assert hint.mode == TrackingMode.TRACKING_ON
    assert hint.source == "header"

    # Filename TO token detected
    hint_to = infer_tracking_hint(
        Path("T3A4A-005TO (2019_08_06 18_16_22 UTC).fit"), fits.Header()
    )
    assert hint_to.mode == TrackingMode.TRACKING_ON
    assert hint_to.source == "filename"

    # Words containing "nt" or "to" inside them must NOT false-trigger
    for safe_name in ("POINTING_001.fit", "PHOTOMETRY_02.fits", "T6A-013.fit"):
        hint_none = infer_tracking_hint(Path(safe_name), fits.Header())
        assert hint_none.mode is None
        assert hint_none.source == "unknown"


def test_load_fits_image_returns_contiguous_float32_and_handles_compressed_fz(
    tmp_path: Path,
) -> None:
    fz_path = _write_synthetic_fits(
        tmp_path / "T6A-013.fit.fz",
        shape=(32, 48),
        header_cards={
            "DATE-OBS": "2026-06-26T18:30:20",
            "EXPTIME": 5.0,
            "FILTER": "CLEAR",
            "CTYPE1": "RA---TAN",
            "CRVAL1": 235.379,
            "CRVAL2": -6.208,
            "CD1_1": -0.000128,
        },
        compressed=True,
    )

    loaded = load_fits_image(fz_path)

    assert loaded.metadata.hdu_index == 1
    assert loaded.data.shape == (32, 48)
    assert loaded.data.dtype == np.float32
    assert loaded.data.flags["C_CONTIGUOUS"] is True
    assert loaded.metadata.width == 48
    assert loaded.metadata.height == 32
    assert loaded.metadata.has_wcs is True


def test_scan_fits_directory_and_formatting(tmp_path: Path) -> None:
    _write_synthetic_fits(
        tmp_path / "img_01_NT.fit",
        shape=(16, 16),
        header_cards={"EXPTIME": 5.0, "FILTER": "CLEAR", "XPIXSZ": 9.0, "FOCALLEN": 4000.0},
    )
    _write_synthetic_fits(
        tmp_path / "img_02.FITS",
        shape=(32, 32),
        header_cards={"EXPTIME": 10.0, "FILTER": "R", "XPIXSZ": 9.0, "FOCALLEN": 1.0},
    )
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")

    results = scan_fits_directory(tmp_path)

    assert [m.path.name for m in results] == ["img_01_NT.fit", "img_02.FITS"]
    table = format_metadata_table(results)
    assert "img_01_NT.fit" in table
    assert "NT(filename)" in table
    assert "0.464*" in table

    summary = format_metadata_summary(results[1])
    assert "fallback; header=1.0" in summary
    assert "mode=AUTO" in summary
