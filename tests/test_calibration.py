"""Unit tests for optional ccdproc Bias/Dark/Flat calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astro_processor.calibration import (
    calibrate_fits_image,
    classify_calibration_frame,
)
from astro_processor.config import CalibrationConfig
from astro_processor.fits_io import load_fits_image, read_fits_metadata


def _write_fits(
    path: Path,
    data: np.ndarray,
    *,
    imagetyp: str,
    exptime: float,
    date_obs: str,
    filter_name: str = "",
    instrument: str = "FLI",
    binning: int = 2,
) -> Path:
    header = fits.Header(
        {
            "DATE-OBS": date_obs,
            "EXPTIME": exptime,
            "IMAGETYP": imagetyp,
            "FILTER": filter_name,
            "INSTRUME": instrument,
            "XBINNING": binning,
            "YBINNING": binning,
            "XPIXSZ": 27.0 if binning == 2 else 9.0,
            "FOCALLEN": 4000.0,
        }
    )
    fits.PrimaryHDU(data=data.astype(np.float32), header=header).writeto(
        path, overwrite=True
    )
    return path


def test_classify_calibration_frame_trusts_imagetyp_and_warns_on_mismatch(
    tmp_path: Path,
) -> None:
    mislabeled_dark = _write_fits(
        tmp_path / "T3A4A-011flat (2019_08_06 18_16_22 UTC).fit",
        np.full((32, 32), 1067.0, dtype=np.float32),
        imagetyp="Dark Frame",
        exptime=5.0,
        date_obs="2019-08-06T17:22:52",
    )
    meta = read_fits_metadata(mislabeled_dark)
    info = classify_calibration_frame(meta)

    assert info.frame_type == "dark"
    assert info.filename_cue == "flat"
    assert info.type_mismatch_warning is not None
    assert "trusting FITS header ('dark')" in info.type_mismatch_warning


def test_full_bdf_calibration_picks_nearest_dark_night_and_flattens_vignetting(
    tmp_path: Path,
) -> None:
    shape = (64, 64)
    cal_dir = tmp_path / "calibration"
    out_dir = tmp_path / "calibrated"
    masters_dir = out_dir / "masters"
    cal_dir.mkdir()

    # True underlying components:
    # - Bias pedestal = 1000 ADU
    # - Nearest-night (2019-08-06) dark current (5s) = 20 ADU + hot pixel (+500 ADU at [10, 10])
    # - Older-night (2019-08-02) dark current (5s) = 80 ADU (must NOT be chosen)
    # - Vignetting flat response: 1.0 at center, 0.7 toward corners
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    r2 = ((xx - 31.5) / 32.0) ** 2 + ((yy - 31.5) / 32.0) ** 2
    true_flat = np.clip(1.0 - 0.15 * r2, 0.7, 1.0).astype(np.float32)
    true_flat /= float(np.mean(true_flat))

    bias_map = np.full(shape, 1000.0, dtype=np.float32)
    dark_near = np.full(shape, 20.0, dtype=np.float32)
    dark_near[10, 10] = 520.0  # hot pixel
    dark_old = np.full(shape, 80.0, dtype=np.float32)

    # 3 Bias frames (2019-08-06)
    for idx in range(3):
        _write_fits(
            cal_dir / f"bias_{idx}.fit",
            bias_map,
            imagetyp="Bias Frame",
            exptime=0.0,
            date_obs=f"2019-08-06T17:20:0{idx}",
        )

    # 3 Dark frames from OLDER night (2019-08-02)
    for idx in range(3):
        _write_fits(
            cal_dir / f"old_dark_{idx}.fit",
            bias_map + dark_old,
            imagetyp="Dark Frame",
            exptime=5.0,
            date_obs=f"2019-08-02T17:28:0{idx}",
        )

    # 3 Dark frames from SAME night (2019-08-06), deliberately named *flat* like the real archive
    for idx in range(3):
        _write_fits(
            cal_dir / f"T3A4A-01{idx}flat.fit",
            bias_map + dark_near,
            imagetyp="Dark Frame",
            exptime=5.0,
            date_obs=f"2019-08-06T17:23:0{idx}",
        )

    # 3 Flat frames (2019-08-06, CLEAR filter, 0.5s)
    for idx in range(3):
        flat_frame = bias_map + 0.1 * dark_near + 25000.0 * true_flat
        _write_fits(
            cal_dir / f"flat_{idx}.fit",
            flat_frame,
            imagetyp="Flat Field",
            exptime=0.5,
            date_obs=f"2019-08-06T17:19:0{idx}",
            filter_name="CLEAR",
        )

    # Science light frame: true uniform sky = 500 ADU * true_flat + bias + dark_near
    true_sky = 500.0
    science_raw = bias_map + dark_near + true_sky * true_flat
    sci_path = _write_fits(
        tmp_path / "T3A4A-005NT.fit",
        science_raw,
        imagetyp="Light Frame",
        exptime=5.0,
        date_obs="2019-08-06T17:52:55",
        filter_name="CLEAR",
    )

    sci_img = load_fits_image(sci_path)
    result = calibrate_fits_image(
        sci_img,
        cal_dir,
        config=CalibrationConfig(),
        output_dir=out_dir,
        masters_dir=masters_dir,
        emit_warnings=False,
    )

    assert result.calibrated is True
    assert result.calstat == "BDF"
    assert result.applied_bias is True
    assert result.applied_dark is True
    assert result.applied_flat is True
    assert result.bias_count == 3
    assert result.dark_count == 3
    assert result.flat_count == 3
    assert result.selected_dark_night == "2019-08-06"
    assert result.output_path is not None and result.output_path.is_file()
    assert result.master_bias_path is not None and result.master_bias_path.is_file()
    assert result.master_dark_path is not None and result.master_dark_path.is_file()
    assert result.master_flat_path is not None and result.master_flat_path.is_file()
    assert result.image.header["CALSTAT"] == "BDF"

    # Mislabeled *flat* darks should have produced mismatch warnings
    assert any("trusting FITS header ('dark')" in w for w in result.warnings)

    # Calibrated data should recover uniform sky (~500 ADU) AND remove the hot pixel at [10, 10]!
    cal_data = result.image.data
    assert float(np.median(cal_data)) == pytest.approx(true_sky, abs=1.5)
    assert float(np.std(cal_data)) < 1.5
    assert float(cal_data[10, 10]) == pytest.approx(true_sky, abs=2.0)


def test_optional_calibration_falls_back_gracefully_on_sensor_or_dir_mismatch(
    tmp_path: Path,
) -> None:
    cal_dir = tmp_path / "calibration"
    cal_dir.mkdir()
    # Only 32x32 bin2x2 FLI bias exists
    _write_fits(
        cal_dir / "bias_small.fit",
        np.full((32, 32), 1000.0, dtype=np.float32),
        imagetyp="Bias Frame",
        exptime=0.0,
        date_obs="2019-08-06T17:20:00",
        instrument="FLI",
        binning=2,
    )

    # Science image is a different sensor (64x64 bin1x1 FLI Kepler)
    raw_data = np.full((64, 64), 2500.0, dtype=np.float32)
    sci_path = _write_fits(
        tmp_path / "T6A-013.fit",
        raw_data,
        imagetyp="Light Frame",
        exptime=5.0,
        date_obs="2026-06-26T18:30:20",
        filter_name="CLEAR",
        instrument="ASCOM Camera Driver for FLI Kepler",
        binning=1,
    )
    sci_img = load_fits_image(sci_path)

    with pytest.warns(UserWarning, match="No calibration frames match"):
        res = calibrate_fits_image(sci_img, cal_dir, emit_warnings=True)

    assert res.calibrated is False
    assert res.calstat == "NONE"
    assert res.output_path is None
    assert np.array_equal(res.image.data, sci_img.data)

    # Missing calibration directory also falls back cleanly
    with pytest.warns(UserWarning, match="No FITS calibration frames found"):
        res_missing = calibrate_fits_image(
            sci_img, tmp_path / "does_not_exist", emit_warnings=True
        )
    assert res_missing.calibrated is False
    assert res_missing.calstat == "NONE"
