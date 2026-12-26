"""Unit tests for local offline astrometry.net (solve-field) WCS solving."""

from __future__ import annotations

import csv
import json
import stat
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from astro_processor.config import AstrometryConfig
from astro_processor.detector import Detection, FrameDetectionResult
from astro_processor.fits_io import FitsImage, load_fits_image
from astro_processor.wcs_solver import (
    apply_wcs_to_detections,
    build_solve_field_command,
    solve_and_enrich_detections,
    solve_wcs,
    write_stars_xyls,
)


def _make_known_wcs(
    crval_ra: float = 266.104,
    crval_dec: float = -6.208,
    crpix_x: float = 512.5,
    crpix_y: float = 512.5,
    scale_arcsec: float = 1.392,
) -> WCS:
    scale_deg = scale_arcsec / 3600.0
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [crval_ra, crval_dec]
    w.wcs.crpix = [crpix_x, crpix_y]
    w.wcs.cd = [[-scale_deg, 0.0], [0.0, scale_deg]]
    return w


def _make_fits_image(
    path: Path,
    *,
    shape: tuple[int, int] = (1024, 1024),
    extra_header: dict | None = None,
) -> FitsImage:
    header = fits.Header(
        {
            "DATE-OBS": "2019-08-06T17:52:55",
            "JD": 2458702.2450810187,
            "EXPTIME": 5.0,
            "XBINNING": 2,
            "YBINNING": 2,
            "XPIXSZ": 27.0,
            "FOCALLEN": 4000.0,
            "FILTER": "CLEAR",
            "IMAGETYP": "Light Frame",
            "OBJCTRA": "17 44 25",
            "OBJCTDEC": "-06 12 30",
        }
    )
    if extra_header:
        for key, value in extra_header.items():
            header[key] = value
    fits.PrimaryHDU(data=np.zeros(shape, dtype=np.float32), header=header).writeto(
        path, overwrite=True
    )
    return load_fits_image(path)


def _make_detection(
    det_id: str,
    x: float,
    y: float,
    flux: float,
    obj_class: str = "star",
    frame: str = "T3A4A-005NT.fit",
) -> Detection:
    return Detection(
        frame=frame,
        date_obs="2019-08-06T17:52:55",
        jd=2458702.2450810187,
        jd_mid=2458702.245109954,
        detection_id=det_id,
        track_id=None,
        x=x,
        y=y,
        x_err=0.01,
        y_err=0.01,
        ra_deg=None,
        dec_deg=None,
        flux=flux,
        peak=flux / 10.0,
        snr=50.0,
        npix=50,
        a=10.0 if obj_class == "star" else 1.5,
        b=1.2,
        theta_deg=0.5,
        elongation=8.3 if obj_class == "star" else 1.25,
        shape_class="streak" if obj_class == "star" else "point",
        object_class=obj_class,
        tracking_mode_detected="NT",
        sep_flag=0,
    )


def _make_frame_result(fits_img: FitsImage, detections: list[Detection]) -> FrameDetectionResult:
    return FrameDetectionResult(
        metadata=fits_img.metadata,
        is_calibrated=True,
        thresh_sigma_used=2.0,
        background_median=644.0,
        background_rms=25.5,
        raw_source_count=len(detections),
        filtered_hot_pixel_count=0,
        tracking_mode_detected=fits_img.metadata.tracking_hint.mode,
        tracking_confidence=0.92,
        streak_fraction=0.8,
        dominant_streak_angle_deg=0.8,
        streak_angle_coherence=0.98,
        warnings=(),
        detections=tuple(detections),
    )


def test_write_stars_xyls_converts_to_1based_and_sorts_by_flux(tmp_path: Path) -> None:
    dets = [
        _make_detection("DET_0001", x=500.0, y=500.0, flux=99999.0, obj_class="target"),
        _make_detection("DET_0002", x=10.5, y=20.25, flux=1000.0, obj_class="star"),
        _make_detection("DET_0003", x=100.0, y=200.0, flux=5000.0, obj_class="star"),
        _make_detection("DET_0004", x=300.0, y=400.0, flux=2500.0, obj_class="star"),
    ]
    xyls_path = tmp_path / "stars.xyls"
    count = write_stars_xyls(dets, xyls_path, max_stars=2)

    assert count == 2
    with fits.open(xyls_path) as hdul:
        tbl = hdul[1].data
        assert len(tbl) == 2
        # Brightest star first, shifted by +1.0 for 1-based FITS convention
        assert tbl["X"][0] == pytest.approx(101.0)
        assert tbl["Y"][0] == pytest.approx(201.0)
        assert tbl["FLUX"][0] == pytest.approx(5000.0)
        assert tbl["X"][1] == pytest.approx(301.0)
        assert tbl["Y"][1] == pytest.approx(401.0)


def test_build_solve_field_command_includes_hints_and_mode_flags(tmp_path: Path) -> None:
    fits_img = _make_fits_image(tmp_path / "T3A4A-005NT.fit")
    cfg = AstrometryConfig(
        index_dir=tmp_path / "indexes",
        search_radius_deg=2.0,
        scale_tolerance_pct=15.0,
        tweak_order=2,
        downsample=2,
    )

    cmd_xyls = build_solve_field_command(
        tmp_path / "stars.xyls",
        binary_path="/usr/bin/solve-field",
        astrometry_cfg=cfg,
        metadata=fits_img.metadata,
        config_file=tmp_path / "astrometry.cfg",
        out_dir=tmp_path,
        out_prefix="solve_xyls",
        wcs_path=tmp_path / "solve_xyls.wcs",
        solved_path=tmp_path / "solve_xyls.solved",
        mode="xyls",
    )
    assert "--ra" in cmd_xyls and "--dec" in cmd_xyls and "--radius" in cmd_xyls
    assert "--scale-units" in cmd_xyls and "arcsecperpix" in cmd_xyls
    assert "--width" in cmd_xyls and "1024" in cmd_xyls
    assert "--x-column" in cmd_xyls and "--sort-column" in cmd_xyls
    assert "--tweak-order" in cmd_xyls and "2" in cmd_xyls
    assert "--downsample" not in cmd_xyls

    cmd_img = build_solve_field_command(
        tmp_path / "T3A4A-005NT.fit",
        binary_path="/usr/bin/solve-field",
        astrometry_cfg=cfg,
        metadata=fits_img.metadata,
        config_file=tmp_path / "astrometry.cfg",
        out_dir=tmp_path,
        out_prefix="solve_image",
        wcs_path=tmp_path / "solve_image.wcs",
        solved_path=tmp_path / "solve_image.solved",
        mode="image",
    )
    assert "--downsample" in cmd_img and "2" in cmd_img
    assert "--x-column" not in cmd_img


def test_solve_wcs_with_mock_solve_field_enriches_detections_and_saves_outputs(
    tmp_path: Path,
) -> None:
    fits_img = _make_fits_image(tmp_path / "T3A4A-005NT.fit")
    # Prepare a known WCS file that our fake solve-field executable will copy to --wcs
    known_wcs = _make_known_wcs(
        crval_ra=266.104, crval_dec=-6.208, crpix_x=512.5, crpix_y=512.5, scale_arcsec=1.392
    )
    template_wcs_path = tmp_path / "template.wcs"
    fits.PrimaryHDU(header=known_wcs.to_header()).writeto(template_wcs_path, overwrite=True)

    # Create dummy index directory with one index file
    index_dir = tmp_path / "indexes"
    index_dir.mkdir()
    (index_dir / "index-4206.fits").write_bytes(b"dummy")

    # Create a tiny executable mock solve-field script that also checks astrometry.cfg
    mock_bin = tmp_path / "mock-solve-field"
    mock_bin.write_text(
        f"""#!/usr/bin/env python3
import pathlib, shutil, sys
args = sys.argv[1:]
cfg_path = pathlib.Path(args[args.index("--config") + 1])
cfg_text = cfg_path.read_text(encoding="utf-8")
assert "inparallel" in cfg_text
assert "add_path " in cfg_text
assert "autoindex" in cfg_text
wcs_out = args[args.index("--wcs") + 1]
solved_out = args[args.index("--solved") + 1]
shutil.copyfile({str(template_wcs_path)!r}, wcs_out)
with open(solved_out, "wb") as f:
    f.write(b"1")
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    # 6 stars + 1 target right at CRPIX (0-based 511.5, 511.5 -> CRVAL 266.104, -6.208!)
    detections = [
        _make_detection("DET_0001", x=511.5, y=511.5, flux=200000.0, obj_class="target"),
        *[
            _make_detection(
                f"DET_{i+2:04d}", x=100.0 + i * 120.0, y=150.0 + i * 90.0, flux=50000.0 - i * 1000.0
            )
            for i in range(6)
        ],
    ]
    det_res = _make_frame_result(fits_img, detections)

    astro_cfg = AstrometryConfig(
        index_dir=index_dir,
        solve_field_bin=str(mock_bin),
        min_stars_for_xyls=6,
        save_wcs_header=True,
        save_wcs_fits=True,
    )
    wcs_dir = tmp_path / "wcs_out"
    wcs_res = solve_wcs(
        fits_img,
        detection_result=det_res,
        astrometry_config=astro_cfg,
        output_dir=wcs_dir,
    )

    assert wcs_res.solved is True
    assert wcs_res.method == "xyls"
    assert wcs_res.center_ra_deg == pytest.approx(266.104, abs=1e-3)
    assert wcs_res.center_dec_deg == pytest.approx(-6.208, abs=1e-3)
    assert wcs_res.pixel_scale_arcsec == pytest.approx(1.392, abs=1e-3)
    assert wcs_res.wcs_header_path is not None and wcs_res.wcs_header_path.is_file()
    assert wcs_res.wcs_fits_path is not None and wcs_res.wcs_fits_path.is_file()

    # Check merged WCS cards in saved _wcs.fit
    saved_hdr = fits.getheader(wcs_res.wcs_fits_path)
    assert saved_hdr["CTYPE1"] == "RA---TAN"
    assert saved_hdr["CRVAL1"] == pytest.approx(266.104, abs=1e-4)

    enriched = apply_wcs_to_detections(det_res, wcs_res)
    assert enriched.metadata.has_wcs is True
    target = enriched.detections[0]
    # 0-based (511.5, 511.5) == 1-based CRPIX (512.5, 512.5) -> exact CRVAL with zero 1px shift!
    assert target.ra_deg == pytest.approx(266.104, abs=1e-5)
    assert target.dec_deg == pytest.approx(-6.208, abs=1e-5)
    assert all(d.ra_deg is not None and d.dec_deg is not None for d in enriched.detections)


def test_solve_wcs_reuses_existing_header_wcs_and_handles_missing_binary_or_indexes(
    tmp_path: Path,
) -> None:
    known_wcs = _make_known_wcs(crval_ra=120.5, crval_dec=15.25)
    wcs_cards = dict(known_wcs.to_header().items())
    fits_with_wcs = _make_fits_image(tmp_path / "already_solved.fit", extra_header=wcs_cards)

    res_existing = solve_wcs(fits_with_wcs)
    assert res_existing.solved is True
    assert res_existing.method == "existing_header"
    assert res_existing.center_ra_deg == pytest.approx(120.5, abs=1e-3)
    assert res_existing.center_dec_deg == pytest.approx(15.25, abs=1e-3)

    # Missing binary -> graceful failure with warning, no exception
    raw_img = _make_fits_image(tmp_path / "unsolved.fit")
    missing_bin_cfg = AstrometryConfig(
        index_dir=tmp_path / "empty_indexes",
        solve_field_bin="definitely-nonexistent-solve-field-bin",
    )
    with pytest.warns(UserWarning, match="not found on PATH"):
        res_no_bin = solve_wcs(raw_img, astrometry_config=missing_bin_cfg)
    assert res_no_bin.solved is False
    assert res_no_bin.method == "failed"

    # Existing dummy binary but empty index_dir -> graceful failure with warning
    dummy_bin = tmp_path / "dummy-bin"
    dummy_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    dummy_bin.chmod(dummy_bin.stat().st_mode | stat.S_IXUSR)
    empty_idx = tmp_path / "empty_indexes"
    empty_idx.mkdir()
    empty_idx_cfg = AstrometryConfig(index_dir=empty_idx, solve_field_bin=str(dummy_bin))
    with pytest.warns(UserWarning, match="No astrometry.net index files found"):
        res_no_idx = solve_wcs(raw_img, astrometry_config=empty_idx_cfg)
    assert res_no_idx.solved is False

    # solve_and_enrich_detections writes CSV/JSON cleanly even on existing WCS
    det_res = _make_frame_result(
        fits_with_wcs,
        [_make_detection("DET_0001", x=511.5, y=511.5, flux=10000.0, obj_class="target")],
    )
    enriched, wcs_res = solve_and_enrich_detections(fits_with_wcs, det_res)
    assert wcs_res.solved is True
    assert enriched.detections[0].ra_deg == pytest.approx(120.5, abs=1e-5)
    assert enriched.detections[0].dec_deg == pytest.approx(15.25, abs=1e-5)

    # Verify serialized CSV & JSON contain populated ra_deg/dec_deg
    from astro_processor.detector import save_detections_csv, save_detections_json

    csv_file = save_detections_csv(enriched, tmp_path / "enriched.csv")
    json_file = save_detections_json(enriched, tmp_path / "enriched.json")
    with csv_file.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert float(rows[0]["ra_deg"]) == pytest.approx(120.5, abs=1e-5)
    payload = json.loads(json_file.read_text(encoding="utf-8"))
    assert payload["detections"][0]["dec_deg"] == pytest.approx(15.25, abs=1e-5)


def test_solve_wcs_uses_xyls_directional_on_streaked_nt_frame(tmp_path: Path) -> None:
    from astro_processor.config import DetectionConfig
    from astro_processor.detector import detect_sources

    rng = np.random.default_rng(11)
    data = rng.normal(loc=500.0, scale=10.0, size=(512, 512)).astype(np.float32)
    yy, xx = np.ogrid[:512, :512]
    for cx, cy in [
        (120, 90),
        (360, 110),
        (160, 220),
        (360, 260),
        (150, 380),
        (350, 400),
        (250, 150),
    ]:
        dx = np.maximum(0.0, np.abs(xx - cx) - 27.0)
        data += 120.0 * np.exp(-(dx**2 + (yy - cy) ** 2) / (2.0 * 1.2**2))
    # 1 round satellite target
    data += 1000.0 * np.exp(-((xx - 256.0) ** 2 + (yy - 256.0) ** 2) / (2.0 * 1.6**2))

    fits_path = tmp_path / "T3A4A-005NT_cal.fit"
    header = fits.Header(
        {
            "DATE-OBS": "2019-08-06T17:52:55",
            "JD": 2458702.2450810187,
            "EXPTIME": 5.0,
            "XBINNING": 2,
            "YBINNING": 2,
            "XPIXSZ": 27.0,
            "FOCALLEN": 4000.0,
            "OBJCTRA": "17 44 25",
            "OBJCTDEC": "-06 12 30",
            "CALSTAT": "BDF",
        }
    )
    fits.PrimaryHDU(data=data, header=header).writeto(fits_path, overwrite=True)
    loaded = load_fits_image(fits_path)
    det_res = detect_sources(loaded, config=DetectionConfig(), emit_warnings=False)

    known_wcs = _make_known_wcs(crpix_x=257.0, crpix_y=257.0)
    template_wcs = tmp_path / "tpl.wcs"
    fits.PrimaryHDU(header=known_wcs.to_header()).writeto(template_wcs, overwrite=True)

    idx_dir = tmp_path / "indexes"
    idx_dir.mkdir()
    (idx_dir / "index-4206.fits").write_bytes(b"dummy")

    mock_bin = tmp_path / "mock-solve"
    mock_bin.write_text(
        f"""#!/usr/bin/env python3
import shutil, sys
args = sys.argv[1:]
shutil.copyfile({str(template_wcs)!r}, args[args.index("--wcs") + 1])
open(args[args.index("--solved") + 1], "wb").write(b"1")
""",
        encoding="utf-8",
    )
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IXUSR)

    astro_cfg = AstrometryConfig(
        index_dir=idx_dir,
        solve_field_bin=str(mock_bin),
        use_directional_nt_stars=True,
        min_stars_for_xyls=6,
    )
    wcs_res = solve_wcs(loaded, detection_result=det_res, astrometry_config=astro_cfg)
    assert wcs_res.solved is True
    assert wcs_res.method == "xyls_directional"

