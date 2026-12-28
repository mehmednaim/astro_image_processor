"""End-to-end unit tests for the night processing pipeline and CLI."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import astropy.units as u
import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS

from astro_processor.cli import main as cli_main
from astro_processor.config import load_config
from astro_processor.pipeline import (
    discover_night_layout,
    format_night_summary_table,
    run_night_pipeline,
)
from astro_processor.tracker import SIDEREAL_RATE_ARCSEC_PER_SEC


def _make_tan_wcs(crval_ra: float, crval_dec: float, width: int = 256, height: int = 256) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crpix = [width / 2.0, height / 2.0]
    w.wcs.crval = [crval_ra, crval_dec]
    scale_deg = 2.0 / 3600.0  # 2.0 arcsec/px
    w.wcs.cd = np.array([[-scale_deg, 0.0], [0.0, scale_deg]], dtype=np.float64)
    return w


def _add_gaussian_point(img: np.ndarray, x0: float, y0: float, amp: float = 4000.0, sigma: float = 1.6) -> None:
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    img += amp * np.exp(-0.5 * (((xx - x0) ** 2 + (yy - y0) ** 2) / (sigma**2)))


def _add_horizontal_streak(
    img: np.ndarray,
    x0: float,
    y0: float,
    length: float = 16.0,
    amp: float = 3000.0,
    sigma: float = 1.4,
) -> None:
    yy, xx = np.ogrid[: img.shape[0], : img.shape[1]]
    dx = np.clip(xx - x0, -length / 2.0, length / 2.0)
    dist2 = (xx - (x0 + dx)) ** 2 + (yy - y0) ** 2
    img += amp * np.exp(-0.5 * dist2 / (sigma**2))


def _write_fits(path: Path, data: np.ndarray, header_cards: dict[str, object]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = fits.Header()
    for k, v in header_cards.items():
        hdr[k] = v
    fits.PrimaryHDU(data=data.astype(np.float32), header=hdr).writeto(path, overwrite=True)
    return path


def _build_synthetic_night(
    tmp_path: Path,
    *,
    cal_dir_name: str = "dfb",
    include_flats: bool = True,
) -> tuple[Path, Path]:
    """Create a synthetic night folder (cal dir + T4B + T6A) and a matching ephemeris CSV."""
    night_dir = tmp_path / "2026_0703"
    cal_dir = night_dir / cal_dir_name
    rng = np.random.default_rng(42)
    h, w = 256, 256

    # True sensor signatures: bias=100, dark=20 (at 5s), gentle flat gradient 0.85..1.15
    yy, xx = np.mgrid[:h, :w]
    true_flat = (0.85 + 0.30 * (xx / float(w - 1))).astype(np.float32)

    base_date = "2026-07-03T21:00:00"
    for i in range(2):
        bias_img = 100.0 + rng.normal(0.0, 1.5, size=(h, w))
        _write_fits(
            cal_dir / f"bias_{i:02d}.fit",
            bias_img,
            {
                "IMAGETYP": "Bias Frame",
                "DATE-OBS": base_date,
                "EXPTIME": 0.0,
                "XBINNING": 1,
                "YBINNING": 1,
                "INSTRUME": "SYNTH_CAM",
            },
        )
        dark_img = 100.0 + 20.0 + rng.normal(0.0, 1.5, size=(h, w))
        _write_fits(
            cal_dir / f"dark_{i:02d}.fit",
            dark_img,
            {
                "IMAGETYP": "Dark Frame",
                "DATE-OBS": base_date,
                "EXPTIME": 5.0,
                "XBINNING": 1,
                "YBINNING": 1,
                "INSTRUME": "SYNTH_CAM",
            },
        )
        if include_flats:
            flat_img = 100.0 + 20.0 + 10000.0 * true_flat + rng.normal(0.0, 5.0, size=(h, w))
            _write_fits(
                cal_dir / f"flat_{i:02d}.fit",
                flat_img,
                {
                    "IMAGETYP": "Flat Field",
                    "DATE-OBS": base_date,
                    "EXPTIME": 5.0,
                    "FILTER": "CLEAR",
                    "XBINNING": 1,
                    "YBINNING": 1,
                    "INSTRUME": "SYNTH_CAM",
                },
            )

    # Helper to build a realistic NT session with fixed star streaks + moving GEO/drifting points
    ephem_rows: list[tuple[str, float, float, float]] = []

    def _create_session(
        session_name: str,
        t0_iso: str,
        n_frames: int,
        base_ra: float,
        base_dec: float,
        satellites: list[tuple[str, float, float, float, float]],
    ) -> None:
        # satellites: (name, x_px0, y_px0, vx_px_per_frame, vy_px_per_frame)
        t0 = Time(t0_iso, scale="utc")
        # Fixed background stars in sky coordinates (streaks in NT frames)
        star_positions_px = [
            (45.0, 50.0),
            (60.0, 195.0),
            (195.0, 55.0),
            (205.0, 200.0),
            (125.0, 40.0),
            (130.0, 215.0),
        ]
        # Compute fixed celestial coordinates of stars from frame 0 WCS
        wcs0 = _make_tan_wcs(base_ra, base_dec, w, h)
        star_sky = [wcs0.all_pix2world(sx, sy, 0) for sx, sy in star_positions_px]

        for f_idx in range(n_frames):
            dt_s = f_idx * 15.0
            t_start = t0 + dt_s * u.s
            t_mid = t0 + (dt_s + 2.5) * u.s
            # In NT mode, the sky drifts in RA at +sidereal rate relative to fixed mount
            frame_ra = (base_ra + (SIDEREAL_RATE_ARCSEC_PER_SEC * dt_s) / 3600.0) % 360.0
            wcs_f = _make_tan_wcs(frame_ra, base_dec, w, h)

            sky_signal = 500.0 + rng.normal(0.0, 5.0, size=(h, w))
            # Draw background stars as streaks at their true sky coordinates
            for s_ra, s_dec in star_sky:
                px, py = wcs_f.all_world2pix(float(s_ra), float(s_dec), 0)
                if 15.0 < px < w - 15.0 and 15.0 < py < h - 15.0:
                    _add_horizontal_streak(sky_signal, float(px), float(py), length=16.0, amp=2500.0)

            # Draw satellites as point sources in NT frame & record their exact ephemeris
            for sat_name, x0, y0, vx, vy in satellites:
                sx = x0 + f_idx * vx
                sy = y0 + f_idx * vy
                _add_gaussian_point(sky_signal, sx, sy, amp=6000.0, sigma=1.6)
                ra_sat, dec_sat = wcs_f.all_pix2world(sx, sy, 0)
                ephem_rows.append((sat_name, float(t_mid.jd), float(ra_sat) % 360.0, float(dec_sat)))

            # Apply flat + dark + bias to produce raw detector counts
            flat_mult = true_flat if include_flats else 1.0
            raw_img = 100.0 + 20.0 + sky_signal * flat_mult

            hdr_dict: dict[str, object] = {
                "IMAGETYP": "Light Frame",
                "DATE-OBS": t_start.isot,
                "EXPTIME": 5.0,
                "FILTER": "CLEAR",
                "XBINNING": 1,
                "YBINNING": 1,
                "INSTRUME": "SYNTH_CAM",
                "FOCALLEN": 1000.0,
                "XPIXSZ": 9.7,
                "SITELAT": "39 38 11",
                "SITELONG": "32 48 15",
                "SITEELEV": 1050.0,
            }
            for card in wcs_f.to_header().cards:
                if card.keyword:
                    hdr_dict[card.keyword] = card.value
            _write_fits(
                night_dir / session_name / f"{session_name}-{f_idx + 1:03d}NT.fit",
                raw_img,
                hdr_dict,
            )

    # Session 1: T4B (3 frames, 1 GEO satellite)
    _create_session(
        "T4B",
        "2026-07-03T21:10:00",
        n_frames=3,
        base_ra=280.0,
        base_dec=-6.0,
        satellites=[("TURKSAT-4B", 128.0, 128.0, 0.0, 0.0)],
    )

    # Session 2: T6A (4 frames, 2 satellites in the same FOV -> folder name must NOT filter catalog)
    _create_session(
        "T6A",
        "2026-07-03T21:30:00",
        n_frames=4,
        base_ra=290.0,
        base_dec=-6.2,
        satellites=[
            ("TURKSAT-6A", 110.0, 120.0, 0.0, 0.0),
            ("COMPANION-GEO", 160.0, 145.0, 0.5, 0.3),
        ],
    )

    cat_path = tmp_path / "ephemeris.csv"
    with cat_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["object", "jd_mid", "ra_deg", "dec_deg"])
        for row in ephem_rows:
            writer.writerow(row)

    return night_dir, cat_path


def test_night_pipeline_end_to_end_in_memory_calibration_and_outputs(tmp_path: Path) -> None:
    """Full synthetic night (dfb + T4B + T6A): in-memory cal, multi-sat matching, reports & previews."""
    night_dir, cat_path = _build_synthetic_night(tmp_path)
    out_dir = tmp_path / "outputs" / "2026_0703"
    cfg = load_config()

    result = run_night_pipeline(
        night_dir,
        output_dir=out_dir,
        app_config=cfg,
        catalog_path=cat_path,
        use_flat=True,
        save_calibrated=False,
        preview_count=2,
    )

    assert result.night_name == "2026_0703"
    assert len(result.calibration_dirs) == 1
    assert result.calibration_dirs[0].name == "dfb"
    assert result.calibration_counts == {"bias": 2, "dark": 2, "flat": 2}
    assert result.save_calibrated is False
    assert result.use_flat is True
    assert len(result.masters_written) == 3

    # Two independent sessions: T4B (3 frames) and T6A (4 frames)
    session_map = {s.session_name: s for s in result.sessions}
    assert set(session_map.keys()) == {"T4B", "T6A"}
    assert session_map["T4B"].total_frames == 3
    assert session_map["T6A"].total_frames == 4
    assert result.total_frames == 7
    assert result.wcs_solved_frames == 7
    assert result.wcs_solve_rate == pytest.approx(1.0)

    # In-memory calibration applied (BDF), but NO *_cal.fit written to disk
    assert list(out_dir.rglob("*_cal.fit")) == []
    for s in result.sessions:
        assert s.calibrated_frames == s.total_frames
        assert all(fs.calstat == "BDF" for fs in s.frame_summaries)

        # Required per-session output artifacts
        for key in (
            "frames_summary_csv",
            "tracks_json",
            "tracks_csv",
            "pod_observations_csv",
            "matches_csv",
            "session_summary_json",
        ):
            assert Path(s.output_files[key]).is_file()

        # 2 per-frame PNG previews + 1 tracking_preview.png = 3 previews
        assert len(s.preview_paths) == 3
        assert all(p.is_file() for p in s.preview_paths)
        assert any(p.name == "tracking_preview.png" for p in s.preview_paths)

    # Multi-satellite verification: T6A must match BOTH TURKSAT-6A and COMPANION-GEO
    assert "TURKSAT-4B" in session_map["T4B"].matched_satellites
    assert set(session_map["T6A"].matched_satellites) >= {"TURKSAT-6A", "COMPANION-GEO"}
    assert result.geo_tracks >= 3
    assert result.matched_tracks >= 3
    assert result.median_oc_rms_arcsec is not None
    assert result.median_oc_rms_arcsec < 2.0

    # Night-wide summary.json + console table
    assert result.summary_json_path.is_file()
    summary_data = json.loads(result.summary_json_path.read_text(encoding="utf-8"))
    assert summary_data["totals"]["total_frames"] == 7
    assert summary_data["totals"]["wcs_solved_frames"] == 7
    assert len(summary_data["sessions"]) == 2

    table = format_night_summary_table(result)
    assert "T4B" in table
    assert "T6A" in table
    assert "TOTAL" in table
    assert "TURKSAT-6A" in table


def test_cli_no_flat_max_frames_and_sessions_filter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """CLI flags --no-flat, --max-frames, --sessions, and --preview-count work end to end."""
    night_dir, cat_path = _build_synthetic_night(tmp_path)
    out_dir = tmp_path / "cli_out"

    rc = cli_main(
        [
            "--input",
            str(night_dir),
            "--output",
            str(out_dir),
            "--catalog",
            str(cat_path),
            "--sessions",
            "T6A",
            "--max-frames",
            "2",
            "--no-flat",
            "--preview-count",
            "1",
        ]
    )
    assert rc == 0

    captured = capsys.readouterr().out
    assert "Night Summary: 2026_0703" in captured
    assert "T6A" in captured
    assert "T4B" not in captured

    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["calibration"]["use_flat"] is False
    assert summary["totals"]["session_count"] == 1
    assert summary["totals"]["total_frames"] == 2
    assert not any("master_flat" in p for p in summary["calibration"]["masters_written"])

    t6a_summary = summary["sessions"][0]
    assert t6a_summary["session"] == "T6A"
    assert all(f["calstat"] == "BD" for f in t6a_summary["frames"])
    # 1 per-frame preview + 1 tracking_preview.png
    assert len(t6a_summary["preview_files"]) == 2
    assert list(out_dir.rglob("*_cal.fit")) == []


def test_imagetyp_auto_calibration_dir_and_save_calibrated_flag(tmp_path: Path) -> None:
    """Non-'dfb' folder with IMAGETYP=Bias/Dark is auto-detected as calibration, and --save-calibrated writes FITS."""
    night_dir, _ = _build_synthetic_night(
        tmp_path, cal_dir_name="sensor_calibrations", include_flats=False
    )
    layout = discover_night_layout(night_dir)
    assert [d.name for d in layout.calibration_dirs] == ["sensor_calibrations"]
    assert set(layout.sessions.keys()) == {"T4B", "T6A"}

    out_dir = tmp_path / "out_saved_cal"
    result = run_night_pipeline(
        night_dir,
        output_dir=out_dir,
        app_config=load_config(),
        sessions=["T4B"],
        max_frames=2,
        save_calibrated=True,
        preview_count=0,
    )
    cal_files = sorted((out_dir / "T4B" / "calibrated").glob("*_cal.fit"))
    assert len(cal_files) == 2
    assert result.sessions[0].preview_paths == ()
    assert not (out_dir / "T4B" / "previews").exists()
