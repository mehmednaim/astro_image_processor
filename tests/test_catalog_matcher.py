"""Unit tests for dual-mode ephemeris and TKS_Conj conjunction workbook matching."""

from __future__ import annotations

import math
from pathlib import Path

import openpyxl
import pytest
from astropy.time import Time

from astro_processor.catalog_matcher import (
    ObserverLocation,
    PrimaryGeoSlot,
    load_catalog,
    match_tracks_to_catalog,
    predict_geo_slot_topocentric_icrs,
    read_xlsx_sheets,
)
from astro_processor.config import CatalogMatchingConfig
from astro_processor.detector import Detection, FrameDetectionResult
from astro_processor.fits_io import FitsMetadata, TrackingHint, TrackingMode
from astro_processor.tracker import (
    SIDEREAL_RATE_ARCSEC_PER_SEC,
    FrameTrackingInput,
    save_tracks_csv,
    track_frames,
)


def _make_meta(name: str, jd_mid: float, timesys: str = "UTC") -> FitsMetadata:
    return FitsMetadata(
        path=Path(name),
        file_size_bytes=512,
        hdu_index=0,
        width=2048,
        height=2048,
        x_binning=1,
        y_binning=1,
        sensor_width=2048,
        sensor_height=2048,
        pixel_size_um=9.0,
        bitpix=16,
        date_obs="2026-12-25T10:00:00",
        jd=jd_mid - 2.5 / 86400.0,
        jd_mid=jd_mid,
        exptime_s=5.0,
        instrument="FLI",
        telescope="TURKSAT",
        observer=None,
        object_name=None,
        filter_name="CLEAR",
        image_type="Light Frame",
        gain=1.0,
        readout_mode=None,
        ccd_temp_c=-10.0,
        focal_length_mm=4000.0,
        effective_focal_length_mm=4000.0,
        focal_length_is_fallback=False,
        aperture_mm=500.0,
        estimated_pixel_scale_arcsec=1.0,
        ra_str=None,
        dec_str=None,
        ra_deg=None,
        dec_deg=None,
        airmass=None,
        site_lat="39 38 11",
        site_lon="32 48 15",
        has_wcs=True,
        tracking_mode=TrackingMode.AUTO,
        tracking_hint=TrackingHint(mode=TrackingMode.NO_TRACKING, source="filename", raw_value="NT"),
        timesys=timesys,
        jd_mid_source="jd_mid",
    )


def _make_track_result(
    obs_list: list[tuple[str, float, str, float, float, float, float]],
) -> object:
    frames: list[FrameTrackingInput] = []
    for name, jd_mid, timesys, x, y, ra, dec in obs_list:
        det = Detection(
            frame=name,
            date_obs="2026-12-25T10:00:00",
            jd=jd_mid - 2.5 / 86400.0,
            jd_mid=jd_mid,
            detection_id="DET_0001",
            track_id=None,
            x=x,
            y=y,
            x_err=0.05,
            y_err=0.05,
            ra_deg=ra % 360.0,
            dec_deg=dec,
            flux=15000.0,
            peak=1500.0,
            snr=50.0,
            npix=20,
            a=1.6,
            b=1.5,
            theta_deg=0.0,
            elongation=1.07,
            shape_class="point",
            object_class="target",
            tracking_mode_detected="NT",
            sep_flag=0,
            timesys=timesys,
        )
        res = FrameDetectionResult(
            metadata=_make_meta(name, jd_mid, timesys=timesys),
            is_calibrated=True,
            thresh_sigma_used=2.0,
            background_median=500.0,
            background_rms=10.0,
            raw_source_count=1,
            filtered_hot_pixel_count=0,
            tracking_mode_detected=TrackingMode.NO_TRACKING,
            tracking_confidence=0.95,
            streak_fraction=0.0,
            dominant_streak_angle_deg=None,
            streak_angle_coherence=None,
            warnings=(),
            detections=(det,),
        )
        frames.append(FrameTrackingInput(res, None))
    return track_frames(frames, emit_warnings=False)


def test_ephemeris_txt_interpolation_ra_wrap_and_mixed_timesys_oc(tmp_path: Path) -> None:
    # Build semicolon-delimited uyduKoordinatlari.txt-style catalog crossing RA = 0/360
    t_base_utc = Time("2026-12-25T10:00:00", scale="utc")
    cat_path = tmp_path / "uyduKoordinatlari.txt"
    lines = [
        "DosyaAdı;UyduAdı;JD;X(piksel);Y(piksel);RA(derece);Dec(derece);Parlaklık(kadir);ParlaklıkHatası(kadir);Filtre;RAHatası(yays);DECHatası(yays)"
    ]
    for step in range(5):
        elapsed = step * 10.0
        jd_utc = float(t_base_utc.jd) + elapsed / 86400.0
        ra = (359.95 + (SIDEREAL_RATE_ARCSEC_PER_SEC * elapsed) / 3600.0) % 360.0
        dec = -6.0
        lines.append(
            f"F_{step:02d}.fit;Turksat3A;{jd_utc:.10f};1000.0;1000.0;{ra:.8f};{dec:.8f};11.0;0.0;CLEAR;0.1;0.1"
        )
    cat_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Observations at half-steps (5s, 15s, 25s) encoded in TAI (+37s in 2026!)
    # with an intentional known offset: +2.0" in RA*cos(dec), -1.5" in Dec -> sep = 2.5"
    obs_list = []
    cos_dec = math.cos(math.radians(-6.0))
    for i, elapsed in enumerate((5.0, 15.0, 25.0)):
        t_obs = Time(float(t_base_utc.jd) + elapsed / 86400.0, format="jd", scale="utc")
        jd_tai = float(t_obs.tai.jd)
        true_ra = (359.95 + (SIDEREAL_RATE_ARCSEC_PER_SEC * elapsed) / 3600.0) % 360.0
        obs_ra = (true_ra + (2.0 / cos_dec) / 3600.0) % 360.0
        obs_dec = -6.0 - 1.5 / 3600.0
        obs_list.append((f"OBS_{i}.fit", jd_tai, "TAI", 1000.0, 1000.0, obs_ra, obs_dec))

    trk_res = _make_track_result(obs_list)
    matched, preds = match_tracks_to_catalog(
        trk_res,
        cat_path,
        config=CatalogMatchingConfig(ephemeris_match_gate_arcsec=30.0, catalog_timesys="UTC"),
        emit_warnings=False,
    )

    trk = matched.tracks[0]
    assert trk.matched_object == "Turksat3A"
    assert trk.match_mode == "ephemeris"
    assert trk.track_id in preds
    assert trk.o_c_rms_arcsec == pytest.approx(2.5, abs=0.05)
    for pt in trk.points:
        assert pt.matched_object == "Turksat3A"
        assert pt.o_c_ra_arcsec == pytest.approx(2.0, abs=0.05)
        assert pt.o_c_dec_arcsec == pytest.approx(-1.5, abs=0.05)
        assert pt.o_c_sep_arcsec == pytest.approx(2.5, abs=0.05)

    # Confirm POD CSV export includes O-C columns
    csv_out = save_tracks_csv(matched, tmp_path / "matched_pod.csv")
    text = csv_out.read_text(encoding="utf-8")
    assert "Turksat3A" in text and "TAI" in text


def _build_conjunction_xlsx(path: Path) -> Path:
    wb = openpyxl.Workbook()
    ws_sp = wb.active
    ws_sp.title = "Final_Results_SP"
    ws_sp.append([path.name])
    ws_sp.append([
        "TKS", "Sec.Obj.", "NORAD ID", "COSPAR ID", "SP Epoch (UTC)",
        "Min Distance [km]", "TCA (UTC)", "Radial [km]", "In Track [km]", "Cross Track [km]",
    ])
    ws_sp.append([
        "TÜRKSAT-3A", "GORIZONT 3", "11648", "79105A", "24.12.2026 00:06:45",
        10.4886, "25.12.2026 09:59:52", -9.6079, 4.1963, 0.2974,
    ])

    ws_tle = wb.create_sheet("Final_Results_TLE")
    ws_tle.append([path.name])
    ws_tle.append([
        "TKS", "Sec.Obj.", "NORAD ID", "TLE Epoch (UTC)",
        "Min Distance [km]", "TCA (UTC)", "Radial [km]", "In Track [km]", "Cross Track [km]",
    ])
    ws_tle.append([
        "TÜRKSAT-3A", "GORIZONT 3", "11648", "23.12.2026 23:24:27",
        9.5882, "25.12.2026 09:59:49", -6.8776, 6.6695, 0.3854,
    ])

    ws_cfg = wb.create_sheet("Configuration")
    ws_cfg.append(["Parameter", "Value"])
    ws_cfg.append([
        "TÜRKSAT-3A (33056 / 08030B)",
        "Lon=42.00°E (±0.10°) | HBR=15.0 m | 20261224_t3a_ephemeris_4.txt",
    ])
    wb.save(path)
    return path


def test_tks_conj_workbook_readers_topocentric_parallax_and_matching(tmp_path: Path) -> None:
    xlsx_path = _build_conjunction_xlsx(tmp_path / "TKS_Conj_20261224_171207.xlsx")

    # Verify both openpyxl and pure-stdlib XML reader agree
    sheets_op = read_xlsx_sheets(xlsx_path, force_stdlib=False)
    sheets_std = read_xlsx_sheets(xlsx_path, force_stdlib=True)
    assert set(sheets_op.keys()) == set(sheets_std.keys())
    assert len(sheets_op["Final_Results_SP"]) == len(sheets_std["Final_Results_SP"])

    cat = load_catalog(xlsx_path)
    assert cat.mode == "conjunction_workbook"
    assert len(cat.primary_slots) == 1
    assert cat.primary_slots[0].longitude_deg == pytest.approx(42.0)
    assert len(cat.conjunction_events) == 2  # 1 SP + 1 TLE

    # Verify Ankara topocentric parallax (~ -6.2 deg Dec, NOT 0.0 deg geocentric!)
    ankara = ObserverLocation(lat_deg=39.636389, lon_deg=32.804167, elevation_m=1050.0, source="test")
    tca_utc = float(Time("2026-12-25T09:59:52", scale="utc").jd)
    slot = PrimaryGeoSlot(name="TÜRKSAT-3A", norad_id="33056", cospar_id="08030B", longitude_deg=42.0)
    ra_p, dec_p = predict_geo_slot_topocentric_icrs(
        slot, tca_utc, ankara, ric_offset_km=(-9.6079, 4.1963, 0.2974)
    )
    assert -6.8 < dec_p < -5.8

    # Build a synthetic 3-frame track right at the predicted GORIZONT 3 topocentric sky track
    obs_list = []
    for k, dt in enumerate((-10.0, 0.0, 10.0)):
        t_k = tca_utc + dt / 86400.0
        rk, dk = predict_geo_slot_topocentric_icrs(
            slot, t_k, ankara, ric_offset_km=(-9.6079, 4.1963, 0.2974)
        )
        obs_list.append((f"CONJ_{k}.fit", t_k, "UTC", 1024.0, 1024.0, rk, dk))

    trk_res = _make_track_result(obs_list)
    matched, _ = match_tracks_to_catalog(
        trk_res,
        cat,
        config=CatalogMatchingConfig(conjunction_match_gate_arcsec=1500.0, prefer_sp_over_tle=True),
        observer_location=ankara,
        emit_warnings=False,
    )
    trk = matched.tracks[0]
    assert trk.match_mode == "conjunction_workbook"
    assert trk.matched_object is not None and "GORIZONT 3" in trk.matched_object
    assert trk.matched_object.startswith("GORIZONT 3 (SP")
    assert trk.matched_norad_id == "11648"
    assert trk.o_c_rms_arcsec == pytest.approx(0.0, abs=0.05)
