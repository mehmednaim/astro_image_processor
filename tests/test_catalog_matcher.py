"""Unit tests for dual-mode ephemeris and TKS_Conj conjunction workbook matching."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import openpyxl
import pytest
import astropy.units as u
from astropy.time import Time

from astro_processor.catalog_matcher import (
    LoadedCatalog,
    ObserverLocation,
    _parse_timestamp_to_jd_utc,
    geo_itrs_to_topocentric_icrs,
    interpolate_ephemeris_radec,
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
    angular_separation_arcsec,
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
    assert trk.match_quality == "conjunction_approx"
    assert "conjunction_approx" in trk.quality_flags
    assert trk.matched_object is not None and "GORIZONT 3" in trk.matched_object
    assert trk.matched_object.startswith("GORIZONT 3 (SP")
    assert trk.matched_norad_id == "11648"
    assert trk.o_c_rms_arcsec == pytest.approx(0.0, abs=0.05)


def test_k1_xlsx_datetime_respects_tt_tai_gps_timesys(tmp_path: Path) -> None:
    """K1: Excel datetime cells must use row/config TIMESYS (TT/TAI/GPS) rather than hardcoding UTC."""
    from datetime import datetime

    import astropy.units as u

    t0_utc = Time("2026-12-25T10:00:00", scale="utc")
    xlsx_path = tmp_path / "ephem_tt.xlsx"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Ephemeris"
    ws.append(["Object", "Epoch", "TIMESYS", "RA_deg", "Dec_deg"])

    # Mix TT (default via config), explicit TAI, and explicit GPS datetime cells
    scales = ["", "TT", "TAI", "GPS", "TT"]
    for step, row_scale in enumerate(scales):
        t_u = Time(float(t0_utc.jd) + (step * 10.0) / 86400.0, format="jd", scale="utc")
        eff_scale = row_scale or "TT"
        if eff_scale == "TT":
            dt_cell = datetime.fromisoformat(t_u.tt.isot)
        elif eff_scale == "TAI":
            dt_cell = datetime.fromisoformat(t_u.tai.isot)
        else:  # GPS = TAI - 19 s
            dt_cell = datetime.fromisoformat((t_u.tai - 19.0 * u.s).isot)
        ra = (120.0 + (SIDEREAL_RATE_ARCSEC_PER_SEC * step * 10.0) / 3600.0) % 360.0
        ws.append(["Turksat5B", dt_cell, row_scale, ra, -6.15])
    wb.save(xlsx_path)

    obs_list = []
    for i, elapsed in enumerate((5.0, 15.0, 25.0)):
        jd_u = float(t0_utc.jd) + elapsed / 86400.0
        ra = (120.0 + (SIDEREAL_RATE_ARCSEC_PER_SEC * elapsed) / 3600.0) % 360.0
        obs_list.append((f"TT_OBS_{i}.fit", jd_u, "UTC", 500.0, 500.0, ra, -6.15))
    trk_res = _make_track_result(obs_list)

    for use_stdlib in (False, True):
        cat = load_catalog(
            xlsx_path, catalog_timesys="TT", force_stdlib_xlsx=use_stdlib
        )
        matched, _ = match_tracks_to_catalog(
            trk_res,
            cat,
            config=CatalogMatchingConfig(ephemeris_match_gate_arcsec=15.0, catalog_timesys="TT"),
            emit_warnings=False,
        )
        assert matched.tracks[0].matched_object == "Turksat5B"
        assert matched.tracks[0].o_c_rms_arcsec == pytest.approx(0.0, abs=0.05)


def test_o1_mjd_column_not_captured_by_jd_and_unlabeled_40k_90k_warns(
    tmp_path: Path,
) -> None:
    """O1: MJD columns must parse as MJD (not Excel year 2068), and unlabeled [40000, 90000] numbers warn."""
    t0_utc = Time("2026-12-25T10:00:00", scale="utc")
    mjd_cat_path = tmp_path / "mjd_only.csv"
    rows = ["Object,MJD,RA_deg,Dec_deg"]
    for step in range(4):
        elapsed = step * 10.0
        mjd_val = float(t0_utc.mjd) + elapsed / 86400.0
        ra = 45.0 + (SIDEREAL_RATE_ARCSEC_PER_SEC * elapsed) / 3600.0
        rows.append(f"Turksat4A,{mjd_val:.10f},{ra:.8f},-6.200000")
    mjd_cat_path.write_text("\n".join(rows) + "\n", encoding="utf-8")

    cat_mjd = load_catalog(mjd_cat_path)
    assert cat_mjd.warnings == ()
    assert len(cat_mjd.ephemerides) == 1

    obs_list = [
        (
            f"MJD_{k}.fit",
            float(t0_utc.jd) + (k * 10.0) / 86400.0,
            "UTC",
            800.0,
            800.0,
            45.0 + (SIDEREAL_RATE_ARCSEC_PER_SEC * k * 10.0) / 3600.0,
            -6.2,
        )
        for k in range(3)
    ]
    matched, _ = match_tracks_to_catalog(
        _make_track_result(obs_list), cat_mjd, emit_warnings=False
    )
    assert matched.tracks[0].matched_object == "Turksat4A"
    assert matched.tracks[0].o_c_rms_arcsec == pytest.approx(0.0, abs=0.02)

    # Unlabeled [40000, 90000] numeric values in "Epoch" must warn and NOT match as Excel serial
    ambig_path = tmp_path / "unlabeled_mjd.csv"
    ambig_path.write_text(
        f"Object,Epoch,RA_deg,Dec_deg\nTurksat4A,{float(t0_utc.mjd):.6f},45.0,-6.2\n",
        encoding="utf-8",
    )
    cat_ambig = load_catalog(ambig_path)
    assert len(cat_ambig.ephemerides) == 0
    assert any("Ambiguous numeric timestamp" in w for w in cat_ambig.warnings)


def test_o2_catalog_gps_numeric_and_text_alignment(tmp_path: Path) -> None:
    """O2: Both numeric MJD/JD and text timestamps in TIMESYS=GPS align via TAI = GPS + 19 s."""
    t0_utc = Time("2026-12-25T10:00:00", scale="utc")

    num_gps_path = tmp_path / "gps_mjd.csv"
    txt_gps_path = tmp_path / "gps_text.csv"
    num_lines = ["Object,MJD,TIMESYS,RA_deg,Dec_deg"]
    txt_lines = ["Object,UTC_or_Time,TIMESYS,RA_deg,Dec_deg"]
    for step in range(4):
        elapsed = step * 10.0
        t_u = Time(float(t0_utc.jd) + elapsed / 86400.0, format="jd", scale="utc")
        # GPS clock reads TAI - 19 s
        t_gps_clock = Time(float(t_u.tai.jd) - 19.0 / 86400.0, format="jd", scale="tai")
        ra = 200.0 + (SIDEREAL_RATE_ARCSEC_PER_SEC * elapsed) / 3600.0
        num_lines.append(f"Turksat6A,{float(t_gps_clock.mjd):.10f},GPS,{ra:.8f},-6.1")
        txt_lines.append(f"Turksat6A,{t_gps_clock.isot},GPS,{ra:.8f},-6.1")

    num_gps_path.write_text("\n".join(num_lines) + "\n", encoding="utf-8")
    txt_gps_path.write_text("\n".join(txt_lines) + "\n", encoding="utf-8")

    obs_list = [
        (
            f"GPS_{k}.fit",
            float(t0_utc.jd) + (k * 10.0) / 86400.0,
            "UTC",
            600.0,
            600.0,
            200.0 + (SIDEREAL_RATE_ARCSEC_PER_SEC * k * 10.0) / 3600.0,
            -6.1,
        )
        for k in range(3)
    ]
    trk_res = _make_track_result(obs_list)

    for p in (num_gps_path, txt_gps_path):
        matched, _ = match_tracks_to_catalog(
            trk_res,
            p,
            config=CatalogMatchingConfig(ephemeris_match_gate_arcsec=10.0),
            emit_warnings=False,
        )
        assert matched.tracks[0].matched_object == "Turksat6A"
        assert matched.tracks[0].o_c_rms_arcsec == pytest.approx(0.0, abs=0.03)


def test_k2_o4_geo_light_time_annual_aberration_sign_and_frame_validation(
    tmp_path: Path,
) -> None:
    """K2 & O4: Verify ~1.9-2.2\" light-time, ~10-20.5\" seasonal aberration & BCRS sign, and frame checks."""
    import astropy.constants as const
    import astropy.units as u
    import numpy as np
    from astropy.coordinates import (
        CartesianRepresentation,
        GCRS,
        ITRS,
        get_body_barycentric,
        get_body_barycentric_posvel,
    )

    from astro_processor.catalog_matcher import GEO_RADIUS_KM, geo_itrs_to_topocentric_icrs
    from astro_processor.tracker import angular_separation_arcsec, radec_to_unit_vec

    ankara = ObserverLocation(
        lat_deg=39.636389, lon_deg=32.804167, elevation_m=1050.0, source="test"
    )
    lam = math.radians(42.0)
    pos_itrs = np.array([math.cos(lam), math.sin(lam), 0.0]) * GEO_RADIUS_KM
    c_kms = const.c.to_value(u.km / u.s)

    for date_str in (
        "2026-03-21T00:00:00",
        "2026-06-21T00:00:00",
        "2026-09-23T00:00:00",
        "2026-12-25T09:59:52",
    ):
        t_obs = Time(date_str, scale="utc")
        jd_u = float(t_obs.jd)

        ra_inst, dec_inst = geo_itrs_to_topocentric_icrs(
            pos_itrs, jd_u, ankara, include_light_time=False, aberration_mode="geometric"
        )
        ra_ret, dec_ret = geo_itrs_to_topocentric_icrs(
            pos_itrs, jd_u, ankara, include_light_time=True, aberration_mode="geometric"
        )
        ra_ast, dec_ast = geo_itrs_to_topocentric_icrs(
            pos_itrs, jd_u, ankara, include_light_time=True, aberration_mode="astrometric"
        )

        # 1. Light-time shift must be ~1.9 - 2.2 arcsec
        lt_shift = angular_separation_arcsec(ra_inst, dec_inst, ra_ret, dec_ret)
        assert 1.9 <= lt_shift <= 2.2

        # 2. Annual aberration difference (geometric vs astrometric) is seasonal ~10 - 20.5 arcsec
        aberr_shift = angular_separation_arcsec(ra_ret, dec_ret, ra_ast, dec_ast)
        assert 10.0 <= aberr_shift <= 20.6

        # 3. Verify physical sign directly against BCRS light-time vector r_sat_bcrs(t_emit) - r_obs_bcrs(t_obs)
        u_ret = radec_to_unit_vec(ra_ret, dec_ret)
        u_ast = radec_to_unit_vec(ra_ast, dec_ast)
        _, earth_vel = get_body_barycentric_posvel("earth", t_obs)
        v_e = earth_vel.xyz.to_value(u.km / u.s)
        assert float(np.dot(u_ast - u_ret, v_e)) < 0.0

        obs_xyz = ankara.to_earth_location().get_gcrs_posvel(t_obs)[0].xyz.to_value(u.km)
        cart = CartesianRepresentation(*(pos_itrs * u.km))
        sat_0 = ITRS(cart, obstime=t_obs).transform_to(GCRS(obstime=t_obs)).cartesian.xyz.to_value(u.km)
        tau = float(np.linalg.norm(sat_0 - obs_xyz)) / c_kms
        t_emit = t_obs - tau * u.s
        sat_e = ITRS(cart, obstime=t_emit).transform_to(GCRS(obstime=t_emit)).cartesian.xyz.to_value(u.km)
        bcrs_vec = (
            get_body_barycentric("earth", t_emit).xyz.to_value(u.km) + sat_e
        ) - (get_body_barycentric("earth", t_obs).xyz.to_value(u.km) + obs_xyz)
        u_bcrs = bcrs_vec / np.linalg.norm(bcrs_vec)
        bcrs_err_arcsec = math.degrees(math.acos(np.clip(float(np.dot(u_ast, u_bcrs)), -1.0, 1.0))) * 3600.0
        assert bcrs_err_arcsec < 0.01

    # Mode 1 geometric ephemeris converted to astrometric vs O4 unsupported frame error
    t0 = Time("2026-12-25T10:00:00", scale="utc")
    geom_path = tmp_path / "geom_ephem.csv"
    lines = ["Object,JD,RA_deg,Dec_deg"]
    obs_list = []
    for k in range(3):
        jd_k = float(t0.jd) + (k * 10.0) / 86400.0
        rg, dg = geo_itrs_to_topocentric_icrs(
            pos_itrs, jd_k, ankara, include_light_time=True, aberration_mode="geometric"
        )
        ra_wcs, dec_wcs = geo_itrs_to_topocentric_icrs(
            pos_itrs, jd_k, ankara, include_light_time=True, aberration_mode="astrometric"
        )
        lines.append(f"T3A_GEOM,{jd_k:.10f},{rg:.8f},{dg:.8f}")
        obs_list.append((f"AB_{k}.fit", jd_k, "UTC", 900.0, 900.0, ra_wcs, dec_wcs))
    geom_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    trk_res = _make_track_result(obs_list)
    matched_geom, _ = match_tracks_to_catalog(
        trk_res,
        geom_path,
        config=CatalogMatchingConfig(
            ephemeris_match_gate_arcsec=5.0,
            catalog_frame="topocentric_icrs",
            catalog_aberration_mode="geometric",
        ),
        observer_location=ankara,
        emit_warnings=False,
    )
    assert matched_geom.tracks[0].matched_object == "T3A_GEOM"
    assert matched_geom.tracks[0].o_c_rms_arcsec == pytest.approx(0.0, abs=0.02)

    # O4: Geocentric or TEME frame in Mode 1 must raise explicit ValueError
    for bad_frame in ("geocentric", "TEME", "itrs"):
        with pytest.raises(ValueError, match="Unsupported catalog_frame"):
            load_catalog(geom_path, catalog_frame=bad_frame)


def test_k3_o5_conjunction_ric_distance_check_sign_suspicion_and_tca_offset_flags(
    tmp_path: Path,
) -> None:
    """K3 & O5: Verify RIC vs Min Distance mismatch, inverted-RIC sign warning, and large |t - TCA| flags."""
    xlsx_path = tmp_path / "TKS_Conj_bad_ric.xlsx"
    wb = openpyxl.Workbook()
    ws_sp = wb.active
    ws_sp.title = "Final_Results_SP"
    ws_sp.append([xlsx_path.name])
    ws_sp.append([
        "TKS", "Sec.Obj.", "NORAD ID", "COSPAR ID", "SP Epoch (UTC)",
        "Min Distance [km]", "TCA (UTC)", "Radial [km]", "In Track [km]", "Cross Track [km]",
    ])
    # RIC norm is sqrt(30^2 + 40^2 + 0^2) = 50.0 km, deliberately disagreeing with Min Distance = 12.0 km
    ws_sp.append([
        "TÜRKSAT-3A", "OBJECT_X", "99999", "99001A", "24.12.2026 00:00:00",
        12.0000, "25.12.2026 10:00:00", 30.0, 40.0, 0.0,
    ])
    ws_cfg = wb.create_sheet("Configuration")
    ws_cfg.append(["Parameter", "Value"])
    ws_cfg.append(["TÜRKSAT-3A (33056 / 08030B)", "Lon=42.00°E (±0.10°)"])
    wb.save(xlsx_path)

    cat = load_catalog(xlsx_path)
    assert cat.conjunction_events[0].ric_distance_mismatch is True
    assert any("RIC norm" in w for w in cat.warnings)

    ankara = ObserverLocation(lat_deg=39.636389, lon_deg=32.804167, elevation_m=1050.0, source="test")
    tca_jd = float(Time("2026-12-25T10:00:00", scale="utc").jd)
    slot = cat.primary_slots[0]

    # Track 1: matches +RIC at t = TCA + 600s -> triggers large_tca_offset & ric_min_distance_mismatch
    obs_far = []
    for k, dt in enumerate((590.0, 600.0, 610.0)):
        tk = tca_jd + dt / 86400.0
        rk, dk = predict_geo_slot_topocentric_icrs(slot, tk, ankara, ric_offset_km=(30.0, 40.0, 0.0))
        obs_far.append((f"FAR_{k}.fit", tk, "UTC", 500.0, 500.0, rk, dk))
    matched_far, _ = match_tracks_to_catalog(
        _make_track_result(obs_far), cat, observer_location=ankara, emit_warnings=False
    )
    trk_far = matched_far.tracks[0]
    assert trk_far.match_quality == "conjunction_approx"
    assert "large_tca_offset" in trk_far.quality_flags
    assert "slot_box_uncertainty" in trk_far.quality_flags
    assert "ric_min_distance_mismatch" in trk_far.quality_flags

    # Track 2: placed at -RIC (-30, -40, 0) near TCA -> triggers inverted-RIC sign convention warning
    obs_inv = []
    for k, dt in enumerate((-5.0, 0.0, 5.0)):
        tk = tca_jd + dt / 86400.0
        rk, dk = predict_geo_slot_topocentric_icrs(slot, tk, ankara, ric_offset_km=(-30.0, -40.0, 0.0))
        obs_inv.append((f"INV_{k}.fit", tk, "UTC", 500.0, 500.0, rk, dk))
    matched_inv, _ = match_tracks_to_catalog(
        _make_track_result(obs_inv), cat, observer_location=ankara, emit_warnings=False
    )
    assert "ric_sign_suspect" in matched_inv.tracks[0].quality_flags
    assert any("inverted RIC" in w for w in matched_inv.warnings)


def test_d4_synthetic_timestamps_excluded_from_catalog_oc_matching(tmp_path: Path) -> None:
    """D4: Undated frames receiving synthetic ordering must never be matched or produce bogus O-C."""
    from dataclasses import replace

    xlsx_path = _build_conjunction_xlsx(tmp_path / "TKS_Conj_synth.xlsx")
    ankara = ObserverLocation(lat_deg=39.636389, lon_deg=32.804167, elevation_m=1050.0, source="test")
    slot = PrimaryGeoSlot(name="TÜRKSAT-3A", norad_id="33056", cospar_id="08030B", longitude_deg=42.0)

    # Compute sky position at J2000 (2451545.0) — previously synthetic fallback would match this!
    frames: list[FrameTrackingInput] = []
    for k in range(2):
        t_j2000 = 2451545.0 + (k * 10.0) / 86400.0
        rk, dk = predict_geo_slot_topocentric_icrs(slot, t_j2000, ankara)
        meta = replace(_make_meta(f"NO_TIME_{k}.fit", t_j2000), date_obs=None, jd=None, jd_mid=None)
        det = Detection(
            frame=f"NO_TIME_{k}.fit",
            date_obs=None,
            jd=None,
            jd_mid=None,
            detection_id="DET_0001",
            track_id=None,
            x=1000.0,
            y=1000.0,
            x_err=0.05,
            y_err=0.05,
            ra_deg=rk,
            dec_deg=dk,
            flux=12000.0,
            peak=1200.0,
            snr=40.0,
            npix=20,
            a=1.6,
            b=1.5,
            theta_deg=0.0,
            elongation=1.07,
            shape_class="point",
            object_class="target",
            tracking_mode_detected="NT",
            sep_flag=0,
            timesys="UTC",
        )
        res = FrameDetectionResult(
            metadata=meta,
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

    trk_res = track_frames(frames, emit_warnings=False)
    assert len(trk_res.tracks) == 1
    assert all(pt.is_synthetic_time for pt in trk_res.tracks[0].points)
    assert all(pt.jd_utc is None for pt in trk_res.tracks[0].points)

    matched, preds = match_tracks_to_catalog(
        trk_res, xlsx_path, observer_location=ankara, emit_warnings=False
    )
    trk = matched.tracks[0]
    assert trk.matched_object is None
    assert trk.o_c_rms_arcsec is None
    assert preds == {}
    assert "synthetic_time_excluded" in trk.quality_flags
    assert any("synthetic" in w.lower() for w in matched.warnings)


def test_azel_catalog_with_geometric_aberration_emits_warning(tmp_path: Path) -> None:
    """Az/El ephemeris combined with catalog_aberration_mode='geometric' must emit an explicit warning."""
    cat_path = tmp_path / "azel_ephem.csv"
    cat_path.write_text(
        "object,utc,az_deg,el_deg\n"
        "SAT_AZEL,2026-12-25T10:00:00,165.0,42.5\n"
        "SAT_AZEL,2026-12-25T10:01:00,165.1,42.5\n",
        encoding="utf-8",
    )
    ankara = ObserverLocation(lat_deg=39.636389, lon_deg=32.804167, elevation_m=1050.0, source="test")
    with pytest.warns(UserWarning, match="geometric.*Az/El"):
        cat = load_catalog(
            cat_path,
            catalog_frame="altaz",
            catalog_aberration_mode="geometric",
            observer_location=ankara,
        )
    assert len(cat.ephemerides) == 1
    assert any("geometric" in w.lower() and "az/el" in w.lower() for w in cat.warnings)


def test_tks_conj_current_format_configuration_and_name_normalization(tmp_path: Path) -> None:
    """Current TKS_Conj (Configuration + TÜRKSAT-*) matches events regardless of Turkish chars/case/separators."""
    xlsx_path = tmp_path / "TKS_Conj_current_norm.xlsx"
    wb = openpyxl.Workbook()
    ws_sp = wb.active
    ws_sp.title = "Final_Results_SP"
    ws_sp.append([xlsx_path.name])
    ws_sp.append([
        "TKS", "Sec.Obj.", "NORAD ID", "COSPAR ID", "SP Epoch (UTC)",
        "Min Distance [km]", "TCA (UTC)", "Radial [km]", "In Track [km]", "Cross Track [km]",
    ])
    # ASCII / lowercase / space variant in SP vs accented TÜRKSAT-3A in Configuration
    ws_sp.append([
        "turksat 3a", "COSMOS 2500", "40001", "14001A", "24.12.2026 00:00:00",
        10.0, "25.12.2026 10:00:00", -6.0, 8.0, 0.0,
    ])

    ws_tle = wb.create_sheet("Final_Results_TLE")
    ws_tle.append([xlsx_path.name])
    ws_tle.append([
        "TKS", "Sec.Obj.", "NORAD ID", "TLE Epoch (UTC)",
        "Min Distance [km]", "TCA (UTC)", "Radial [km]", "In Track [km]", "Cross Track [km]",
    ])
    # Different casing/accent for the same primary + secondary within 5-min bucket -> SP must win
    ws_tle.append([
        "TÜRKSAT-3A", "COSMOS 2500", "40001", "23.12.2026 23:00:00",
        12.0, "25.12.2026 10:00:05", -7.2, 9.6, 0.0,
    ])

    ws_cfg = wb.create_sheet("Configuration")
    ws_cfg.append(["Parameter", "Value"])
    ws_cfg.append([
        "TÜRKSAT-3A (33056 / 08030B)",
        "Lon=42.00°E (±0.10°) | HBR=15.0 m",
    ])
    wb.save(xlsx_path)

    cat = load_catalog(xlsx_path)
    assert cat.mode == "conjunction_workbook"
    assert len(cat.primary_slots) == 1
    assert cat.primary_slots[0].name == "TÜRKSAT-3A"
    assert not any("fallback" in w.lower() for w in cat.warnings)

    ankara = ObserverLocation(lat_deg=39.636389, lon_deg=32.804167, elevation_m=1050.0, source="test")
    tca_utc = float(Time("2026-12-25T10:00:00", scale="utc").jd)
    slot = cat.primary_slots[0]
    obs_list = []
    for k, dt in enumerate((-5.0, 0.0, 5.0)):
        t_k = tca_utc + dt / 86400.0
        rk, dk = predict_geo_slot_topocentric_icrs(slot, t_k, ankara, ric_offset_km=(-6.0, 8.0, 0.0))
        obs_list.append((f"CUR_{k}.fit", t_k, "UTC", 1000.0, 1000.0, rk, dk))

    matched, _ = match_tracks_to_catalog(
        _make_track_result(obs_list),
        cat,
        config=CatalogMatchingConfig(conjunction_match_gate_arcsec=1500.0, prefer_sp_over_tle=True),
        observer_location=ankara,
        emit_warnings=False,
    )
    trk = matched.tracks[0]
    assert trk.matched_object is not None
    assert trk.matched_object.startswith("COSMOS 2500 (SP")
    assert trk.matched_norad_id == "40001"
    assert trk.o_c_rms_arcsec == pytest.approx(0.0, abs=0.05)


def test_tks_conj_legacy_format_fallback_slots_and_compact_min_distance_header(
    tmp_path: Path,
) -> None:
    """Legacy TKS_Conj (Configuration_SP/TLE, Min Distance[km], TURKSAT-*) uses fallback slots & RIC check."""
    from astro_processor.catalog_matcher import _find_header_column
    from astro_processor.config import load_config

    # Direct header check: space-less Min Distance[km] matches canonical candidate
    assert (
        _find_header_column(["TKS", "Min Distance[km]", "TCA (UTC)"], ("min distance [km]",))
        == 1
    )

    # Verify config.yaml defines the expected 6 fallback TURKSAT GEO slots with 0.1 deg tolerance
    app_cfg = load_config(env_path=tmp_path / "nonexistent.env")
    slot_by_name = {s.name: s for s in app_cfg.catalog_matching.default_primary_geo_slots}
    assert slot_by_name["TURKSAT-3A"].longitude_deg == pytest.approx(42.0)
    assert slot_by_name["TURKSAT-4A"].longitude_deg == pytest.approx(42.0)
    assert slot_by_name["TURKSAT-5B"].longitude_deg == pytest.approx(42.0)
    assert slot_by_name["TURKSAT-6A"].longitude_deg == pytest.approx(42.0)
    assert slot_by_name["TURKSAT-4B"].longitude_deg == pytest.approx(50.0)
    assert slot_by_name["TURKSAT-5A"].longitude_deg == pytest.approx(31.0)
    assert all(s.box_tol_deg == pytest.approx(0.1) for s in slot_by_name.values())

    # Build legacy workbook: Configuration_SP + Configuration_TLE (no Configuration sheet),
    # space-less "Min Distance[km]" header, and ASCII TURKSAT-* names
    xlsx_path = tmp_path / "TKS_Conj_legacy_2025.xlsx"
    wb = openpyxl.Workbook()
    ws_sp = wb.active
    ws_sp.title = "Final_Results_SP"
    ws_sp.append([xlsx_path.name])
    ws_sp.append([
        "TKS", "Sec.Obj.", "NORAD ID", "COSPAR ID", "SP Epoch (UTC)",
        "Min Distance[km]", "TCA (UTC)", "Radial [km]", "In Track [km]", "Cross Track [km]",
    ])
    # Row 1: consistent RIC norm = sqrt(6^2 + 8^2 + 0^2) = 10.0 km against TURKSAT-4B (50.0 E)
    ws_sp.append([
        "TURKSAT-4B", "INTELSAT 904", "27380", "02007A", "24.12.2026 00:00:00",
        10.0, "25.12.2026 11:00:00", 6.0, -8.0, 0.0,
    ])
    # Row 2: deliberate RIC mismatch (norm=50.0 km vs Min Distance[km]=15.0 km) against TURKSAT-5A (31.0 E)
    ws_sp.append([
        "TURKSAT-5A", "BAD_RIC_OBJ", "55555", "20001A", "24.12.2026 00:00:00",
        15.0, "25.12.2026 11:30:00", 30.0, 40.0, 0.0,
    ])

    ws_cfg_sp = wb.create_sheet("Configuration_SP")
    ws_cfg_sp.append(["Parameter", "Value"])
    ws_cfg_sp.append(["Threshold", "25 km"])

    ws_cfg_tle = wb.create_sheet("Configuration_TLE")
    ws_cfg_tle.append(["Parameter", "Value"])
    ws_cfg_tle.append(["Threshold", "25 km"])
    wb.save(xlsx_path)

    cat = load_catalog(
        xlsx_path,
        default_primary_geo_slots=app_cfg.catalog_matching.default_primary_geo_slots,
    )
    assert cat.mode == "conjunction_workbook"
    assert len(cat.primary_slots) == 6
    assert any("fallback" in w.lower() and "default_primary_geo_slots" in w for w in cat.warnings)
    assert len(cat.conjunction_events) == 2

    ev_ok = next(e for e in cat.conjunction_events if e.secondary_name == "INTELSAT 904")
    ev_bad = next(e for e in cat.conjunction_events if e.secondary_name == "BAD_RIC_OBJ")
    assert ev_ok.min_distance_km == pytest.approx(10.0)
    assert ev_ok.ric_distance_mismatch is False
    assert ev_bad.min_distance_km == pytest.approx(15.0)
    assert ev_bad.ric_distance_mismatch is True
    assert any("RIC norm" in w and "BAD_RIC_OBJ" in w for w in cat.warnings)

    # Match a track at TURKSAT-4B (50.0 E) + RIC (6, -8, 0) km
    ankara = ObserverLocation(lat_deg=39.636389, lon_deg=32.804167, elevation_m=1050.0, source="test")
    tca_utc = float(Time("2026-12-25T11:00:00", scale="utc").jd)
    slot_4b = PrimaryGeoSlot(name="TURKSAT-4B", norad_id=None, cospar_id=None, longitude_deg=50.0, box_tol_deg=0.1)
    obs_list = []
    for k, dt in enumerate((-5.0, 0.0, 5.0)):
        t_k = tca_utc + dt / 86400.0
        rk, dk = predict_geo_slot_topocentric_icrs(slot_4b, t_k, ankara, ric_offset_km=(6.0, -8.0, 0.0))
        obs_list.append((f"LEG_{k}.fit", t_k, "UTC", 1024.0, 1024.0, rk, dk))

    matched, _ = match_tracks_to_catalog(
        _make_track_result(obs_list),
        cat,
        config=app_cfg.catalog_matching,
        observer_location=ankara,
        emit_warnings=False,
    )
    trk = matched.tracks[0]
    assert trk.matched_object == "INTELSAT 904 (SP vs TURKSAT-4B)"
    assert trk.matched_norad_id == "27380"
    assert trk.o_c_rms_arcsec == pytest.approx(0.0, abs=0.05)
    assert "slot_box_uncertainty" in trk.quality_flags

    # Explicitly disabling fallback slots leaves primary_slots empty
    cat_no_fb = load_catalog(xlsx_path, default_primary_geo_slots=())
    assert cat_no_fb.primary_slots == ()
    assert len(cat_no_fb.conjunction_events) == 2





def _fmt_dotted(t: Time) -> str:
    dt = t.utc.datetime
    return (
        f"{dt.day:2d}.{dt.month:2d}.{dt.year} "
        f"{dt.hour:2d}.{dt.minute:2d}.{dt.second:2d}"
    )


def _write_ecef_t3a(path: Path, *, with_velocity: bool = True) -> tuple[Path, Time, float, float]:
    """Write a slowly drifting GEO ECEF ephemeris (10 min steps); return analytic helpers."""
    r_km = 42164.0
    lon0 = math.radians(42.0)
    omega = 1.0e-5  # rad/s eastward drift in the Earth-fixed frame
    t0 = Time("2026-06-26T00:00:00", scale="utc")
    head = [
        "STATION NAME: ANKARA",
        "SATELLITE: TURKSAT-3A",
        "",
        "TIME                X (m)          Y (m)          Z (m)"
        + ("      Vx (m/s)    Vy (m/s)    Vz (m/s)" if with_velocity else ""),
    ]
    lines = list(head)
    for k in range(7):
        dt = 600.0 * k
        lam = lon0 + omega * dt
        x, y = r_km * 1e3 * math.cos(lam), r_km * 1e3 * math.sin(lam)
        row = f"{_fmt_dotted(t0 + dt * u.s)}  {x:.4f} {y:.4f} 0.0000"
        if with_velocity:
            vx, vy = -r_km * 1e3 * omega * math.sin(lam), r_km * 1e3 * omega * math.cos(lam)
            row += f" {vx:.6f} {vy:.6f} 0.0"
        lines.append(row)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, t0, r_km, omega


def test_ecef_t3a_header_and_dotted_time_parsing(tmp_path: Path) -> None:
    path, t0, _, _ = _write_ecef_t3a(tmp_path / "ECEF_T3A.txt")
    cat = load_catalog(path)
    assert cat.mode == "ephemeris"
    ser = cat.ephemerides[0]
    assert ser.object_name == "TURKSAT-3A"
    assert ser.station_name == "ANKARA"
    assert ser.is_ecef and ser.ecef_vel_kms is not None
    assert len(ser.jd_utc) == 7
    assert ser.jd_utc[0] == pytest.approx(float(t0.utc.jd), abs=1e-9)
    assert ser.ecef_pos_km[0, 0] == pytest.approx(42164.0 * math.cos(math.radians(42.0)), abs=1e-3)

    # Variable-spacing dotted forms incl. fractional seconds
    assert _parse_timestamp_to_jd_utc("26. 6.2026  0. 0. 0") == pytest.approx(
        float(Time("2026-06-26T00:00:00", scale="utc").jd)
    )
    assert _parse_timestamp_to_jd_utc(" 5. 7.2026 23.55. 0") == pytest.approx(
        float(Time("2026-07-05T23:55:00", scale="utc").jd)
    )
    assert _parse_timestamp_to_jd_utc(" 5. 7.2026 23.55. 0.5") == pytest.approx(
        float(Time("2026-07-05T23:55:00.5", scale="utc").jd)
    )


def test_ecef_hermite_light_time_vs_naive_itrs(tmp_path: Path) -> None:
    path, t0, r_km, omega = _write_ecef_t3a(tmp_path / "ECEF_T3A.txt")
    ser = load_catalog(path).ephemerides[0]
    ankara = ObserverLocation(lat_deg=39.636389, lon_deg=32.804167, elevation_m=1050.0, source="test")

    dt = 1500.0  # between 600 s knots
    t_obs = t0 + dt * u.s
    lam = math.radians(42.0) + omega * dt
    pos_exact = np.array([r_km * math.cos(lam), r_km * math.sin(lam), 0.0])

    # Cubic Hermite reproduces analytic ECEF position to < 1 m
    from astro_processor.catalog_matcher import _ecef_position_at

    assert np.linalg.norm(_ecef_position_at(ser, float(t_obs.utc.jd)) - pos_exact) < 1e-3

    ra, dec = interpolate_ephemeris_radec(
        ser, float(t_obs.utc.jd), observer_location=ankara, aberration_mode="astrometric"
    )
    # Reference: analytic ECEF position at the emission epoch, light-time rotated by the
    # existing (approved) static-ITRS routine.
    obs_ecef_km = np.array(
        [v.to_value(u.km) for v in ankara.to_earth_location().to_geocentric()]
    )
    tau = float(np.linalg.norm(pos_exact - obs_ecef_km)) / 299792.458
    lam_e = lam - omega * tau
    pos_emit = np.array([r_km * math.cos(lam_e), r_km * math.sin(lam_e), 0.0])
    ra_lt, dec_lt = geo_itrs_to_topocentric_icrs(
        pos_emit, float(t_obs.utc.jd), ankara, include_light_time=True
    )
    ra_n, dec_n = geo_itrs_to_topocentric_icrs(
        pos_exact, float(t_obs.utc.jd), ankara, include_light_time=False
    )
    assert angular_separation_arcsec(ra, dec, ra_lt, dec_lt) < 0.01
    naive_sep = angular_separation_arcsec(ra, dec, ra_n, dec_n)
    assert 1.5 < naive_sep < 2.6  # ~1.9" Earth rotation (+~0.3" sat drift)


def _mode2_track_inputs() -> tuple[object, ObserverLocation, PrimaryGeoSlot, float]:
    ankara = ObserverLocation(lat_deg=39.636389, lon_deg=32.804167, elevation_m=1050.0, source="test")
    slot = PrimaryGeoSlot(name="TURKSAT-3A", norad_id="33056", cospar_id=None, longitude_deg=42.0)
    t_ref = float(Time("2026-12-25T10:00:00", scale="utc").jd)
    obs = []
    for k in range(6):
        t_k = t_ref + 10.0 * k / 86400.0
        ra, dec = predict_geo_slot_topocentric_icrs(slot, t_k, ankara)
        # long stationary track sits 30" off the nominal slot
        obs.append((f"LONG_{k}.fit", t_k, "UTC", 1024.0, 1024.0, ra, dec + 30.0 / 3600.0))
    return _make_track_result(obs), ankara, slot, t_ref


def test_mode2_prefers_long_stationary_track_over_short_drifting(tmp_path: Path) -> None:
    base, ankara, slot, _ = _mode2_track_inputs()
    long_trk = base.tracks[0]
    long_trk = replace(long_trk, kinematic_class="geo_stationary_like", gap_count=0)
    # Short 2-point drifting track that fits the nominal slot *better* (zero O-C)
    short_pts = []
    for pt in long_trk.points[:2]:
        ra, dec = predict_geo_slot_topocentric_icrs(slot, pt.jd_utc, ankara)
        short_pts.append(replace(pt, ra_deg=ra, dec_deg=dec))
    short_trk = replace(
        long_trk,
        track_id="TRK_SHORT",
        points=tuple(short_pts),
        kinematic_class="geo_drifting",
        gap_count=1,
    )
    result = replace(base, tracks=(short_trk, long_trk))
    catalog = LoadedCatalog(path=tmp_path / "x.xlsx", mode="conjunction_workbook", primary_slots=(slot,))
    matched, preds = match_tracks_to_catalog(
        result,
        catalog,
        config=CatalogMatchingConfig(conjunction_match_gate_arcsec=1500.0),
        observer_location=ankara,
        emit_warnings=False,
    )
    by_id = {t.track_id: t for t in matched.tracks}
    assert by_id[long_trk.track_id].matched_object == "TURKSAT-3A"
    assert by_id["TRK_SHORT"].matched_object is None
    assert by_id[long_trk.track_id].o_c_rms_arcsec == pytest.approx(30.0, abs=0.5)
