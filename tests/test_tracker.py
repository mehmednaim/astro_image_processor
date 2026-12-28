"""Unit tests for multi-frame kinematic tracking and NT-first 3-layer star rejection."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import pytest

from astro_processor.config import TrackingConfig
from astro_processor.detector import Detection, FrameDetectionResult
from astro_processor.fits_io import FitsMetadata, TrackingHint, TrackingMode
from astro_processor.preview import save_tracking_preview
from astro_processor.tracker import (
    POD_CSV_COLUMNS,
    SIDEREAL_RATE_ARCSEC_PER_SEC,
    FrameTrackingInput,
    angular_separation_arcsec,
    save_tracks_csv,
    save_tracks_json,
    signed_ra_diff_deg,
    track_frames,
)
from astro_processor.wcs_solver import WcsSolveResult


def _make_meta(
    name: str,
    jd_mid: float,
    *,
    mode: TrackingMode = TrackingMode.NO_TRACKING,
    exptime_s: float = 5.0,
    pixel_scale_arcsec: float = 1.0,
    ra_deg: float = 260.0,
    dec_deg: float = -6.2,
    timesys: str = "UTC",
) -> FitsMetadata:
    return FitsMetadata(
        path=Path(name),
        file_size_bytes=1024,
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
        jd=jd_mid - 0.5 * exptime_s / 86400.0,
        jd_mid=jd_mid,
        exptime_s=exptime_s,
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
        estimated_pixel_scale_arcsec=pixel_scale_arcsec,
        ra_str="17 20 00",
        dec_str="-06 12 00",
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        airmass=None,
        site_lat="39 38 11",
        site_lon="32 48 15",
        has_wcs=True,
        tracking_mode=TrackingMode.AUTO,
        tracking_hint=TrackingHint(mode=mode, source="filename", raw_value=mode.value),
        timesys=timesys,
        jd_mid_source="jd_mid",
    )


def _make_det(
    frame: str,
    det_id: str,
    jd_mid: float,
    x: float,
    y: float,
    ra_deg: float | None,
    dec_deg: float | None,
    *,
    a: float = 1.6,
    b: float = 1.5,
    theta_deg: float = 0.0,
    shape_class: str = "point",
    object_class: str = "target",
    mode: TrackingMode = TrackingMode.NO_TRACKING,
    snr: float = 35.0,
    flux: float = 10000.0,
    near_edge: bool = False,
    is_saturated: bool = False,
    timesys: str = "UTC",
) -> Detection:
    return Detection(
        frame=frame,
        date_obs="2026-12-25T10:00:00",
        jd=jd_mid - 2.5 / 86400.0,
        jd_mid=jd_mid,
        detection_id=det_id,
        track_id=None,
        x=x,
        y=y,
        x_err=0.05,
        y_err=0.05,
        ra_deg=ra_deg % 360.0 if ra_deg is not None else None,
        dec_deg=dec_deg,
        flux=flux,
        peak=snr * 10.0,
        snr=snr,
        npix=24,
        a=a,
        b=b,
        theta_deg=theta_deg,
        elongation=a / max(b, 1e-6),
        shape_class=shape_class,
        object_class=object_class,
        tracking_mode_detected=mode.value,
        sep_flag=0,
        timesys=timesys,
        near_edge=near_edge,
        is_saturated=is_saturated,
    )


def _make_wcs(
    rms_arcsec: float = 0.6,
    corr_stars: tuple[tuple[float, float], ...] = (),
) -> WcsSolveResult:
    return WcsSolveResult(
        solved=True,
        wcs=None,
        wcs_header=None,
        method="xyls_directional",
        center_ra_deg=260.0,
        center_dec_deg=-6.2,
        pixel_scale_arcsec=1.0,
        rotation_deg=0.0,
        solve_time_s=0.1,
        wcs_header_path=None,
        wcs_fits_path=None,
        warnings=(),
        matched_stars=15,
        residual_rms_arcsec=rms_arcsec,
        corr_stars_radec_deg=corr_stars,
    )


def _make_frame_input(
    name: str,
    jd_mid: float,
    dets: list[Detection],
    *,
    mode: TrackingMode = TrackingMode.NO_TRACKING,
    dom_angle: float | None = 0.0,
    rms_arcsec: float = 0.6,
    corr_stars: tuple[tuple[float, float], ...] = (),
    timesys: str = "UTC",
    exptime_s: float = 5.0,
    pixel_scale_arcsec: float = 1.0,
) -> FrameTrackingInput:
    meta = _make_meta(
        name,
        jd_mid,
        mode=mode,
        exptime_s=exptime_s,
        pixel_scale_arcsec=pixel_scale_arcsec,
        timesys=timesys,
    )
    det_res = FrameDetectionResult(
        metadata=meta,
        is_calibrated=True,
        thresh_sigma_used=2.0,
        background_median=500.0,
        background_rms=15.0,
        raw_source_count=len(dets),
        filtered_hot_pixel_count=0,
        tracking_mode_detected=mode,
        tracking_confidence=0.95,
        streak_fraction=0.7 if mode == TrackingMode.NO_TRACKING else 0.05,
        dominant_streak_angle_deg=dom_angle,
        streak_angle_coherence=0.98 if dom_angle is not None else None,
        warnings=(),
        detections=tuple(dets),
    )
    return FrameTrackingInput(det_res, _make_wcs(rms_arcsec=rms_arcsec, corr_stars=corr_stars))


def test_nt_multilayer_star_rejection_kinematic_classes_and_moving_streak_rescue(
    tmp_path: Path,
) -> None:
    # Expected sidereal streak length at Dec=-6.2, scale=1.0"/px, exptime=5s:
    # L = 15.041 * 5 * cos(-6.2 deg) ≈ 74.76 px -> SEP a = sqrt(L^2/12 + b^2) ≈ 21.6 px
    sidereal_a = math.sqrt((74.76**2) / 12.0 + 1.5**2)
    jd0 = 2461400.0
    dt_s = 10.0
    cos_dec = math.cos(math.radians(-6.2))
    frames: list[FrameTrackingInput] = []

    corr_catalog = ((260.05, -6.10),)
    for k in range(4):
        t = jd0 + k * dt_s / 86400.0
        elapsed = k * dt_s
        name = f"NT_{k:02d}.fit"
        dets = [
            # 1. Stationary star streak (rejected by celestial_stationary)
            _make_det(
                name, "DET_S1", t, 400.0 - 150.0 * k, 500.0, 260.02, -6.18,
                a=sidereal_a, b=1.5, theta_deg=0.0, shape_class="streak", object_class="star",
            ),
            # 2. Single-frame star matching .corr catalog
            *(
                [
                    _make_det(
                        name, "DET_CORR", t, 700.0, 300.0, 260.0502, -6.1001,
                        a=sidereal_a, b=1.5, theta_deg=0.0, shape_class="streak", object_class="star",
                    )
                ]
                if k == 1
                else []
            ),
            # 3. Single-frame border-entering sidereal streak (rejected by nt_sidereal_morphology)
            *(
                [
                    _make_det(
                        name, "DET_NT1", t, 60.0, 900.0, 260.30, -6.30,
                        a=sidereal_a, b=1.5, theta_deg=0.0, shape_class="streak", object_class="star",
                    )
                ]
                if k == 2
                else []
            ),
            # 4. Co-located nominal GEO #1 (geo_stationary_like, +sidereal RA rate)
            _make_det(
                name, "DET_G1", t, 1000.0, 1000.0,
                260.00 + (SIDEREAL_RATE_ARCSEC_PER_SEC * elapsed) / 3600.0,
                -6.20,
                shape_class="point", object_class="target", snr=60.0,
            ),
            # 5. Co-located nominal GEO #2 only ~180" away (must never swap on frame 1!)
            _make_det(
                name, "DET_G2", t, 1000.0, 1180.0,
                260.00 + (SIDEREAL_RATE_ARCSEC_PER_SEC * elapsed) / 3600.0,
                -6.15,
                shape_class="point", object_class="target", snr=55.0,
            ),
            # 6. Drifting GEO (~1.5"/s in Dec + sidereal RA) -> geo_drifting
            _make_det(
                name, "DET_GD", t, 1300.0, 900.0 + 1.5 * elapsed,
                260.12 + (SIDEREAL_RATE_ARCSEC_PER_SEC * elapsed) / 3600.0,
                -6.22 + (1.5 * elapsed) / 3600.0,
                shape_class="point", object_class="target", snr=45.0,
            ),
            # 7. Fast non-GEO streak with DIFFERENT angle (45 deg) and length (160 px)
            # Detector labels it "star" in single-frame NT mode, tracker MUST still link it!
            _make_det(
                name, "DET_NG", t, 300.0 + 20.0 * elapsed, 300.0 + 20.0 * elapsed,
                259.85 + (20.0 * elapsed / cos_dec) / 3600.0,
                -6.35 + (20.0 * elapsed) / 3600.0,
                a=46.0, b=1.6, theta_deg=45.0, shape_class="streak", object_class="star", snr=50.0,
            ),
            # 8. Moving-streak RESCUE: celestially moving object whose pixel morphology
            # happens to match sidereal (L_star, theta_star) across all 4 frames!
            _make_det(
                name, "DET_RESC", t, 1200.0 + 15.0 * elapsed, 1500.0,
                260.20 + (30.0 * elapsed / cos_dec) / 3600.0,
                -6.02,
                a=sidereal_a, b=1.5, theta_deg=0.0, shape_class="streak", object_class="star", snr=40.0,
            ),
        ]
        frames.append(
            _make_frame_input(
                name, t, dets, mode=TrackingMode.NO_TRACKING, dom_angle=0.0, corr_stars=corr_catalog
            )
        )

    res = track_frames(frames, config=TrackingConfig(), emit_warnings=False)
    assert len(res.tracks) == 5

    # Verify all 3 star-rejection reasons fired cleanly
    reasons_seen = {r for rec in res.star_rejections for r in rec.reasons}
    assert "celestial_stationary" in reasons_seen
    assert "wcs_corr_catalog" in reasons_seen
    assert "nt_sidereal_morphology" in reasons_seen

    # Verify kinematic classes and rescued moving streak
    det_sets = [set(p.detection_id for p in trk.points) for trk in res.tracks]
    assert {"DET_G1"} in det_sets
    assert {"DET_G2"} in det_sets
    assert {"DET_GD"} in det_sets
    assert {"DET_NG"} in det_sets
    assert {"DET_RESC"} in det_sets

    by_det = {trk.points[0].detection_id: trk for trk in res.tracks}
    assert by_det["DET_G1"].kinematic_class == "geo_stationary_like"
    assert by_det["DET_G2"].kinematic_class == "geo_stationary_like"
    assert by_det["DET_GD"].kinematic_class == "geo_drifting"
    assert by_det["DET_NG"].kinematic_class == "non_geo"
    assert by_det["DET_RESC"].kinematic_class == "non_geo"
    assert all(len(t.points) == 4 for t in res.tracks)

    # Preview renders cleanly headless
    png = save_tracking_preview(res, tmp_path / "nt_track_preview.png", dpi=100)
    assert png.is_file() and png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_to_multiframe_tracking_rejects_point_stars_and_links_streak() -> None:
    jd0 = 2461400.1
    dt_s = 10.0
    frames: list[FrameTrackingInput] = []
    for k in range(3):
        t = jd0 + k * dt_s / 86400.0
        elapsed = k * dt_s
        name = f"TO_{k:02d}.fit"
        dets = [
            # Stationary TO point stars
            _make_det(name, "STAR_A", t, 300.0, 300.0, 180.01, 10.01, shape_class="point", object_class="star", mode=TrackingMode.TRACKING_ON),
            # 1-frame faint threshold point star (must NOT form a track)
            *(
                [_make_det(name, "STAR_1F", t, 900.0, 900.0, 180.12, 10.12, shape_class="point", object_class="star", mode=TrackingMode.TRACKING_ON)]
                if k == 1
                else []
            ),
            # Moving satellite streak
            _make_det(
                name, "SAT_STR", t, 500.0 + 18.0 * elapsed, 600.0 + 6.0 * elapsed,
                180.05 + (18.0 * elapsed) / 3600.0,
                10.05 + (6.0 * elapsed) / 3600.0,
                a=12.0, b=1.4, theta_deg=18.4, shape_class="streak", object_class="target", mode=TrackingMode.TRACKING_ON,
            ),
        ]
        frames.append(_make_frame_input(name, t, dets, mode=TrackingMode.TRACKING_ON, dom_angle=None))

    res = track_frames(frames, config=TrackingConfig(), emit_warnings=False)
    assert len(res.tracks) == 1
    assert len(res.tracks[0].points) == 3
    assert res.tracks[0].kinematic_class == "non_geo"
    assert any("to_unlinked_point_star" in r.reasons for r in res.star_rejections)


def test_ra_0_360_wraparound_stationary_star_and_crossing_target() -> None:
    jd0 = 2461400.2
    dt_s = 10.0
    # Stationary star straddling 359.9995 <-> 0.0004 (sep ~3.2" < 4.0")
    star_ras = [359.9995, 0.0004, 359.9998, 0.0003]
    # Moving target crossing RA = 0 deg smoothly eastward at ~21.6"/s (~0.06 deg per 10s)
    target_ras = [359.92, 359.98, 0.04, 0.10]

    frames: list[FrameTrackingInput] = []
    for k in range(4):
        t = jd0 + k * dt_s / 86400.0
        name = f"WRAP_{k:02d}.fit"
        dets = [
            _make_det(
                name, "WRAP_STAR", t, 400.0, 400.0, star_ras[k], 0.0,
                a=20.0, b=1.5, shape_class="streak", object_class="star",
            ),
            _make_det(
                name, "WRAP_SAT", t, 1000.0 + k * 216.0, 1000.0, target_ras[k], 0.0,
                shape_class="point", object_class="target",
            ),
        ]
        frames.append(_make_frame_input(name, t, dets, mode=TrackingMode.NO_TRACKING, dom_angle=0.0))

    res = track_frames(frames, config=TrackingConfig(), emit_warnings=False)
    assert len(res.tracks) == 1
    trk = res.tracks[0]
    assert len(trk.points) == 4
    assert trk.ra_rate_arcsec_s == pytest.approx(21.6, abs=0.2)
    assert signed_ra_diff_deg(0.04, 359.98) == pytest.approx(0.06, abs=1e-9)
    assert angular_separation_arcsec(359.9995, 0.0, 0.0004, 0.0) == pytest.approx(3.24, abs=0.05)


def test_gap_tolerance_two_missed_frames_and_quality_flags_in_pod_export(
    tmp_path: Path,
) -> None:
    jd0 = 2461400.3
    dt_s = 10.0
    frames: list[FrameTrackingInput] = []
    # 5-frame sequence missing frames 2 and 3 (2 consecutive missed frames)
    for k in range(5):
        t = jd0 + k * dt_s / 86400.0
        elapsed = k * dt_s
        name = f"GAP_{k:02d}.fit"
        dets: list[Detection] = []
        if k in (0, 1, 4):
            dets.append(
                _make_det(
                    name, f"SAT_{k}", t, 800.0 + k * 10.0, 900.0,
                    250.0 + (SIDEREAL_RATE_ARCSEC_PER_SEC * elapsed) / 3600.0,
                    -6.0,
                    shape_class="point",
                    object_class="target",
                    near_edge=(k == 1),
                    is_saturated=(k == 4),
                )
            )
        frames.append(_make_frame_input(name, t, dets, rms_arcsec=0.8 + 0.1 * k))

    res = track_frames(frames, config=TrackingConfig(max_missed_frames=2), emit_warnings=False)
    assert len(res.tracks) == 1
    trk = res.tracks[0]
    assert len(trk.points) == 3
    assert trk.gap_count == 1
    assert trk.max_consecutive_missed == 2
    assert [p.near_edge for p in trk.points] == [False, True, False]
    assert [p.is_saturated for p in trk.points] == [False, False, True]
    assert trk.points[2].wcs_rms_arcsec == pytest.approx(1.2, abs=1e-4)

    csv_path = save_tracks_csv(res, tmp_path / "tracks_pod.csv")
    json_path = save_tracks_json(res, tmp_path / "tracks_pod.json")
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == POD_CSV_COLUMNS
        rows = list(reader)
    assert len(rows) == 3
    assert rows[1]["near_edge"] == "True"
    assert rows[2]["is_saturated"] == "True"
    assert float(rows[2]["wcs_rms_arcsec"]) == pytest.approx(1.2, abs=1e-3)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["track_count"] == 1
    assert payload["observation_count"] == 3
    assert payload["observations"][0]["track_id"] == trk.track_id


def test_long_arc_nt_geo_constant_declination_prior() -> None:
    """Over 74 min (18.5 deg RA), GEO prior must stay on constant Dec instead of curving toward equator."""
    jd0 = 2459792.27068866
    dt_s = 4428.0
    f0 = _make_frame_input(
        "NT_0310.fit",
        jd0,
        [
            _make_det("NT_0310.fit", "T5B", jd0, 985.5, 1002.7, 269.68308, -6.24295, shape_class="point"),
        ],
    )
    jd1 = jd0 + dt_s / 86400.0
    f1 = _make_frame_input(
        "NT_0813.fit",
        jd1,
        [
            # True GEO moved ~18.501 deg in RA and drifted slightly to Dec = -6.269
            _make_det("NT_0813.fit", "T5B_1", jd1, 992.0, 1078.0, 288.18448, -6.26915, shape_class="point"),
            # Decoy blob near the erroneous great-circle equator-curved prediction (Dec ≈ -5.92)
            _make_det("NT_0813.fit", "DECOY", jd1, 1025.0, 2039.0, 288.19119, -5.92000, shape_class="point"),
        ],
    )
    res = track_frames(
        [f0, f1],
        config=TrackingConfig(birth_nt_point_gate_arcsec=60.0, birth_nt_drift_tol_arcsec_s=0.1),
        emit_warnings=False,
    )
    assert len(res.tracks) == 1
    assert [p.detection_id for p in res.tracks[0].points] == ["T5B", "T5B_1"]
    assert res.tracks[0].kinematic_class == "geo_stationary_like"


def test_layer1b_protects_nt_geo_crossing_star_and_enforces_cluster_spread() -> None:
    """O3: NT point GEO crossing a stationary star must not be swallowed, and chained slow movers survive."""
    jd0 = 2461400.5
    dt_s = 10.0
    star_ra = 260.0 + (SIDEREAL_RATE_ARCSEC_PER_SEC * 10.0) / 3600.0  # GEO reaches star at k=1!
    star_dec = -6.2

    nt_frames: list[FrameTrackingInput] = []
    for k in range(3):
        t = jd0 + k * dt_s / 86400.0
        elapsed = k * dt_s
        name = f"NT_CROSS_{k}.fit"
        geo_ra = 260.0 + (SIDEREAL_RATE_ARCSEC_PER_SEC * elapsed) / 3600.0
        dets = [
            # Round NT GEO point source (at k=1 it lands right on star_ra, star_dec!)
            _make_det(
                name, f"GEO_{k}", t, 1000.0, 1000.0, geo_ra, star_dec,
                shape_class="point", object_class="target", snr=50.0,
            ),
        ]
        # Background star streak present in k=0 and k=2 (blended/occulted at k=1)
        if k in (0, 2):
            dets.append(
                _make_det(
                    name, f"STAR_{k}", t, 1150.0 - 150.0 * k, 1000.0, star_ra, star_dec,
                    a=21.6, b=1.5, theta_deg=0.0, shape_class="streak", object_class="star",
                )
            )
        nt_frames.append(_make_frame_input(name, t, dets, mode=TrackingMode.NO_TRACKING))

    res_nt = track_frames(nt_frames, config=TrackingConfig(), emit_warnings=False)
    assert len(res_nt.tracks) == 1
    assert [p.detection_id for p in res_nt.tracks[0].points] == ["GEO_0", "GEO_1", "GEO_2"]
    rejected_ids = {r.detection_id for r in res_nt.star_rejections}
    assert {"STAR_0", "STAR_2"}.issubset(rejected_ids)
    assert "GEO_1" not in rejected_ids

    # TO slow mover stepping 2.2"/frame (< 4.0" pair tol) over 4 frames (total span 6.6" > 1.25 * 4.0")
    # must NOT be chained into celestial_stationary!
    to_frames: list[FrameTrackingInput] = []
    for k in range(4):
        t = jd0 + k * dt_s / 86400.0
        name = f"TO_SLOW_{k}.fit"
        mover_ra = 180.0 + (2.2 * k) / 3600.0
        dets = [
            _make_det(
                name, f"SLOW_{k}", t, 500.0 + 2.2 * k, 500.0, mover_ra, 0.0,
                shape_class="point", object_class="target", mode=TrackingMode.TRACKING_ON,
            ),
        ]
        to_frames.append(_make_frame_input(name, t, dets, mode=TrackingMode.TRACKING_ON, dom_angle=None))

    res_to = track_frames(
        to_frames,
        config=TrackingConfig(star_celestial_tol_arcsec=4.0, star_wcs_rms_multiplier=1.0),
        emit_warnings=False,
    )
    assert len(res_to.tracks) == 1
    assert len(res_to.tracks[0].points) == 4
    assert not any("celestial_stationary" in r.reasons for r in res_to.star_rejections)

