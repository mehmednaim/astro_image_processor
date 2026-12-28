"""Multi-frame kinematic satellite tracking and NT-first 3-layer star rejection."""

from __future__ import annotations

import csv
import json
import math
import warnings as py_warnings
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from astro_processor.config import TrackingConfig
from astro_processor.detector import Detection, FrameDetectionResult
from astro_processor.fits_io import TrackingMode, jd_to_astropy_time
from astro_processor.streak_detector import estimate_expected_streak_length_px
from astro_processor.wcs_solver import WcsSolveResult

SIDEREAL_RATE_ARCSEC_PER_SEC: float = 15.0410686
_ARCSEC_PER_RAD: float = 206264.80624709636
_RAD_PER_ARCSEC: float = 1.0 / _ARCSEC_PER_RAD
_LARGE_COST: float = 1e9

POD_CSV_COLUMNS: tuple[str, ...] = (
    "track_id",
    "matched_object",
    "jd_mid",
    "timesys",
    "ra_deg",
    "dec_deg",
    "x",
    "y",
    "snr",
    "wcs_rms_arcsec",
    "near_edge",
    "is_saturated",
    "o_c_ra_arcsec",
    "o_c_dec_arcsec",
    "o_c_sep_arcsec",
)


# ---------------------------------------------------------------------------
# Wrap-safe spherical geometry helpers (S^2 unit-vector & Vincenty formulas)
# ---------------------------------------------------------------------------


def wrap_ra_deg(ra_deg: float) -> float:
    """Wrap Right Ascension in degrees cleanly into ``[0, 360)``."""
    return float(ra_deg % 360.0)


def signed_ra_diff_deg(ra_obs_deg: float, ra_ref_deg: float) -> float:
    """Return shortest signed RA difference ``ra_obs - ra_ref`` in ``[-180, +180)`` deg."""
    return float(((ra_obs_deg - ra_ref_deg + 180.0) % 360.0) - 180.0)


def tangent_offsets_arcsec(
    ra1_deg: float,
    dec1_deg: float,
    ra2_deg: float,
    dec2_deg: float,
) -> tuple[float, float]:
    """Return tangent-plane sky offsets ``(d_ra_cos_dec_arcsec, d_dec_arcsec)`` for point1 - point2."""
    d_ra_deg = signed_ra_diff_deg(ra1_deg, ra2_deg)
    mean_dec_rad = math.radians(0.5 * (dec1_deg + dec2_deg))
    d_ra_cos_dec = 3600.0 * d_ra_deg * math.cos(mean_dec_rad)
    d_dec = 3600.0 * (dec1_deg - dec2_deg)
    return float(d_ra_cos_dec), float(d_dec)


def angular_separation_arcsec(
    ra1_deg: float,
    dec1_deg: float,
    ra2_deg: float,
    dec2_deg: float,
) -> float:
    """Compute exact great-circle angular separation in arcseconds via Vincenty formula."""
    phi1 = math.radians(dec1_deg)
    phi2 = math.radians(dec2_deg)
    d_lam = math.radians(signed_ra_diff_deg(ra1_deg, ra2_deg))
    sin_p1, cos_p1 = math.sin(phi1), math.cos(phi1)
    sin_p2, cos_p2 = math.sin(phi2), math.cos(phi2)
    sin_dl, cos_dl = math.sin(d_lam), math.cos(d_lam)

    num_x = cos_p2 * sin_dl
    num_y = cos_p1 * sin_p2 - sin_p1 * cos_p2 * cos_dl
    num = math.hypot(num_x, num_y)
    den = sin_p1 * sin_p2 + cos_p1 * cos_p2 * cos_dl
    sep_rad = math.atan2(num, den)
    return float(sep_rad * _ARCSEC_PER_RAD)


def radec_to_unit_vec(ra_deg: float, dec_deg: float) -> np.ndarray:
    """Convert ``(ra_deg, dec_deg)`` to a 3D unit vector on ``S^2``."""
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    cos_dec = math.cos(dec)
    return np.array(
        [cos_dec * math.cos(ra), cos_dec * math.sin(ra), math.sin(dec)],
        dtype=np.float64,
    )


def unit_vec_to_radec(u_vec: np.ndarray) -> tuple[float, float]:
    """Convert a 3D vector to ``(ra_deg in [0, 360), dec_deg in [-90, 90])``."""
    norm = float(np.linalg.norm(u_vec))
    if norm <= 0.0 or not np.isfinite(norm):
        return 0.0, 0.0
    x, y, z = float(u_vec[0] / norm), float(u_vec[1] / norm), float(u_vec[2] / norm)
    z = max(-1.0, min(1.0, z))
    ra = math.degrees(math.atan2(y, x)) % 360.0
    dec = math.degrees(math.asin(z))
    return float(ra), float(dec)


def propagate_unit_vec(
    u_pos: np.ndarray,
    u_vel_per_s: np.ndarray,
    dt_s: float,
) -> np.ndarray:
    """Propagate position ``u_pos`` along its great circle using tangent velocity ``u_vel_per_s``."""
    u = u_pos / max(float(np.linalg.norm(u_pos)), 1e-15)
    v_tan = u_vel_per_s - float(np.dot(u_vel_per_s, u)) * u
    omega = float(np.linalg.norm(v_tan))
    angle = omega * float(dt_s)
    if abs(angle) <= 1e-12 or not np.isfinite(angle):
        return u.copy()
    axis_dir = v_tan / omega
    u_next = math.cos(angle) * u + math.sin(angle) * axis_dir
    return u_next / max(float(np.linalg.norm(u_next)), 1e-15)


def _sidereal_ra_velocity_vec(ra_deg: float, dec_deg: float) -> np.ndarray:
    """Return 3D tangent velocity vector for a GEO-like object drifting at +omega_sidereal in RA."""
    ra = math.radians(ra_deg)
    cos_dec = math.cos(math.radians(dec_deg))
    d_ra_rad_s = SIDEREAL_RATE_ARCSEC_PER_SEC * _RAD_PER_ARCSEC
    # du/dt = d_ra/dt * (-cos(dec) sin(ra), cos(dec) cos(ra), 0)
    return d_ra_rad_s * np.array(
        [-cos_dec * math.sin(ra), cos_dec * math.cos(ra), 0.0],
        dtype=np.float64,
    )


def _propagate_sidereal_ra(ra_deg: float, dec_deg: float, dt_s: float) -> tuple[float, float]:
    """Propagate a GEO-like position along a constant-declination small circle (celestial pole rotation)."""
    return wrap_ra_deg(ra_deg + (SIDEREAL_RATE_ARCSEC_PER_SEC * float(dt_s)) / 3600.0), float(dec_deg)


def _great_circle_velocity(
    u_prev: np.ndarray,
    u_curr: np.ndarray,
    dt_s: float,
) -> np.ndarray:
    """Compute tangent angular velocity vector at ``u_curr`` reaching ``u_curr`` from ``u_prev`` in ``dt_s``."""
    if dt_s <= 1e-9:
        return np.zeros(3, dtype=np.float64)
    u0 = u_prev / max(float(np.linalg.norm(u_prev)), 1e-15)
    u1 = u_curr / max(float(np.linalg.norm(u_curr)), 1e-15)
    dot = max(-1.0, min(1.0, float(np.dot(u0, u1))))
    angle = math.acos(dot)
    if angle <= 1e-12:
        return np.zeros(3, dtype=np.float64)
    # Velocity tangent at u1 pointing away from u0 along the great circle
    tangent = float(np.dot(u0, u1)) * u1 - u0
    t_norm = float(np.linalg.norm(tangent))
    if t_norm <= 1e-15:
        return np.zeros(3, dtype=np.float64)
    return (angle / float(dt_s)) * (tangent / t_norm)


def _transport_velocity_to(
    u_vel: np.ndarray,
    u_new: np.ndarray,
) -> np.ndarray:
    """Parallel-project tangent velocity ``u_vel`` onto the tangent plane at ``u_new``."""
    speed = float(np.linalg.norm(u_vel))
    if speed <= 1e-15:
        return np.zeros(3, dtype=np.float64)
    v_proj = u_vel - float(np.dot(u_vel, u_new)) * u_new
    p_norm = float(np.linalg.norm(v_proj))
    if p_norm <= 1e-15:
        return np.zeros(3, dtype=np.float64)
    return v_proj * (speed / p_norm)


def _angle_diff_180_deg(theta1_deg: float, theta2_deg: float) -> float:
    """Return undirected line-orientation difference in ``[0, 90]`` degrees."""
    diff = abs((theta1_deg - theta2_deg + 90.0) % 180.0 - 90.0)
    return float(diff)


def _deconvolved_length_px(det: Detection) -> float:
    """Estimate trail length in pixels from SEP semi-axes (L ≈ sqrt(12 * max(0, a^2 - b^2)))."""
    diff_sq = max(0.0, float(det.a) ** 2 - float(det.b) ** 2)
    return float(math.sqrt(12.0 * diff_sq))


# ---------------------------------------------------------------------------
# Public dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameTrackingInput:
    """Detection result paired with its optional WCS solution metadata."""

    detection_result: FrameDetectionResult
    wcs_result: WcsSolveResult | None = None


@dataclass(frozen=True)
class TrackPoint:
    """Single POD-ready astrometric observation belonging to a linked track."""

    track_id: str
    frame: str
    frame_index: int
    detection_id: str
    jd_mid: float | None
    jd_utc: float | None
    timesys: str
    ra_deg: float | None
    dec_deg: float | None
    x: float
    y: float
    x_err: float | None
    y_err: float | None
    snr: float
    flux: float
    elongation: float
    theta_deg: float
    shape_class: str
    wcs_rms_arcsec: float | None
    near_edge: bool
    is_saturated: bool
    matched_object: str | None = None
    o_c_ra_arcsec: float | None = None
    o_c_dec_arcsec: float | None = None
    o_c_sep_arcsec: float | None = None
    is_synthetic_time: bool = False

    def to_pod_record(self) -> dict[str, Any]:
        """Serialize point to a flat dictionary matching ``POD_CSV_COLUMNS``."""
        return {
            "track_id": self.track_id,
            "matched_object": self.matched_object,
            "jd_mid": self.jd_mid,
            "timesys": self.timesys,
            "ra_deg": round(self.ra_deg, 7) if self.ra_deg is not None else None,
            "dec_deg": round(self.dec_deg, 7) if self.dec_deg is not None else None,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "snr": round(self.snr, 3),
            "wcs_rms_arcsec": (
                round(self.wcs_rms_arcsec, 4)
                if self.wcs_rms_arcsec is not None
                else None
            ),
            "near_edge": self.near_edge,
            "is_saturated": self.is_saturated,
            "o_c_ra_arcsec": (
                round(self.o_c_ra_arcsec, 4)
                if self.o_c_ra_arcsec is not None
                else None
            ),
            "o_c_dec_arcsec": (
                round(self.o_c_dec_arcsec, 4)
                if self.o_c_dec_arcsec is not None
                else None
            ),
            "o_c_sep_arcsec": (
                round(self.o_c_sep_arcsec, 4)
                if self.o_c_sep_arcsec is not None
                else None
            ),
        }


@dataclass(frozen=True)
class Track:
    """Linked multi-frame object trajectory with kinematic summary and optional catalog match."""

    track_id: str
    points: tuple[TrackPoint, ...]
    kinematic_class: str  # "geo_stationary_like", "geo_drifting", "non_geo", "unknown"
    ra_rate_arcsec_s: float | None
    dec_rate_arcsec_s: float | None
    raw_ra_coord_rate_arcsec_s: float | None
    earth_fixed_drift_arcsec_s: float | None
    gap_count: int
    max_consecutive_missed: int
    matched_object: str | None = None
    matched_norad_id: str | None = None
    match_mode: str | None = None
    o_c_rms_arcsec: float | None = None
    match_quality: str | None = None
    quality_flags: tuple[str, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        """Serialize track-level metadata to a JSON-ready dictionary."""
        return {
            "track_id": self.track_id,
            "num_points": len(self.points),
            "frames": [p.frame for p in self.points],
            "kinematic_class": self.kinematic_class,
            "ra_rate_arcsec_s": (
                round(self.ra_rate_arcsec_s, 5)
                if self.ra_rate_arcsec_s is not None
                else None
            ),
            "dec_rate_arcsec_s": (
                round(self.dec_rate_arcsec_s, 5)
                if self.dec_rate_arcsec_s is not None
                else None
            ),
            "raw_ra_coord_rate_arcsec_s": (
                round(self.raw_ra_coord_rate_arcsec_s, 5)
                if self.raw_ra_coord_rate_arcsec_s is not None
                else None
            ),
            "earth_fixed_drift_arcsec_s": (
                round(self.earth_fixed_drift_arcsec_s, 5)
                if self.earth_fixed_drift_arcsec_s is not None
                else None
            ),
            "gap_count": self.gap_count,
            "max_consecutive_missed": self.max_consecutive_missed,
            "matched_object": self.matched_object,
            "matched_norad_id": self.matched_norad_id,
            "match_mode": self.match_mode,
            "match_quality": self.match_quality,
            "quality_flags": list(self.quality_flags),
            "o_c_rms_arcsec": (
                round(self.o_c_rms_arcsec, 4)
                if self.o_c_rms_arcsec is not None
                else None
            ),
        }


@dataclass(frozen=True)
class StarRejectionRecord:
    """Audit record documenting why a detection was rejected as a star."""

    frame: str
    detection_id: str
    x: float
    y: float
    ra_deg: float | None
    dec_deg: float | None
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "detection_id": self.detection_id,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "ra_deg": round(self.ra_deg, 7) if self.ra_deg is not None else None,
            "dec_deg": round(self.dec_deg, 7) if self.dec_deg is not None else None,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class MultiFrameTrackingResult:
    """Complete output of multi-frame tracking and optional catalog matching."""

    tracks: tuple[Track, ...]
    enriched_frames: tuple[FrameDetectionResult, ...]
    star_rejections: tuple[StarRejectionRecord, ...]
    warnings: tuple[str, ...]

    @property
    def observations(self) -> tuple[TrackPoint, ...]:
        """Return all track points sorted by ``(track_id, jd_utc or 0)``."""
        pts = [pt for trk in self.tracks for pt in trk.points]
        pts.sort(key=lambda p: (p.track_id, p.jd_utc if p.jd_utc is not None else float(p.frame_index)))
        return tuple(pts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize complete tracking result (tracks, rejections, warnings, POD observations)."""
        reason_counts: dict[str, int] = defaultdict(int)
        for rec in self.star_rejections:
            for r in rec.reasons:
                reason_counts[r] += 1
        return {
            "schema_version": "1.0",
            "frame_count": len(self.enriched_frames),
            "track_count": len(self.tracks),
            "observation_count": sum(len(t.points) for t in self.tracks),
            "star_rejection_count": len(self.star_rejections),
            "star_rejection_reasons": dict(sorted(reason_counts.items())),
            "warnings": list(self.warnings),
            "tracks": [t.to_summary_dict() for t in self.tracks],
            "star_rejections": [r.to_dict() for r in self.star_rejections],
            "observations": [p.to_pod_record() for p in self.observations],
        }


# ---------------------------------------------------------------------------
# Internal normalization & multi-layer star rejection
# ---------------------------------------------------------------------------


@dataclass
class _DetNode:
    frame_idx: int
    det_idx: int
    frame: str
    jd_mid: float | None
    jd_utc: float
    timesys: str
    exptime_s: float | None
    mode: TrackingMode | None
    det: Detection
    wcs_rms_arcsec: float | None
    u_vec: np.ndarray | None
    reasons: set[str]
    is_synthetic_time: bool = False


@dataclass
class _FrameState:
    frame_idx: int
    det_res: FrameDetectionResult
    wcs_res: WcsSolveResult | None
    jd_utc: float
    wcs_rms_arcsec: float | None
    expected_streak_len_px: float | None
    expected_streak_angle_deg: float | None
    nodes: list[_DetNode]
    is_synthetic_time: bool = False


def _normalize_frame_inputs(
    frames: Sequence[
        FrameTrackingInput
        | tuple[FrameDetectionResult, WcsSolveResult | None]
        | FrameDetectionResult
    ],
) -> list[FrameTrackingInput]:
    normalized: list[FrameTrackingInput] = []
    for item in frames:
        if isinstance(item, FrameTrackingInput):
            normalized.append(item)
        elif isinstance(item, tuple) and len(item) == 2:
            normalized.append(FrameTrackingInput(detection_result=item[0], wcs_result=item[1]))
        elif isinstance(item, FrameDetectionResult):
            normalized.append(FrameTrackingInput(detection_result=item, wcs_result=None))
        else:
            raise TypeError(f"Unsupported frame input type: {type(item)!r}")
    return normalized


def _frame_jd_utc(
    det_res: FrameDetectionResult, fallback_idx: int
) -> tuple[float, bool, str | None]:
    meta = det_res.metadata
    ref_jd = meta.jd_mid if meta.jd_mid is not None else meta.jd
    if ref_jd is not None:
        t = jd_to_astropy_time(ref_jd, meta.timesys)
        return float(t.utc.jd), False, None
    return (
        2451545.0 + fallback_idx * 10.0 / 86400.0,
        True,
        f"Frame {meta.path.name} has no jd_mid/jd; assigning synthetic 10s cadence ordering.",
    )


def _pair_star_tol_arcsec(
    rms_i: float | None,
    rms_j: float | None,
    cfg: TrackingConfig,
) -> float:
    si = rms_i if rms_i is not None and rms_i > 0.0 else 1.0
    sj = rms_j if rms_j is not None and rms_j > 0.0 else 1.0
    scaled = cfg.star_wcs_rms_multiplier * math.hypot(si, sj)
    return float(min(cfg.max_star_celestial_tol_arcsec, max(cfg.star_celestial_tol_arcsec, scaled)))


def _westward_ra_angle_deg(wcs_res: WcsSolveResult | None, det_res: FrameDetectionResult) -> float | None:
    """Compute the pixel-space streak angle (deg in [-90, 90]) of westward sidereal drift (-RA)."""
    if wcs_res is None or not wcs_res.solved or wcs_res.wcs is None:
        return None
    meta = det_res.metadata
    ra_c = meta.ra_deg if meta.ra_deg is not None else wcs_res.center_ra_deg
    dec_c = meta.dec_deg if meta.dec_deg is not None else wcs_res.center_dec_deg
    if ra_c is None or dec_c is None:
        return None
    try:
        x0, y0 = wcs_res.wcs.all_world2pix(ra_c, dec_c, 0)
        x1, y1 = wcs_res.wcs.all_world2pix((ra_c - 0.01) % 360.0, dec_c, 0)
        dx = float(x1 - x0)
        dy = float(y1 - y0)
        if not (math.isfinite(dx) and math.isfinite(dy)) or math.hypot(dx, dy) <= 1e-6:
            return None
        ang = math.degrees(math.atan2(dy, dx))
        # Wrap to [-90, 90] matching SEP undirected line orientation
        return float(((ang + 90.0) % 180.0) - 90.0)
    except Exception:
        return None


def _estimate_frame_nt_streak_params(
    det_res: FrameDetectionResult,
    wcs_res: WcsSolveResult | None,
    nodes: Sequence[_DetNode],
) -> tuple[float | None, float | None]:
    meta = det_res.metadata
    exp_len = estimate_expected_streak_length_px(meta)
    if exp_len is None:
        # Fallback from stationary/star elongated detections
        lengths = [
            _deconvolved_length_px(n.det)
            for n in nodes
            if n.det.shape_class == "streak"
            and (
                "celestial_stationary" in n.reasons
                or "wcs_corr_catalog" in n.reasons
                or n.det.object_class == "star"
            )
        ]
        if lengths:
            exp_len = float(max(5.0, float(np.median(lengths))))

    exp_angle = det_res.dominant_streak_angle_deg
    if exp_angle is None:
        exp_angle = _westward_ra_angle_deg(wcs_res, det_res)
    return exp_len, exp_angle


def _rescue_moving_nt_streaks(
    flagged_morph_nodes: list[_DetNode],
    cfg: TrackingConfig,
) -> set[tuple[int, int]]:
    """Rescue NT sidereal-morphology streaks that show consistent celestial motion across frames.

    Protects real satellites/debris whose instantaneous trail happens to match sidereal
    length and orientation from being discarded as single-frame/short-lived stars.
    """
    if len(flagged_morph_nodes) < 2:
        return set()

    by_frame: dict[int, list[_DetNode]] = defaultdict(list)
    for node in flagged_morph_nodes:
        by_frame[node.frame_idx].append(node)
    frame_indices = sorted(by_frame.keys())
    if len(frame_indices) < 2:
        return set()

    rescued: set[tuple[int, int]] = set()
    min_move_arcsec = 2.5 * cfg.star_celestial_tol_arcsec

    # Check 3+ frame constant-velocity celestial chains
    if len(frame_indices) >= max(2, cfg.nt_rescue_min_frames):
        # Greedy seed pair search for moving chains
        for i_pos in range(len(frame_indices)):
            f0 = frame_indices[i_pos]
            for n0 in by_frame[f0]:
                if n0.det.ra_deg is None or n0.det.dec_deg is None or n0.u_vec is None:
                    continue
                for j_pos in range(i_pos + 1, len(frame_indices)):
                    f1 = frame_indices[j_pos]
                    if (f1 - f0) > (cfg.max_missed_frames + 1):
                        break
                    for n1 in by_frame[f1]:
                        if n1.det.ra_deg is None or n1.det.dec_deg is None or n1.u_vec is None:
                            continue
                        dt01 = (n1.jd_utc - n0.jd_utc) * 86400.0
                        if dt01 <= 0.0:
                            continue
                        sep01 = angular_separation_arcsec(
                            n0.det.ra_deg, n0.det.dec_deg, n1.det.ra_deg, n1.det.dec_deg
                        )
                        if sep01 <= min_move_arcsec:
                            continue
                        if sep01 / dt01 > cfg.max_angular_rate_arcsec_s:
                            continue
                        u_vel = _great_circle_velocity(n0.u_vec, n1.u_vec, dt01)
                        chain = [n0, n1]
                        last_n = n1
                        for k_pos in range(j_pos + 1, len(frame_indices)):
                            fk = frame_indices[k_pos]
                            if (fk - last_n.frame_idx) > (cfg.max_missed_frames + 1):
                                break
                            best_nk: _DetNode | None = None
                            best_err = cfg.confirm_gate_arcsec
                            for nk in by_frame[fk]:
                                if nk.det.ra_deg is None or nk.det.dec_deg is None:
                                    continue
                                dtk = (nk.jd_utc - last_n.jd_utc) * 86400.0
                                if dtk <= 0.0:
                                    continue
                                u_pred = propagate_unit_vec(last_n.u_vec, u_vel, dtk)  # type: ignore[arg-type]
                                ra_p, dec_p = unit_vec_to_radec(u_pred)
                                err = angular_separation_arcsec(
                                    ra_p, dec_p, nk.det.ra_deg, nk.det.dec_deg
                                )
                                if err <= best_err:
                                    best_err = err
                                    best_nk = nk
                            if best_nk is not None and best_nk.u_vec is not None:
                                dtk = (best_nk.jd_utc - last_n.jd_utc) * 86400.0
                                step_sep = angular_separation_arcsec(
                                    last_n.det.ra_deg,  # type: ignore[arg-type]
                                    last_n.det.dec_deg,  # type: ignore[arg-type]
                                    best_nk.det.ra_deg,  # type: ignore[arg-type]
                                    best_nk.det.dec_deg,  # type: ignore[arg-type]
                                )
                                if step_sep > min_move_arcsec:
                                    v_meas = _great_circle_velocity(last_n.u_vec, best_nk.u_vec, dtk)  # type: ignore[arg-type]
                                    v_pred = _transport_velocity_to(u_vel, best_nk.u_vec)
                                    u_vel = 0.5 * v_meas + 0.5 * v_pred
                                    chain.append(best_nk)
                                    last_n = best_nk
                        if len(chain) >= cfg.nt_rescue_min_frames:
                            for cn in chain:
                                rescued.add((cn.frame_idx, cn.det_idx))

    # 2-frame rescue: sky motion > 2.5*tau AND pixel velocity matches L_det / exptime_s along theta
    for i_pos in range(len(frame_indices)):
        f0 = frame_indices[i_pos]
        for n0 in by_frame[f0]:
            if (n0.frame_idx, n0.det_idx) in rescued:
                continue
            if n0.det.ra_deg is None or n0.det.dec_deg is None:
                continue
            if n0.exptime_s is None or n0.exptime_s <= 0.0:
                continue
            l0 = _deconvolved_length_px(n0.det)
            expected_speed_px_s = l0 / n0.exptime_s
            if expected_speed_px_s <= 0.2:
                continue
            for j_pos in range(i_pos + 1, len(frame_indices)):
                f1 = frame_indices[j_pos]
                if (f1 - f0) > (cfg.max_missed_frames + 1):
                    break
                for n1 in by_frame[f1]:
                    if n1.det.ra_deg is None or n1.det.dec_deg is None:
                        continue
                    dt = (n1.jd_utc - n0.jd_utc) * 86400.0
                    if dt <= 0.0:
                        continue
                    sep = angular_separation_arcsec(
                        n0.det.ra_deg, n0.det.dec_deg, n1.det.ra_deg, n1.det.dec_deg
                    )
                    if sep <= min_move_arcsec:
                        continue
                    vx = (n1.det.x - n0.det.x) / dt
                    vy = (n1.det.y - n0.det.y) / dt
                    px_speed = math.hypot(vx, vy)
                    if px_speed <= 0.0:
                        continue
                    rel_speed_err = abs(px_speed - expected_speed_px_s) / max(
                        expected_speed_px_s, 1e-6
                    )
                    vel_angle_deg = math.degrees(math.atan2(vy, vx))
                    ang_diff = _angle_diff_180_deg(vel_angle_deg, n0.det.theta_deg)
                    if (
                        rel_speed_err <= cfg.nt_rescue_exposure_vel_rel_tol
                        and ang_diff <= cfg.nt_star_angle_tol_deg
                    ):
                        rescued.add((n0.frame_idx, n0.det_idx))
                        rescued.add((n1.frame_idx, n1.det_idx))

    return rescued


def _classify_stars_and_candidates(
    frame_states: list[_FrameState],
    cfg: TrackingConfig,
) -> tuple[list[list[_DetNode]], list[StarRejectionRecord]]:
    """Apply NT-first 3-layer star rejection across all frames.

    Inspects ALL detections (not only ``object_class == "target"``) so non-sidereal
    streaks (GTO/MEO/LEO) and rescued moving star-like streaks are preserved.
    """
    star_cluster_nodes: list[_DetNode] = []

    # Layer 1a: astrometry.net .corr catalog star match
    for fs in frame_states:
        corr_stars = (
            fs.wcs_res.corr_stars_radec_deg
            if fs.wcs_res is not None and fs.wcs_res.solved
            else ()
        )
        for node in fs.nodes:
            if node.det.ra_deg is not None and node.det.dec_deg is not None:
                is_nt_point = (
                    node.mode == TrackingMode.NO_TRACKING
                    and node.det.shape_class == "point"
                )
                # Do not drop round NT point sources (e.g. GEO crossing a catalog/field star)
                if not is_nt_point:
                    star_cluster_nodes.append(node)
                    if corr_stars:
                        for s_ra, s_dec in corr_stars:
                            sep = angular_separation_arcsec(
                                node.det.ra_deg, node.det.dec_deg, s_ra, s_dec
                            )
                            if sep <= cfg.corr_star_match_tol_arcsec:
                                node.reasons.add("wcs_corr_catalog")
                                break

    # Layer 1b: Cross-frame celestial stationarity clustering (Union-Find)
    n_wcs = len(star_cluster_nodes)
    if n_wcs >= 2 and cfg.min_stationary_frames_for_star >= 2:
        parent = list(range(n_wcs))

        def _find(idx: int) -> int:
            while parent[idx] != idx:
                parent[idx] = parent[parent[idx]]
                idx = parent[idx]
            return idx

        def _union(a: int, b: int) -> None:
            ra, rb = _find(a), _find(b)
            if ra != rb:
                parent[rb] = ra

        for i in range(n_wcs):
            ni = star_cluster_nodes[i]
            ra_i = ni.det.ra_deg
            dec_i = ni.det.dec_deg
            if ra_i is None or dec_i is None:
                continue
            for j in range(i + 1, n_wcs):
                nj = star_cluster_nodes[j]
                if ni.frame_idx == nj.frame_idx:
                    continue
                ra_j = nj.det.ra_deg
                dec_j = nj.det.dec_deg
                if ra_j is None or dec_j is None:
                    continue
                tol = _pair_star_tol_arcsec(ni.wcs_rms_arcsec, nj.wcs_rms_arcsec, cfg)
                if abs(dec_i - dec_j) * 3600.0 > tol:
                    continue
                if angular_separation_arcsec(ra_i, dec_i, ra_j, dec_j) <= tol:
                    _union(i, j)

        clusters: dict[int, list[_DetNode]] = defaultdict(list)
        for i, node in enumerate(star_cluster_nodes):
            clusters[_find(i)].append(node)

        for members in clusters.values():
            distinct_frames = {m.frame_idx for m in members}
            if len(distinct_frames) < cfg.min_stationary_frames_for_star:
                continue

            # Keep at most one detection per frame (closest to spherical centroid) so a
            # moving object passing near a stationary star in one frame is not swallowed.
            u_vecs = [m.u_vec for m in members if m.u_vec is not None]
            if len(u_vecs) < cfg.min_stationary_frames_for_star:
                continue
            u_mean = np.sum(u_vecs, axis=0)
            c_ra, c_dec = unit_vec_to_radec(u_mean)

            by_frame_best: dict[int, _DetNode] = {}
            for m in members:
                if m.det.ra_deg is None or m.det.dec_deg is None:
                    continue
                prev = by_frame_best.get(m.frame_idx)
                if prev is None:
                    by_frame_best[m.frame_idx] = m
                else:
                    d_new = angular_separation_arcsec(m.det.ra_deg, m.det.dec_deg, c_ra, c_dec)
                    d_old = angular_separation_arcsec(
                        prev.det.ra_deg, prev.det.dec_deg, c_ra, c_dec  # type: ignore[arg-type]
                    )
                    if d_new < d_old:
                        by_frame_best[m.frame_idx] = m

            core = list(by_frame_best.values())
            # Iteratively prune radial outliers relative to the spherical centroid
            while len(core) >= cfg.min_stationary_frames_for_star:
                c_vecs = [m.u_vec for m in core if m.u_vec is not None]
                if len(c_vecs) < cfg.min_stationary_frames_for_star:
                    core = []
                    break
                c_ra, c_dec = unit_vec_to_radec(np.sum(c_vecs, axis=0))
                rms_vals = [
                    m.wcs_rms_arcsec
                    for m in core
                    if m.wcs_rms_arcsec is not None and m.wcs_rms_arcsec > 0.0
                ]
                med_rms = float(np.median(rms_vals)) if rms_vals else None
                worst_idx = -1
                worst_excess = 0.0
                for idx_m, m in enumerate(core):
                    rad_tol = _pair_star_tol_arcsec(m.wcs_rms_arcsec, med_rms, cfg)
                    rad_sep = angular_separation_arcsec(
                        m.det.ra_deg, m.det.dec_deg, c_ra, c_dec  # type: ignore[arg-type]
                    )
                    if rad_sep > rad_tol and (rad_sep - rad_tol) > worst_excess:
                        worst_excess = rad_sep - rad_tol
                        worst_idx = idx_m
                if worst_idx >= 0:
                    core.pop(worst_idx)
                else:
                    break

            if len(core) < cfg.min_stationary_frames_for_star:
                continue

            # Enforce all-pairs intra-cluster spread consistency (not just first-vs-last)
            spread_consistent = True
            for i_c in range(len(core)):
                mi = core[i_c]
                for j_c in range(i_c + 1, len(core)):
                    mj = core[j_c]
                    p_tol = _pair_star_tol_arcsec(
                        mi.wcs_rms_arcsec, mj.wcs_rms_arcsec, cfg
                    )
                    p_sep = angular_separation_arcsec(
                        mi.det.ra_deg,  # type: ignore[arg-type]
                        mi.det.dec_deg,  # type: ignore[arg-type]
                        mj.det.ra_deg,  # type: ignore[arg-type]
                        mj.det.dec_deg,  # type: ignore[arg-type]
                    )
                    if p_sep > 1.25 * p_tol:
                        spread_consistent = False
                        break
                if not spread_consistent:
                    break

            if spread_consistent:
                for m in core:
                    m.reasons.add("celestial_stationary")

    # Layer 2: NT sidereal streak morphology + moving-streak rescue
    morph_candidates: list[_DetNode] = []
    for fs in frame_states:
        if fs.det_res.tracking_mode_detected != TrackingMode.NO_TRACKING:
            continue
        exp_len, exp_angle = _estimate_frame_nt_streak_params(
            fs.det_res, fs.wcs_res, fs.nodes
        )
        fs.expected_streak_len_px = exp_len
        fs.expected_streak_angle_deg = exp_angle
        if exp_len is None or exp_angle is None:
            continue
        for node in fs.nodes:
            if "celestial_stationary" in node.reasons or "wcs_corr_catalog" in node.reasons:
                continue
            if node.det.shape_class != "streak":
                continue
            ang_diff = _angle_diff_180_deg(node.det.theta_deg, exp_angle)
            if ang_diff > cfg.nt_star_angle_tol_deg:
                continue
            l_det = _deconvolved_length_px(node.det)
            rel_len = abs(l_det - exp_len) / max(exp_len, 1.0)
            edge_clipped_match = node.det.near_edge and l_det <= (
                (1.0 + cfg.nt_star_length_rel_tol) * exp_len
            )
            if rel_len <= cfg.nt_star_length_rel_tol or edge_clipped_match:
                morph_candidates.append(node)

    rescued_keys = _rescue_moving_nt_streaks(morph_candidates, cfg)
    for node in morph_candidates:
        if (node.frame_idx, node.det_idx) not in rescued_keys:
            node.reasons.add("nt_sidereal_morphology")

    # Build per-frame target candidate pools and rejection records
    candidates_per_frame: list[list[_DetNode]] = []
    rejections: list[StarRejectionRecord] = []
    for fs in frame_states:
        frame_cands: list[_DetNode] = []
        for node in fs.nodes:
            if node.reasons:
                rejections.append(
                    StarRejectionRecord(
                        frame=node.frame,
                        detection_id=node.det.detection_id,
                        x=node.det.x,
                        y=node.det.y,
                        ra_deg=node.det.ra_deg,
                        dec_deg=node.det.dec_deg,
                        reasons=tuple(sorted(node.reasons)),
                    )
                )
            else:
                frame_cands.append(node)
        candidates_per_frame.append(frame_cands)

    return candidates_per_frame, rejections


# ---------------------------------------------------------------------------
# Kinematic track linking (S^2 celestial mode + pixel fallback)
# ---------------------------------------------------------------------------


@dataclass
class _ActiveSkyTrack:
    u_pos: np.ndarray
    u_vel: np.ndarray
    last_jd_utc: float
    last_frame_idx: int
    missed_frames: int
    gap_count: int
    max_consecutive_missed: int
    nodes: list[_DetNode]


@dataclass
class _ActivePixelTrack:
    x: float
    y: float
    vx: float
    vy: float
    last_jd_utc: float
    last_frame_idx: int
    missed_frames: int
    gap_count: int
    max_consecutive_missed: int
    nodes: list[_DetNode]


def _quality_gate_mult(node: _DetNode, cfg: TrackingConfig) -> float:
    return (
        cfg.edge_or_saturated_gate_multiplier
        if (node.det.near_edge or node.det.is_saturated)
        else 1.0
    )


def _solve_gated_assignment(
    cost_matrix: np.ndarray,
    gate_matrix: np.ndarray,
) -> list[tuple[int, int]]:
    """Solve rectangular minimum-cost assignment via Hungarian algorithm with per-pair gating."""
    n_rows, n_cols = cost_matrix.shape
    if n_rows == 0 or n_cols == 0:
        return []
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    accepted: list[tuple[int, int]] = []
    for r, c in zip(row_ind, col_ind, strict=True):
        if cost_matrix[r, c] < _LARGE_COST * 0.5 and cost_matrix[r, c] <= gate_matrix[r, c]:
            accepted.append((int(r), int(c)))
    return accepted


def _update_sky_track(track: _ActiveSkyTrack, node: _DetNode, cfg: TrackingConfig) -> None:
    assert node.u_vec is not None
    dt = (node.jd_utc - track.last_jd_utc) * 86400.0
    degraded = node.det.near_edge or node.det.is_saturated
    prev_degraded = track.nodes[-1].det.near_edge or track.nodes[-1].det.is_saturated

    if dt > 0.0:
        v_meas = _great_circle_velocity(track.u_pos, node.u_vec, dt)
        if len(track.nodes) == 1:
            if (
                (degraded or prev_degraded)
                and dt < 15.0
                and float(np.linalg.norm(track.u_vel)) > 0.0
            ):
                v_prior = _transport_velocity_to(track.u_vel, node.u_vec)
                w = cfg.edge_or_saturated_vel_weight
                track.u_vel = w * v_meas + (1.0 - w) * v_prior
            else:
                track.u_vel = v_meas
        else:
            v_pred = _transport_velocity_to(track.u_vel, node.u_vec)
            w = cfg.velocity_smoothing_alpha * (
                cfg.edge_or_saturated_vel_weight if degraded else 1.0
            )
            track.u_vel = w * v_meas + (1.0 - w) * v_pred

    if track.missed_frames > 0:
        track.gap_count += 1
        track.max_consecutive_missed = max(
            track.max_consecutive_missed, track.missed_frames
        )
        track.missed_frames = 0

    track.u_pos = node.u_vec.copy()
    track.last_jd_utc = node.jd_utc
    track.last_frame_idx = node.frame_idx
    track.nodes.append(node)


def _link_sky_tracks(
    frame_states: list[_FrameState],
    candidates_per_frame: list[list[_DetNode]],
    cfg: TrackingConfig,
) -> list[_ActiveSkyTrack]:
    active: list[_ActiveSkyTrack] = []
    finished: list[_ActiveSkyTrack] = []

    for fs, frame_cands in zip(frame_states, candidates_per_frame, strict=True):
        cands = [n for n in frame_cands if n.u_vec is not None and n.det.ra_deg is not None and n.det.dec_deg is not None]
        matched_tracks: set[int] = set()
        matched_cands: set[int] = set()
        frame_rms = fs.wcs_rms_arcsec if fs.wcs_rms_arcsec is not None else 1.0

        # Stage 1: Confirmed / multi-point tracks (len >= 2)
        stage1_idx = [i for i, tr in enumerate(active) if len(tr.nodes) >= 2]
        if stage1_idx and cands:
            cost = np.full((len(stage1_idx), len(cands)), _LARGE_COST, dtype=np.float64)
            gate = np.zeros((len(stage1_idx), len(cands)), dtype=np.float64)
            for r, ti in enumerate(stage1_idx):
                tr = active[ti]
                dt = max(0.0, (fs.jd_utc - tr.last_jd_utc) * 86400.0)
                u_pred = propagate_unit_vec(tr.u_pos, tr.u_vel, dt)
                ra_p, dec_p = unit_vec_to_radec(u_pred)
                base_gate = (
                    cfg.confirm_gate_arcsec
                    + frame_rms
                    + 0.5 * cfg.accel_allowance_arcsec_s2 * (dt**2)
                    + 3.0 * tr.missed_frames
                )
                for c, cand in enumerate(cands):
                    sep = angular_separation_arcsec(
                        ra_p, dec_p, cand.det.ra_deg, cand.det.dec_deg  # type: ignore[arg-type]
                    )
                    g_val = base_gate * _quality_gate_mult(cand, cfg)
                    gate[r, c] = g_val
                    if sep <= g_val:
                        cost[r, c] = sep
            for r, c in _solve_gated_assignment(cost, gate):
                ti = stage1_idx[r]
                _update_sky_track(active[ti], cands[c], cfg)
                matched_tracks.add(ti)
                matched_cands.add(c)

        # Stage 2a: 1-point NT point-source tracks (sidereal GEO prior prevents cluster swaps)
        stage2a_idx = [
            i
            for i, tr in enumerate(active)
            if i not in matched_tracks
            and len(tr.nodes) == 1
            and tr.nodes[0].mode == TrackingMode.NO_TRACKING
            and tr.nodes[0].det.shape_class == "point"
        ]
        avail_cands_2a = [c for c in range(len(cands)) if c not in matched_cands]
        if stage2a_idx and avail_cands_2a:
            cost = np.full(
                (len(stage2a_idx), len(avail_cands_2a)), _LARGE_COST, dtype=np.float64
            )
            gate = np.zeros((len(stage2a_idx), len(avail_cands_2a)), dtype=np.float64)
            for r, ti in enumerate(stage2a_idx):
                tr = active[ti]
                n0 = tr.nodes[0]
                dt = max(0.0, (fs.jd_utc - tr.last_jd_utc) * 86400.0)
                u_prior = _sidereal_ra_velocity_vec(n0.det.ra_deg, n0.det.dec_deg)  # type: ignore[arg-type]
                tr.u_vel = u_prior
                ra_p, dec_p = _propagate_sidereal_ra(
                    n0.det.ra_deg, n0.det.dec_deg, dt  # type: ignore[arg-type]
                )
                base_gate = (
                    cfg.birth_nt_point_gate_arcsec
                    + cfg.birth_nt_drift_tol_arcsec_s * dt
                )
                for col_pos, c in enumerate(avail_cands_2a):
                    cand = cands[c]
                    sep = angular_separation_arcsec(
                        ra_p, dec_p, cand.det.ra_deg, cand.det.dec_deg  # type: ignore[arg-type]
                    )
                    g_val = base_gate * _quality_gate_mult(cand, cfg)
                    # Mild penalty for pairing an NT point source with an elongated streak
                    morph_penalty = 0.0 if cand.det.shape_class == "point" else 20.0
                    gate[r, col_pos] = g_val
                    if sep <= g_val:
                        cost[r, col_pos] = sep + morph_penalty
            for r, col_pos in _solve_gated_assignment(cost, gate):
                ti = stage2a_idx[r]
                c = avail_cands_2a[col_pos]
                _update_sky_track(active[ti], cands[c], cfg)
                matched_tracks.add(ti)
                matched_cands.add(c)

        # Stage 2b: General 1-point birth tracks (non-GEO streaks, TO targets, fast movers)
        stage2b_idx = [
            i
            for i, tr in enumerate(active)
            if i not in matched_tracks and len(tr.nodes) == 1
        ]
        avail_cands_2b = [c for c in range(len(cands)) if c not in matched_cands]
        if stage2b_idx and avail_cands_2b:
            cost = np.full(
                (len(stage2b_idx), len(avail_cands_2b)), _LARGE_COST, dtype=np.float64
            )
            gate = np.zeros((len(stage2b_idx), len(avail_cands_2b)), dtype=np.float64)
            for r, ti in enumerate(stage2b_idx):
                tr = active[ti]
                n0 = tr.nodes[0]
                dt = max(0.0, (fs.jd_utc - tr.last_jd_utc) * 86400.0)
                base_gate = min(
                    180.0 * 3600.0,
                    cfg.max_angular_rate_arcsec_s * dt + cfg.confirm_gate_arcsec,
                )
                for col_pos, c in enumerate(avail_cands_2b):
                    cand = cands[c]
                    sep = angular_separation_arcsec(
                        n0.det.ra_deg,  # type: ignore[arg-type]
                        n0.det.dec_deg,  # type: ignore[arg-type]
                        cand.det.ra_deg,  # type: ignore[arg-type]
                        cand.det.dec_deg,  # type: ignore[arg-type]
                    )
                    g_val = base_gate * _quality_gate_mult(cand, cfg)
                    # Favor matching compatible morphology and streak orientation
                    penalty = 0.0
                    if n0.det.shape_class != cand.det.shape_class:
                        penalty += 50.0
                    elif n0.det.shape_class == "streak":
                        penalty += _angle_diff_180_deg(
                            n0.det.theta_deg, cand.det.theta_deg
                        )
                    gate[r, col_pos] = g_val
                    if sep <= g_val:
                        cost[r, col_pos] = sep + penalty
            for r, col_pos in _solve_gated_assignment(cost, gate):
                ti = stage2b_idx[r]
                c = avail_cands_2b[col_pos]
                _update_sky_track(active[ti], cands[c], cfg)
                matched_tracks.add(ti)
                matched_cands.add(c)

        # Increment missed counters & retire expired tracks
        still_active: list[_ActiveSkyTrack] = []
        for i, tr in enumerate(active):
            if i in matched_tracks:
                still_active.append(tr)
            else:
                tr.missed_frames += 1
                if tr.missed_frames > cfg.max_missed_frames:
                    finished.append(tr)
                else:
                    still_active.append(tr)
        active = still_active

        # Spawn tentative 1-point tracks for unmatched candidates
        for c, cand in enumerate(cands):
            if c in matched_cands or cand.u_vec is None:
                continue
            init_vel = (
                _sidereal_ra_velocity_vec(cand.det.ra_deg, cand.det.dec_deg)  # type: ignore[arg-type]
                if (
                    cand.mode == TrackingMode.NO_TRACKING
                    and cand.det.shape_class == "point"
                )
                else np.zeros(3, dtype=np.float64)
            )
            active.append(
                _ActiveSkyTrack(
                    u_pos=cand.u_vec.copy(),
                    u_vel=init_vel,
                    last_jd_utc=cand.jd_utc,
                    last_frame_idx=cand.frame_idx,
                    missed_frames=0,
                    gap_count=0,
                    max_consecutive_missed=0,
                    nodes=[cand],
                )
            )

    finished.extend(active)
    return finished


def _link_pixel_tracks(
    frame_states: list[_FrameState],
    candidates_per_frame: list[list[_DetNode]],
    cfg: TrackingConfig,
) -> list[_ActivePixelTrack]:
    """2D pixel-space fallback tracker used only when celestial WCS is unavailable."""
    active: list[_ActivePixelTrack] = []
    finished: list[_ActivePixelTrack] = []

    for fs, cands in zip(frame_states, candidates_per_frame, strict=True):
        matched_tracks: set[int] = set()
        matched_cands: set[int] = set()
        if active and cands:
            cost = np.full((len(active), len(cands)), _LARGE_COST, dtype=np.float64)
            gate = np.zeros((len(active), len(cands)), dtype=np.float64)
            for r, tr in enumerate(active):
                dt = max(0.0, (fs.jd_utc - tr.last_jd_utc) * 86400.0)
                if len(tr.nodes) >= 2:
                    px = tr.x + tr.vx * dt
                    py = tr.y + tr.vy * dt
                    base_g = cfg.pixel_fallback_gate_px + 3.0 * tr.missed_frames
                else:
                    px, py = tr.x, tr.y
                    base_g = cfg.pixel_fallback_max_rate_px_s * dt + cfg.pixel_fallback_gate_px
                for c, cand in enumerate(cands):
                    dist = math.hypot(cand.det.x - px, cand.det.y - py)
                    g_val = base_g * _quality_gate_mult(cand, cfg)
                    gate[r, c] = g_val
                    if dist <= g_val:
                        cost[r, c] = dist
            for r, c in _solve_gated_assignment(cost, gate):
                tr = active[r]
                cand = cands[c]
                dt = max(1e-6, (cand.jd_utc - tr.last_jd_utc) * 86400.0)
                mvx = (cand.det.x - tr.x) / dt
                mvy = (cand.det.y - tr.y) / dt
                if len(tr.nodes) == 1:
                    tr.vx, tr.vy = mvx, mvy
                else:
                    w = cfg.velocity_smoothing_alpha * (
                        cfg.edge_or_saturated_vel_weight
                        if (cand.det.near_edge or cand.det.is_saturated)
                        else 1.0
                    )
                    tr.vx = w * mvx + (1.0 - w) * tr.vx
                    tr.vy = w * mvy + (1.0 - w) * tr.vy
                if tr.missed_frames > 0:
                    tr.gap_count += 1
                    tr.max_consecutive_missed = max(
                        tr.max_consecutive_missed, tr.missed_frames
                    )
                    tr.missed_frames = 0
                tr.x, tr.y = cand.det.x, cand.det.y
                tr.last_jd_utc = cand.jd_utc
                tr.last_frame_idx = cand.frame_idx
                tr.nodes.append(cand)
                matched_tracks.add(r)
                matched_cands.add(c)

        still_active: list[_ActivePixelTrack] = []
        for i, tr in enumerate(active):
            if i in matched_tracks:
                still_active.append(tr)
            else:
                tr.missed_frames += 1
                if tr.missed_frames > cfg.max_missed_frames:
                    finished.append(tr)
                else:
                    still_active.append(tr)
        active = still_active

        for c, cand in enumerate(cands):
            if c in matched_cands:
                continue
            active.append(
                _ActivePixelTrack(
                    x=cand.det.x,
                    y=cand.det.y,
                    vx=0.0,
                    vy=0.0,
                    last_jd_utc=cand.jd_utc,
                    last_frame_idx=cand.frame_idx,
                    missed_frames=0,
                    gap_count=0,
                    max_consecutive_missed=0,
                    nodes=[cand],
                )
            )

    finished.extend(active)
    return finished


# ---------------------------------------------------------------------------
# Kinematics classification & finalization
# ---------------------------------------------------------------------------


def _weighted_linear_slope(t: np.ndarray, y: np.ndarray, w: np.ndarray) -> float | None:
    if len(t) < 2:
        return None
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return None
    t_mean = float(np.sum(w * t) / w_sum)
    y_mean = float(np.sum(w * y) / w_sum)
    dt = t - t_mean
    denom = float(np.sum(w * dt * dt))
    if denom <= 1e-12:
        return None
    return float(np.sum(w * dt * (y - y_mean)) / denom)


def _compute_kinematics(
    nodes: Sequence[_DetNode],
    cfg: TrackingConfig,
) -> tuple[str, float | None, float | None, float | None, float | None]:
    """Compute weighted sky angular rates and Earth-fixed drift kinematic label."""
    sky_nodes = [
        n
        for n in nodes
        if n.det.ra_deg is not None
        and n.det.dec_deg is not None
        and not n.is_synthetic_time
    ]
    if len(sky_nodes) < 2:
        return "unknown", None, None, None, None

    t0 = sky_nodes[0].jd_utc
    ts = np.array([(n.jd_utc - t0) * 86400.0 for n in sky_nodes], dtype=np.float64)
    span_s = float(ts[-1] - ts[0])
    if span_s <= 0.0:
        return "unknown", None, None, None, None

    ra0 = float(sky_nodes[0].det.ra_deg)  # type: ignore[arg-type]
    dec0 = float(sky_nodes[0].det.dec_deg)  # type: ignore[arg-type]
    # Unwrap RA sequentially to stay exact across 0°/360° crossings
    unwrapped_ra = [0.0]
    for prev_n, cur_n in zip(sky_nodes[:-1], sky_nodes[1:], strict=True):
        step_deg = signed_ra_diff_deg(
            float(cur_n.det.ra_deg), float(prev_n.det.ra_deg)  # type: ignore[arg-type]
        )
        unwrapped_ra.append(unwrapped_ra[-1] + step_deg)
    ra_coord_arcsec = np.array(unwrapped_ra, dtype=np.float64) * 3600.0
    decs_deg = np.array([float(n.det.dec_deg) for n in sky_nodes], dtype=np.float64)  # type: ignore[arg-type]
    mean_dec_rad = math.radians(float(np.mean(decs_deg)))
    cos_dec = math.cos(mean_dec_rad)
    ra_star_arcsec = ra_coord_arcsec * cos_dec
    dec_arcsec = (decs_deg - dec0) * 3600.0

    # Down-weight edge/saturated points so border truncation does not skew classification
    weights = np.array(
        [
            0.25 if (n.det.near_edge or n.det.is_saturated) else 1.0
            for n in sky_nodes
        ],
        dtype=np.float64,
    )
    raw_ra_rate = _weighted_linear_slope(ts, ra_coord_arcsec, weights)
    ra_star_rate = _weighted_linear_slope(ts, ra_star_arcsec, weights)
    dec_rate = _weighted_linear_slope(ts, dec_arcsec, weights)
    if raw_ra_rate is None or ra_star_rate is None or dec_rate is None:
        return "unknown", None, None, None, None

    earth_fixed_drift = math.hypot(
        (raw_ra_rate - SIDEREAL_RATE_ARCSEC_PER_SEC) * cos_dec,
        dec_rate,
    )
    rms_vals = [
        n.wcs_rms_arcsec
        for n in sky_nodes
        if n.wcs_rms_arcsec is not None and n.wcs_rms_arcsec > 0.0
    ]
    pos_sigma = max(0.75, float(np.median(rms_vals)) if rms_vals else 1.0)
    sigma_rate = math.sqrt(2.0) * pos_sigma / max(span_s, 1.0)
    stat_cutoff = min(
        cfg.geo_drifting_max_drift_arcsec_s * 0.5,
        max(cfg.geo_stationary_max_drift_arcsec_s, 2.5 * sigma_rate),
    )

    if earth_fixed_drift <= stat_cutoff:
        k_class = "geo_stationary_like"
    elif earth_fixed_drift <= cfg.geo_drifting_max_drift_arcsec_s:
        k_class = "geo_drifting"
    else:
        k_class = "non_geo"

    return k_class, ra_star_rate, dec_rate, raw_ra_rate, float(earth_fixed_drift)


def track_frames(
    frames: Sequence[
        FrameTrackingInput
        | tuple[FrameDetectionResult, WcsSolveResult | None]
        | FrameDetectionResult
    ],
    *,
    config: TrackingConfig | None = None,
    emit_warnings: bool = True,
) -> MultiFrameTrackingResult:
    """Reject background stars and link moving/GEO targets across multiple FITS frames.

    Frames are automatically aligned in ``UTC`` via ``jd_mid`` + ``timesys`` and
    sorted chronologically before 3-layer star rejection and Hungarian kinematic
    track linking on ``S^2``.
    """
    cfg = config or TrackingConfig()
    warnings_list: list[str] = []
    if not frames:
        return MultiFrameTrackingResult(
            tracks=(),
            enriched_frames=(),
            star_rejections=(),
            warnings=(),
        )

    normalized = _normalize_frame_inputs(frames)
    # Sort chronologically by UTC mid-exposure JD, then filename
    sortable: list[tuple[float, str, FrameTrackingInput, bool, str | None]] = []
    for idx, inp in enumerate(normalized):
        jd_utc, is_synth, t_warn = _frame_jd_utc(inp.detection_result, idx)
        sortable.append(
            (jd_utc, inp.detection_result.metadata.path.name, inp, is_synth, t_warn)
        )
    sortable.sort(key=lambda item: (item[0], item[1]))

    frame_states: list[_FrameState] = []
    for f_idx, (jd_utc, _, inp, is_synth, t_warn) in enumerate(sortable):
        if t_warn is not None:
            warnings_list.append(t_warn)
        det_res = inp.detection_result
        wcs_res = inp.wcs_result
        wcs_rms = (
            wcs_res.residual_rms_arcsec
            if wcs_res is not None and wcs_res.solved
            else None
        )
        nodes: list[_DetNode] = []
        for d_idx, det in enumerate(det_res.detections):
            u_vec = (
                radec_to_unit_vec(det.ra_deg, det.dec_deg)
                if det.ra_deg is not None and det.dec_deg is not None
                else None
            )
            nodes.append(
                _DetNode(
                    frame_idx=f_idx,
                    det_idx=d_idx,
                    frame=det.frame,
                    jd_mid=det.jd_mid,
                    jd_utc=jd_utc,
                    timesys=det.timesys,
                    exptime_s=det_res.metadata.exptime_s,
                    mode=det_res.tracking_mode_detected,
                    det=det,
                    wcs_rms_arcsec=wcs_rms,
                    u_vec=u_vec,
                    reasons=set(),
                    is_synthetic_time=is_synth,
                )
            )
        frame_states.append(
            _FrameState(
                frame_idx=f_idx,
                det_res=det_res,
                wcs_res=wcs_res,
                jd_utc=jd_utc,
                wcs_rms_arcsec=wcs_rms,
                expected_streak_len_px=None,
                expected_streak_angle_deg=None,
                nodes=nodes,
                is_synthetic_time=is_synth,
            )
        )

    candidates_per_frame, star_rejections = _classify_stars_and_candidates(
        frame_states, cfg
    )

    has_any_wcs = any(
        n.u_vec is not None for cands in candidates_per_frame for n in cands
    )
    all_have_wcs = all(
        n.u_vec is not None for cands in candidates_per_frame for n in cands
    )

    raw_tracks_data: list[tuple[list[_DetNode], int, int]] = []
    if has_any_wcs:
        if not all_have_wcs:
            warnings_list.append(
                "Some candidate detections lack solved WCS coordinates and were excluded "
                "from celestial S^2 linking."
            )
        sky_tracks = _link_sky_tracks(frame_states, candidates_per_frame, cfg)
        for st in sky_tracks:
            raw_tracks_data.append((st.nodes, st.gap_count, st.max_consecutive_missed))
    else:
        warnings_list.append(
            "No solved WCS coordinates available; falling back to 2D pixel-space tracking."
        )
        px_tracks = _link_pixel_tracks(frame_states, candidates_per_frame, cfg)
        for pt in px_tracks:
            raw_tracks_data.append((pt.nodes, pt.gap_count, pt.max_consecutive_missed))

    kept = [item for item in raw_tracks_data if len(item[0]) >= cfg.min_track_points]
    # Deterministic ordering: first frame index, then descending mean SNR / flux
    kept.sort(
        key=lambda item: (
            item[0][0].frame_idx,
            -float(np.mean([n.det.snr for n in item[0]])),
            -float(np.mean([n.det.flux for n in item[0]])),
        )
    )

    assigned_track_map: dict[tuple[int, int], str] = {}
    tracks: list[Track] = []
    for seq, (nodes, gap_count, max_missed) in enumerate(kept, start=1):
        track_id = f"{cfg.track_id_prefix}_{seq:03d}"
        k_class, ra_rate, dec_rate, raw_ra_rate, ef_drift = _compute_kinematics(
            nodes, cfg
        )
        points = tuple(
            TrackPoint(
                track_id=track_id,
                frame=n.frame,
                frame_index=n.frame_idx,
                detection_id=n.det.detection_id,
                jd_mid=n.jd_mid,
                jd_utc=None if n.is_synthetic_time else n.jd_utc,
                timesys=n.timesys,
                ra_deg=n.det.ra_deg,
                dec_deg=n.det.dec_deg,
                x=n.det.x,
                y=n.det.y,
                x_err=n.det.x_err,
                y_err=n.det.y_err,
                snr=n.det.snr,
                flux=n.det.flux,
                elongation=n.det.elongation,
                theta_deg=n.det.theta_deg,
                shape_class=n.det.shape_class,
                wcs_rms_arcsec=n.wcs_rms_arcsec,
                near_edge=n.det.near_edge,
                is_saturated=n.det.is_saturated,
                is_synthetic_time=n.is_synthetic_time,
            )
            for n in nodes
        )
        for n in nodes:
            assigned_track_map[(n.frame_idx, n.det_idx)] = track_id
        tracks.append(
            Track(
                track_id=track_id,
                points=points,
                kinematic_class=k_class,
                ra_rate_arcsec_s=ra_rate,
                dec_rate_arcsec_s=dec_rate,
                raw_ra_coord_rate_arcsec_s=raw_ra_rate,
                earth_fixed_drift_arcsec_s=ef_drift,
                gap_count=gap_count,
                max_consecutive_missed=max_missed,
            )
        )

    # Mark unlinked single-frame point sources on TO frames as background stars
    extra_rejections = list(star_rejections)
    star_keys: dict[tuple[int, int], set[str]] = {
        (fs_i, n.det_idx): set(n.reasons)
        for fs_i, fs in enumerate(frame_states)
        for n in fs.nodes
        if n.reasons
    }
    for fs in frame_states:
        if fs.det_res.tracking_mode_detected != TrackingMode.TRACKING_ON:
            continue
        for node in fs.nodes:
            key = (node.frame_idx, node.det_idx)
            if key in assigned_track_map or key in star_keys:
                continue
            if node.det.shape_class == "point":
                star_keys[key] = {"to_unlinked_point_star"}
                extra_rejections.append(
                    StarRejectionRecord(
                        frame=node.frame,
                        detection_id=node.det.detection_id,
                        x=node.det.x,
                        y=node.det.y,
                        ra_deg=node.det.ra_deg,
                        dec_deg=node.det.dec_deg,
                        reasons=("to_unlinked_point_star",),
                    )
                )

    # Produce enriched FrameDetectionResult copies with track_id & updated object_class
    enriched_frames: list[FrameDetectionResult] = []
    for fs in frame_states:
        new_dets: list[Detection] = []
        for d_idx, det in enumerate(fs.det_res.detections):
            key = (fs.frame_idx, d_idx)
            if key in assigned_track_map:
                new_dets.append(
                    replace(
                        det,
                        track_id=assigned_track_map[key],
                        object_class="target",
                    )
                )
            elif key in star_keys:
                new_dets.append(replace(det, track_id=None, object_class="star"))
            else:
                new_dets.append(replace(det, track_id=None))
        enriched_frames.append(replace(fs.det_res, detections=tuple(new_dets)))

    unique_warnings = tuple(dict.fromkeys(warnings_list))
    if emit_warnings and unique_warnings:
        for msg in unique_warnings:
            py_warnings.warn(msg, UserWarning, stacklevel=2)

    return MultiFrameTrackingResult(
        tracks=tuple(tracks),
        enriched_frames=tuple(enriched_frames),
        star_rejections=tuple(extra_rejections),
        warnings=unique_warnings,
    )


def save_tracks_csv(
    result: MultiFrameTrackingResult,
    output_path: str | Path,
) -> Path:
    """Save POD-compatible observation time series to CSV matching ``POD_CSV_COLUMNS``."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=POD_CSV_COLUMNS)
        writer.writeheader()
        for pt in result.observations:
            rec = pt.to_pod_record()
            writer.writerow({k: ("" if v is None else v) for k, v in rec.items()})
    return out


def save_tracks_json(
    result: MultiFrameTrackingResult,
    output_path: str | Path,
) -> Path:
    """Save tracks, star rejection summary, warnings, and POD observations to JSON."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2, ensure_ascii=False)
    return out
