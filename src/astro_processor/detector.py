"""SEP-based background subtraction, star/target morphology classification, and AUTO tracking detection."""

from __future__ import annotations

import csv
import json
import math
import warnings as py_warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import sep

from astro_processor.config import AppConfig, DetectionConfig
from astro_processor.fits_io import FitsImage, FitsMetadata, TrackingMode, load_fits_image

CSV_COLUMNS: tuple[str, ...] = (
    "frame",
    "date_obs",
    "jd",
    "jd_mid",
    "detection_id",
    "track_id",
    "x",
    "y",
    "x_err",
    "y_err",
    "ra_deg",
    "dec_deg",
    "flux",
    "peak",
    "snr",
    "npix",
    "a",
    "b",
    "theta_deg",
    "elongation",
    "shape_class",
    "class",
    "tracking_mode_detected",
    "sep_flag",
    "timesys",
    "edge_distance_px",
    "near_edge",
    "is_saturated",
)

_MIN_AXIS_FLOOR = 1e-6


@dataclass(frozen=True)
class Detection:
    """Single detected astronomical source prepared for multi-frame tracking and OD."""

    frame: str
    date_obs: str | None
    jd: float | None
    jd_mid: float | None
    detection_id: str
    track_id: str | None
    x: float
    y: float
    x_err: float | None
    y_err: float | None
    ra_deg: float | None
    dec_deg: float | None
    flux: float
    peak: float
    snr: float
    npix: int
    a: float
    b: float
    theta_deg: float
    elongation: float
    shape_class: str  # "point" or "streak"
    object_class: str  # "target", "star", or "unknown" (serialized as "class")
    tracking_mode_detected: str  # "NT", "TO", or "UNKNOWN"
    sep_flag: int
    timesys: str = "UTC"
    edge_distance_px: float | None = None
    near_edge: bool = False
    is_saturated: bool = False

    def to_record(self) -> dict[str, Any]:
        """Serialize detection to a flat dictionary matching CSV_COLUMNS."""
        return {
            "frame": self.frame,
            "date_obs": self.date_obs,
            "jd": self.jd,
            "jd_mid": self.jd_mid,
            "detection_id": self.detection_id,
            "track_id": self.track_id,
            "x": round(self.x, 4),
            "y": round(self.y, 4),
            "x_err": round(self.x_err, 5) if self.x_err is not None else None,
            "y_err": round(self.y_err, 5) if self.y_err is not None else None,
            "ra_deg": self.ra_deg,
            "dec_deg": self.dec_deg,
            "flux": round(self.flux, 3),
            "peak": round(self.peak, 3),
            "snr": round(self.snr, 3),
            "npix": self.npix,
            "a": round(self.a, 4),
            "b": round(self.b, 4),
            "theta_deg": round(self.theta_deg, 3),
            "elongation": round(self.elongation, 4),
            "shape_class": self.shape_class,
            "class": self.object_class,
            "tracking_mode_detected": self.tracking_mode_detected,
            "sep_flag": self.sep_flag,
            "timesys": self.timesys,
            "edge_distance_px": (
                round(self.edge_distance_px, 3)
                if self.edge_distance_px is not None
                else None
            ),
            "near_edge": self.near_edge,
            "is_saturated": self.is_saturated,
        }


@dataclass(frozen=True)
class FrameDetectionResult:
    """Complete detection and AUTO tracking-mode analysis result for one FITS frame."""

    metadata: FitsMetadata
    is_calibrated: bool
    thresh_sigma_used: float
    background_median: float
    background_rms: float
    raw_source_count: int
    filtered_hot_pixel_count: int
    tracking_mode_detected: TrackingMode | None
    tracking_confidence: float
    streak_fraction: float
    dominant_streak_angle_deg: float | None
    streak_angle_coherence: float | None
    warnings: tuple[str, ...]
    detections: tuple[Detection, ...]
    nonfinite_pixel_count: int = 0

    @property
    def target_count(self) -> int:
        return sum(1 for d in self.detections if d.object_class == "target")

    @property
    def star_count(self) -> int:
        return sum(1 for d in self.detections if d.object_class == "star")

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame summary and all detections to a JSON-ready dictionary."""
        meta = self.metadata
        return {
            "schema_version": "1.0",
            "frame": meta.path.name,
            "frame_path": str(meta.path),
            "date_obs": meta.date_obs,
            "jd": meta.jd,
            "jd_mid": meta.jd_mid,
            "timesys": meta.timesys,
            "jd_mid_source": meta.jd_mid_source,
            "exptime_s": meta.exptime_s,
            "image_shape": [meta.height, meta.width],
            "sensor_shape": [meta.sensor_height, meta.sensor_width],
            "pixel_scale_arcsec": meta.estimated_pixel_scale_arcsec,
            "is_calibrated": self.is_calibrated,
            "thresh_sigma_used": round(self.thresh_sigma_used, 4),
            "background_median": round(self.background_median, 4),
            "background_rms": round(self.background_rms, 4),
            "raw_source_count": self.raw_source_count,
            "filtered_hot_pixel_count": self.filtered_hot_pixel_count,
            "nonfinite_pixel_count": self.nonfinite_pixel_count,
            "tracking_mode_requested": meta.tracking_mode.value,
            "tracking_mode_detected": (
                self.tracking_mode_detected.value
                if self.tracking_mode_detected is not None
                else "UNKNOWN"
            ),
            "tracking_confidence": round(self.tracking_confidence, 4),
            "streak_fraction": round(self.streak_fraction, 4),
            "dominant_streak_angle_deg": (
                round(self.dominant_streak_angle_deg, 3)
                if self.dominant_streak_angle_deg is not None
                else None
            ),
            "streak_angle_coherence": (
                round(self.streak_angle_coherence, 4)
                if self.streak_angle_coherence is not None
                else None
            ),
            "tracking_hint": {
                "mode": meta.tracking_hint.mode.value if meta.tracking_hint.mode else None,
                "source": meta.tracking_hint.source,
                "raw_value": meta.tracking_hint.raw_value,
            },
            "warnings": list(self.warnings),
            "counts": {
                "total": len(self.detections),
                "targets": self.target_count,
                "stars": self.star_count,
                "unknown": len(self.detections) - self.target_count - self.star_count,
            },
            "detections": [det.to_record() for det in self.detections],
        }


def _ensure_sep_array(data: np.ndarray) -> np.ndarray:
    """Return a C-contiguous native-endian float32/float64 array suitable for SEP."""
    if data.dtype == np.float64 and data.flags["C_CONTIGUOUS"]:
        return data
    arr = np.asarray(data, dtype=np.float32)
    if not arr.flags["C_CONTIGUOUS"] or arr.dtype.byteorder not in ("=", "|"):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
    return arr


def _safe_centroid_err(variance: float) -> float | None:
    if not np.isfinite(variance) or variance < 0.0:
        return None
    return float(math.sqrt(variance))


def _compute_streak_orientation(
    thetas_rad: np.ndarray,
) -> tuple[float | None, float | None]:
    """Compute dominant streak orientation (deg, [-90, 90]) and circular coherence [0, 1].

    Uses double-angle circular statistics because line orientation is pi-periodic.
    """
    if len(thetas_rad) == 0:
        return None, None
    c2 = float(np.mean(np.cos(2.0 * thetas_rad)))
    s2 = float(np.mean(np.sin(2.0 * thetas_rad)))
    coherence = float(math.hypot(c2, s2))
    dom_deg = float(0.5 * math.degrees(math.atan2(s2, c2)))
    return dom_deg, coherence


def _classify_tracking_mode(
    elongations: np.ndarray,
    thetas_rad: np.ndarray,
    snrs: np.ndarray,
    cfg: DetectionConfig,
) -> tuple[TrackingMode | None, float, float, float | None, float | None, list[str]]:
    """Determine actual frame tracking mode (NT vs TO) from source morphology."""
    frame_warnings: list[str] = []
    if len(elongations) == 0:
        frame_warnings.append("No real sources detected after filtering; tracking mode is UNKNOWN.")
        return None, 0.0, 0.0, None, None, frame_warnings

    voting_mask = snrs >= cfg.min_snr_for_tracking
    if int(voting_mask.sum()) < cfg.min_sources_for_auto:
        voting_mask = np.ones(len(elongations), dtype=bool)

    vote_elong = elongations[voting_mask]
    vote_theta = thetas_rad[voting_mask]
    n_vote = len(vote_elong)

    streak_mask = vote_elong >= cfg.elongation_threshold
    streak_fraction = float(np.mean(streak_mask))
    dom_angle, coherence = _compute_streak_orientation(vote_theta[streak_mask])

    if n_vote < cfg.min_sources_for_auto:
        frame_warnings.append(
            f"Only {n_vote} real source(s) available (minimum {cfg.min_sources_for_auto} "
            "needed for confident AUTO tracking-mode classification)."
        )
        return None, 0.0, streak_fraction, dom_angle, coherence, frame_warnings

    if streak_fraction >= cfg.nt_min_streak_fraction:
        # Boost confidence when star streaks are parallel (high orientation coherence)
        coh_factor = coherence if coherence is not None else 0.5
        confidence = min(1.0, 0.5 * streak_fraction + 0.5 * coh_factor)
        return (
            TrackingMode.NO_TRACKING,
            confidence,
            streak_fraction,
            dom_angle,
            coherence,
            frame_warnings,
        )

    confidence = min(1.0, max(0.0, 1.0 - streak_fraction))
    return (
        TrackingMode.TRACKING_ON,
        confidence,
        streak_fraction,
        dom_angle,
        coherence,
        frame_warnings,
    )


def _semantic_class(shape_class: str, detected_mode: TrackingMode | None) -> str:
    if detected_mode == TrackingMode.NO_TRACKING:
        return "target" if shape_class == "point" else "star"
    if detected_mode == TrackingMode.TRACKING_ON:
        return "target" if shape_class == "streak" else "star"
    return "unknown"


def _is_calibrated_header(header: Any) -> bool:
    """Return True if the FITS header records a non-empty, active CALSTAT value."""
    if header is None or "CALSTAT" not in header:
        return False
    val = str(header["CALSTAT"]).strip().upper()
    return bool(val) and val != "NONE"


def _resolve_saturation_level(header: Any, cfg: DetectionConfig) -> float:
    """Determine effective saturation threshold (ADU) from config, header, or bit depth."""
    if cfg.saturation_adu is not None and cfg.saturation_adu > 0.0:
        return float(cfg.saturation_adu)
    if header is not None:
        for key in ("SATURATE", "SATLEVEL", "DATAMAX"):
            if key in header:
                try:
                    val = float(header[key])
                    if np.isfinite(val) and val > 0.0:
                        return 0.98 * val
                except (TypeError, ValueError):
                    continue
        for bkey in ("ZBITPIX", "BITPIX"):
            if bkey in header:
                try:
                    if int(header[bkey]) == 8:
                        return 250.0
                except (TypeError, ValueError):
                    pass
    return float(cfg.default_saturation_adu)


def detect_sources(
    fits_image: FitsImage,
    config: DetectionConfig | None = None,
    *,
    thresh_sigma: float | None = None,
    emit_warnings: bool = True,
) -> FrameDetectionResult:
    """Run SEP background subtraction, source extraction, and AUTO tracking verification.

    Automatically chooses ``config.calibrated_thresh_sigma`` (default 2.0) when the
    FITS header has an active ``CALSTAT`` keyword, or ``config.raw_thresh_sigma``
    (default 3.5) for raw uncalibrated frames. Pass ``thresh_sigma`` to override
    temporarily for a single call.
    """
    cfg = config or DetectionConfig()
    meta = fits_image.metadata
    is_calibrated = _is_calibrated_header(fits_image.header)
    effective_thresh = (
        float(thresh_sigma)
        if thresh_sigma is not None
        else (cfg.calibrated_thresh_sigma if is_calibrated else cfg.raw_thresh_sigma)
    )

    raw_arr = _ensure_sep_array(fits_image.data)
    height, width = raw_arr.shape[:2]

    bad_mask = np.ascontiguousarray(~np.isfinite(raw_arr), dtype=bool)
    nonfinite_count = int(bad_mask.sum())
    has_bad = nonfinite_count > 0

    if has_bad and nonfinite_count == raw_arr.size:
        all_bad_warnings = list(
            dict.fromkeys(
                [
                    *meta.timing_warnings,
                    "Frame contains no finite pixels; source extraction skipped.",
                ]
            )
        )
        if emit_warnings:
            for msg in all_bad_warnings:
                py_warnings.warn(msg, UserWarning, stacklevel=2)
        return FrameDetectionResult(
            metadata=meta,
            is_calibrated=is_calibrated,
            thresh_sigma_used=effective_thresh,
            background_median=0.0,
            background_rms=0.0,
            raw_source_count=0,
            filtered_hot_pixel_count=0,
            tracking_mode_detected=None,
            tracking_confidence=0.0,
            streak_fraction=0.0,
            dominant_streak_angle_deg=None,
            streak_angle_coherence=None,
            warnings=tuple(all_bad_warnings),
            detections=(),
            nonfinite_pixel_count=nonfinite_count,
        )

    if has_bad:
        finite_med = float(np.median(raw_arr[~bad_mask]))
        data = raw_arr.copy()
        data[bad_mask] = finite_med
        data = _ensure_sep_array(data)
    else:
        data = raw_arr

    # Guard against small synthetic test images where box size would exceed image size
    bw = min(cfg.bkg_box_size, max(8, width // 4))
    bh = min(cfg.bkg_box_size, max(8, height // 4))
    fw = min(cfg.bkg_filter_size, max(1, (width // bw) | 1))
    fh = min(cfg.bkg_filter_size, max(1, (height // bh) | 1))

    sep.set_extract_pixstack(1_000_000)

    bkg = sep.Background(
        data,
        mask=bad_mask if has_bad else None,
        bw=bw,
        bh=bh,
        fw=fw,
        fh=fh,
    )
    bkg_median = float(bkg.globalback)
    bkg_rms = float(bkg.globalrms)
    sub = data - bkg.back()
    if has_bad:
        sub[bad_mask] = 0.0

    is_large_sensor = max(width, height) >= 2048
    minarea = cfg.min_area_large_sensor if is_large_sensor else cfg.min_area_small_sensor
    min_b = (
        cfg.min_minor_axis_large_sensor
        if is_large_sensor
        else cfg.min_minor_axis_small_sensor
    )

    # Floor-clamp local RMS with global RMS so quiet sky patches do not spawn false noise blobs,
    # while still suppressing noisy regions around bright saturated stars.
    err_map = np.maximum(bkg.rms(), bkg_rms)
    # Guard against zero-RMS synthetic flat frames so SEP still extracts cleanly
    err_arg: Any = err_map if bkg_rms > 0 else 1.0
    raw_objs = sep.extract(
        sub,
        thresh=effective_thresh,
        err=err_arg,
        mask=bad_mask if has_bad else None,
        minarea=minarea,
        deblend_cont=cfg.deblend_cont,
    )
    raw_count = len(raw_objs)

    if raw_count == 0:
        valid_objs = raw_objs
    else:
        valid_mask = (
            np.isfinite(raw_objs["x"])
            & np.isfinite(raw_objs["y"])
            & (raw_objs["a"] > 0)
            & (raw_objs["b"] >= min_b)
            & (raw_objs["flux"] > 0)
        )
        valid_objs = raw_objs[valid_mask]

    filtered_hot_pixels = raw_count - len(valid_objs)

    rms_denom = bkg_rms if bkg_rms > 0 else 1.0
    if len(valid_objs) > 0:
        b_safe = np.maximum(valid_objs["b"], _MIN_AXIS_FLOOR)
        elongations = valid_objs["a"] / b_safe
        thetas_rad = valid_objs["theta"]
        snrs = valid_objs["peak"] / rms_denom
    else:
        elongations = np.array([], dtype=np.float64)
        thetas_rad = np.array([], dtype=np.float64)
        snrs = np.array([], dtype=np.float64)

    (
        detected_mode,
        confidence,
        streak_fraction,
        dom_angle_deg,
        coherence,
        mode_warnings,
    ) = _classify_tracking_mode(elongations, thetas_rad, snrs, cfg)

    frame_warnings: list[str] = list(meta.timing_warnings)
    if has_bad and nonfinite_count > 0.05 * raw_arr.size:
        frame_warnings.append(
            f"Frame contains {nonfinite_count} non-finite (NaN/Inf) pixels "
            f"({100.0 * nonfinite_count / raw_arr.size:.1f}%); masked during extraction."
        )
    frame_warnings.extend(mode_warnings)

    # Check advisory tracking hint against AUTO morphology result
    hint = meta.tracking_hint
    if hint.mode is not None and detected_mode is not None and hint.mode != detected_mode:
        mismatch_msg = (
            f"Tracking mode mismatch for {meta.path.name}: "
            f"{hint.source} hint indicates {hint.mode.value} ({hint.raw_value}), "
            f"but image morphology detected {detected_mode.value} "
            f"(streak_fraction={streak_fraction:.2f}). "
            f"Using AUTO image detection ({detected_mode.value})."
        )
        frame_warnings.append(mismatch_msg)

    frame_warnings = list(dict.fromkeys(frame_warnings))
    if emit_warnings and frame_warnings:
        for msg in frame_warnings:
            py_warnings.warn(msg, UserWarning, stacklevel=2)

    detected_label = detected_mode.value if detected_mode is not None else "UNKNOWN"
    sat_level = _resolve_saturation_level(fits_image.header, cfg)
    edge_buf = max(0.0, float(cfg.edge_margin_px))

    # Build provisional records and sort deterministically (targets first by flux, then stars)
    provisional: list[tuple[int, float, dict[str, Any]]] = []
    for idx in range(len(valid_objs)):
        obj = valid_objs[idx]
        x_val = float(obj["x"])
        y_val = float(obj["y"])
        a_val = float(obj["a"])
        b_val = float(obj["b"])
        theta_r = float(obj["theta"])
        sep_flag = int(obj["flag"])

        edge_dist = max(
            0.0,
            float(min(x_val, (width - 1) - x_val, y_val, (height - 1) - y_val)),
        )
        cos_t = math.cos(theta_r)
        sin_t = math.sin(theta_r)
        ext_x = math.hypot(2.0 * a_val * cos_t, 2.0 * b_val * sin_t) + edge_buf
        ext_y = math.hypot(2.0 * a_val * sin_t, 2.0 * b_val * cos_t) + edge_buf
        near_edge = bool(
            x_val < ext_x
            or x_val > (width - 1) - ext_x
            or y_val < ext_y
            or y_val > (height - 1) - ext_y
            or (sep_flag & 8) != 0
        )

        x0 = max(0, min(width - 1, int(obj["xmin"])))
        x1 = max(x0 + 1, min(width, int(obj["xmax"]) + 1))
        y0 = max(0, min(height - 1, int(obj["ymin"])))
        y1 = max(y0 + 1, min(height, int(obj["ymax"]) + 1))
        patch = raw_arr[y0:y1, x0:x1]
        finite_patch = patch[np.isfinite(patch)]
        max_adu = (
            float(np.max(finite_patch))
            if finite_patch.size > 0
            else float(bkg_median + float(obj["peak"]))
        )
        is_saturated = bool(max_adu >= sat_level or (sep_flag & 4) != 0)

        elong = float(elongations[idx])
        shape_cls = "streak" if elong >= cfg.elongation_threshold else "point"
        obj_cls = _semantic_class(shape_cls, detected_mode)
        sort_group = 0 if obj_cls == "target" else (1 if obj_cls == "star" else 2)
        flux_val = float(obj["flux"])
        provisional.append(
            (
                sort_group,
                -flux_val,
                {
                    "x": x_val,
                    "y": y_val,
                    "x_err": _safe_centroid_err(float(obj["errx2"])),
                    "y_err": _safe_centroid_err(float(obj["erry2"])),
                    "flux": flux_val,
                    "peak": float(obj["peak"]),
                    "snr": float(snrs[idx]),
                    "npix": int(obj["npix"]),
                    "a": a_val,
                    "b": b_val,
                    "theta_deg": float(math.degrees(theta_r)),
                    "elongation": elong,
                    "shape_class": shape_cls,
                    "object_class": obj_cls,
                    "sep_flag": sep_flag,
                    "edge_distance_px": edge_dist,
                    "near_edge": near_edge,
                    "is_saturated": is_saturated,
                },
            )
        )

    provisional.sort(key=lambda item: (item[0], item[1]))

    detections = tuple(
        Detection(
            frame=meta.path.name,
            date_obs=meta.date_obs,
            jd=meta.jd,
            jd_mid=meta.jd_mid,
            detection_id=f"DET_{seq:04d}",
            track_id=None,
            x=fields["x"],
            y=fields["y"],
            x_err=fields["x_err"],
            y_err=fields["y_err"],
            ra_deg=None,
            dec_deg=None,
            flux=fields["flux"],
            peak=fields["peak"],
            snr=fields["snr"],
            npix=fields["npix"],
            a=fields["a"],
            b=fields["b"],
            theta_deg=fields["theta_deg"],
            elongation=fields["elongation"],
            shape_class=fields["shape_class"],
            object_class=fields["object_class"],
            tracking_mode_detected=detected_label,
            sep_flag=fields["sep_flag"],
            timesys=meta.timesys,
            edge_distance_px=fields["edge_distance_px"],
            near_edge=fields["near_edge"],
            is_saturated=fields["is_saturated"],
        )
        for seq, (_, _, fields) in enumerate(provisional, start=1)
    )

    return FrameDetectionResult(
        metadata=meta,
        is_calibrated=is_calibrated,
        thresh_sigma_used=effective_thresh,
        background_median=bkg_median,
        background_rms=bkg_rms,
        raw_source_count=raw_count,
        filtered_hot_pixel_count=filtered_hot_pixels,
        tracking_mode_detected=detected_mode,
        tracking_confidence=confidence,
        streak_fraction=streak_fraction,
        dominant_streak_angle_deg=dom_angle_deg,
        streak_angle_coherence=coherence,
        warnings=tuple(frame_warnings),
        detections=detections,
        nonfinite_pixel_count=nonfinite_count,
    )


def save_detections_csv(
    result: FrameDetectionResult,
    output_path: str | Path,
) -> Path:
    """Save frame detections to a flat CSV file with tracking-ready columns."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for det in result.detections:
            row = det.to_record()
            writer.writerow({k: ("" if v is None else v) for k, v in row.items()})
    return out


def save_detections_json(
    result: FrameDetectionResult,
    output_path: str | Path,
) -> Path:
    """Save frame summary, warnings, and detections to a formatted JSON file."""
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2, ensure_ascii=False)
    return out


def detect_fits_file(
    path: str | Path,
    *,
    app_config: AppConfig | None = None,
    thresh_sigma: float | None = None,
    save_csv: bool = False,
    save_json: bool = False,
    output_dir: str | Path | None = None,
    emit_warnings: bool = True,
) -> FrameDetectionResult:
    """Load a FITS file, run detection, and optionally save CSV/JSON outputs."""
    default_focal = app_config.telescope.default_focal_length_mm if app_config else 4000.0
    min_focal = app_config.telescope.min_valid_focal_length_mm if app_config else 50.0
    det_cfg = app_config.detection if app_config else DetectionConfig()

    fits_image = load_fits_image(
        path,
        dtype=np.float32,
        default_focal_length_mm=default_focal,
        min_valid_focal_length_mm=min_focal,
        emit_warnings=False,
    )
    result = detect_sources(
        fits_image,
        config=det_cfg,
        thresh_sigma=thresh_sigma,
        emit_warnings=emit_warnings,
    )

    if save_csv or save_json:
        target_dir = (
            Path(output_dir)
            if output_dir is not None
            else (app_config.paths.detections_dir if app_config else Path("data/processed/detections"))
        )
        stem = fits_image.metadata.path.stem
        if save_csv:
            save_detections_csv(result, target_dir / f"{stem}_detections.csv")
        if save_json:
            save_detections_json(result, target_dir / f"{stem}_detections.json")

    return result
