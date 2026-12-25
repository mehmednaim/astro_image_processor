"""Optional CCD Bias/Dark/Flat calibration built on ccdproc and Astropy CCDData."""

from __future__ import annotations

import re
import warnings as py_warnings
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import astropy.units as u
import ccdproc
import numpy as np
from astropy.io import fits
from astropy.nddata import CCDData
from astropy.stats import mad_std

from astro_processor.config import AppConfig, CalibrationConfig
from astro_processor.fits_io import (
    DEFAULT_FITS_EXTENSIONS,
    FitsImage,
    FitsMetadata,
    load_fits_image,
    read_fits_metadata,
    scan_fits_directory,
)

_FILENAME_TYPE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bias", re.compile(r"(?:^|[\d_\-\s])(bias|zero)(?=$|[\d_\-\s\.\(])", re.IGNORECASE)),
    ("dark", re.compile(r"(?:^|[\d_\-\s])dark(?=$|[\d_\-\s\.\(])", re.IGNORECASE)),
    ("flat", re.compile(r"(?:^|[\d_\-\s])flat(?=$|[\d_\-\s\.\(])", re.IGNORECASE)),
)


@dataclass(frozen=True)
class CalibrationFrameInfo:
    """Indexed calibration frame classified primarily by FITS IMAGETYP header."""

    metadata: FitsMetadata
    frame_type: str  # "bias", "dark", "flat", "light", or "unknown"
    filename_cue: str | None
    type_mismatch_warning: str | None


@dataclass(frozen=True)
class CalibrationResult:
    """Outcome of attempting optional Bias/Dark/Flat calibration on a science frame."""

    image: FitsImage
    calibrated: bool
    calstat: str  # e.g. "BDF", "BD", "BF", "NONE"
    applied_bias: bool
    applied_dark: bool
    applied_flat: bool
    bias_count: int
    dark_count: int
    flat_count: int
    selected_dark_night: str | None
    output_path: Path | None
    master_bias_path: Path | None
    master_dark_path: Path | None
    master_flat_path: Path | None
    warnings: tuple[str, ...]


def _infer_filename_cal_cue(file_path: Path) -> str | None:
    stem = file_path.stem
    for cal_type, pattern in _FILENAME_TYPE_PATTERNS:
        if pattern.search(stem):
            return cal_type
    return None


def classify_calibration_frame(meta: FitsMetadata) -> CalibrationFrameInfo:
    """Classify a FITS frame using IMAGETYP header first, warning on filename contradictions.

    Real-world telescope archives occasionally contain mislabeled filenames (e.g.
    ``*flat*.fit`` whose FITS header actually records ``IMAGETYP = 'Dark Frame'``).
    Trusting ``IMAGETYP`` prevents corrupting Master Flats with dark frames.
    """
    filename_cue = _infer_filename_cal_cue(meta.path)
    img_type = (meta.image_type or "").strip().lower()

    if "bias" in img_type or "zero" in img_type:
        header_type = "bias"
    elif "dark" in img_type:
        header_type = "dark"
    elif "flat" in img_type:
        header_type = "flat"
    elif any(tok in img_type for tok in ("light", "object", "science")):
        header_type = "light"
    else:
        header_type = "unknown"

    mismatch: str | None = None
    if header_type != "unknown":
        frame_type = header_type
        if filename_cue is not None and filename_cue != header_type:
            mismatch = (
                f"Calibration frame type mismatch for {meta.path.name}: "
                f"filename suggests '{filename_cue}', but FITS IMAGETYP is "
                f"'{meta.image_type}'; trusting FITS header ('{header_type}')."
            )
    elif filename_cue is not None:
        frame_type = filename_cue
    else:
        frame_type = "unknown"

    return CalibrationFrameInfo(
        metadata=meta,
        frame_type=frame_type,
        filename_cue=filename_cue,
        type_mismatch_warning=mismatch,
    )


def index_calibration_directory(
    calibration_dir: str | Path,
    *,
    extensions: Sequence[str] = DEFAULT_FITS_EXTENSIONS,
    recursive: bool = True,
) -> tuple[list[CalibrationFrameInfo], list[str]]:
    """Scan a calibration directory and classify Bias/Dark/Flat frames by FITS header."""
    cal_path = Path(calibration_dir).expanduser().resolve()
    if not cal_path.is_dir():
        return [], [f"Calibration directory not found: {cal_path}; skipping calibration."]

    metas = scan_fits_directory(cal_path, extensions=extensions, recursive=recursive)
    indexed: list[CalibrationFrameInfo] = []
    warnings_list: list[str] = []
    for meta in metas:
        info = classify_calibration_frame(meta)
        indexed.append(info)
        if info.type_mismatch_warning:
            warnings_list.append(info.type_mismatch_warning)
    return indexed, warnings_list


def _sensor_compatible(cal: FitsMetadata, science: FitsMetadata) -> bool:
    if (cal.width, cal.height) != (science.width, science.height):
        return False
    if (cal.x_binning, cal.y_binning) != (science.x_binning, science.y_binning):
        return False
    if cal.instrument and science.instrument:
        if cal.instrument.strip().lower() != science.instrument.strip().lower():
            return False
    return True


def _night_key(meta: FitsMetadata) -> str:
    if meta.date_obs and len(meta.date_obs) >= 10:
        return meta.date_obs[:10]
    if meta.jd is not None:
        return f"JD{int(round(meta.jd))}"
    return "unknown"


def _select_nearest_night_group(
    candidates: Sequence[CalibrationFrameInfo],
    science: FitsMetadata,
    *,
    prefer_nearest_night: bool,
    max_date_diff_days: float,
) -> tuple[list[CalibrationFrameInfo], str | None]:
    """Select the calibration night group closest in time to the science frame."""
    if not candidates:
        return [], None

    if not prefer_nearest_night or science.jd is None:
        return list(candidates), _night_key(candidates[0].metadata)

    groups: dict[str, list[CalibrationFrameInfo]] = defaultdict(list)
    for item in candidates:
        groups[_night_key(item.metadata)].append(item)

    scored: list[tuple[float, str, list[CalibrationFrameInfo]]] = []
    for night, items in groups.items():
        jds = [it.metadata.jd for it in items if it.metadata.jd is not None]
        if jds:
            mean_jd = float(np.mean(jds))
            diff_days = abs(mean_jd - science.jd)
        else:
            diff_days = float("inf")
        if max_date_diff_days > 0 and np.isfinite(diff_days) and diff_days > max_date_diff_days:
            continue
        scored.append((diff_days, night, items))

    if not scored:
        return [], None

    scored.sort(key=lambda tup: (tup[0], -len(tup[2]), tup[1]))
    _, best_night, best_items = scored[0]
    return best_items, best_night


def _to_ccddata(path: Path) -> CCDData:
    loaded = load_fits_image(path, dtype=np.float32)
    return CCDData(loaded.data.astype(np.float32), meta=loaded.header, unit=u.adu)


def _combine_ccds(
    ccds: Sequence[CCDData],
    cfg: CalibrationConfig,
    *,
    scale_fn=None,
) -> CCDData:
    if len(ccds) == 1:
        single = ccds[0].copy()
        if scale_fn is not None:
            factor = float(scale_fn(single.data))
            single.data = (single.data * factor).astype(np.float32)
        return single

    combined = ccdproc.combine(
        list(ccds),
        method=cfg.combine_method,
        sigma_clip=cfg.sigma_clip,
        sigma_clip_low_thresh=cfg.sigma_clip_low_thresh,
        sigma_clip_high_thresh=cfg.sigma_clip_high_thresh,
        sigma_clip_func=np.ma.median,
        sigma_clip_dev_func=mad_std,
        scale=scale_fn,
        mem_limit=5e8,
    )
    combined.data = np.asarray(combined.data, dtype=np.float32)
    return combined


def _sanitize_token(text: str | None, fallback: str = "any") -> str:
    if not text:
        return fallback
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip())
    return cleaned.strip("_") or fallback


def _write_ccd_fits(ccd: CCDData, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ccd.header.copy()
    for bad_key in ("BSCALE", "BZERO"):
        header.pop(bad_key, None)
    fits.PrimaryHDU(data=np.asarray(ccd.data, dtype=np.float32), header=header).writeto(
        path, overwrite=True
    )
    return path


def build_master_bias(
    bias_frames: Sequence[CalibrationFrameInfo],
    cfg: CalibrationConfig,
    *,
    output_path: Path | None = None,
) -> tuple[CCDData, Path | None]:
    """Combine Bias frames into a sigma-clipped Master Bias."""
    ccds = [_to_ccddata(f.metadata.path) for f in bias_frames]
    master = _combine_ccds(ccds, cfg)
    master.header["IMAGETYP"] = "Master Bias"
    master.header["NCOMBINE"] = len(ccds)
    master.header.add_history(
        f"Master Bias combined from {len(ccds)} frame(s) ({cfg.combine_method})"
    )
    saved = _write_ccd_fits(master, output_path) if output_path is not None else None
    return master, saved


def build_master_dark(
    dark_frames: Sequence[CalibrationFrameInfo],
    cfg: CalibrationConfig,
    *,
    master_bias: CCDData | None = None,
    output_path: Path | None = None,
) -> tuple[CCDData, Path | None]:
    """Combine Dark frames (subtracting Master Bias first when available) into Master Dark."""
    ccds: list[CCDData] = []
    exptimes: list[float] = []
    for frame in dark_frames:
        ccd = _to_ccddata(frame.metadata.path)
        if master_bias is not None:
            ccd = ccdproc.subtract_bias(ccd, master_bias)
        ccds.append(ccd)
        if frame.metadata.exptime_s is not None:
            exptimes.append(frame.metadata.exptime_s)

    master = _combine_ccds(ccds, cfg)
    master.header["IMAGETYP"] = "Master Dark"
    master.header["NCOMBINE"] = len(ccds)
    master.header["BIASSUB"] = master_bias is not None
    if exptimes:
        master.header["EXPTIME"] = float(np.median(exptimes))
    master.header.add_history(
        f"Master Dark combined from {len(ccds)} frame(s) "
        f"(bias_subtracted={master_bias is not None})"
    )
    saved = _write_ccd_fits(master, output_path) if output_path is not None else None
    return master, saved


def build_master_flat(
    flat_frames: Sequence[CalibrationFrameInfo],
    cfg: CalibrationConfig,
    *,
    master_bias: CCDData | None = None,
    master_dark: CCDData | None = None,
    dark_is_bias_subtracted: bool = False,
    output_path: Path | None = None,
) -> tuple[CCDData, Path | None]:
    """Combine Flat frames (bias/dark-corrected and median-normalized) into Master Flat."""
    ccds: list[CCDData] = []
    for frame in flat_frames:
        ccd = _to_ccddata(frame.metadata.path)
        if master_bias is not None:
            ccd = ccdproc.subtract_bias(ccd, master_bias)
        if master_dark is not None and dark_is_bias_subtracted:
            flat_exp = frame.metadata.exptime_s
            dark_exp = master_dark.header.get("EXPTIME")
            if flat_exp and dark_exp and float(dark_exp) > 0:
                scale_dark = abs(float(flat_exp) - float(dark_exp)) > 1e-3
                if not scale_dark or cfg.scale_dark_by_exptime:
                    ccd = ccdproc.subtract_dark(
                        ccd,
                        master_dark,
                        exposure_time="EXPTIME",
                        exposure_unit=u.second,
                        scale=scale_dark,
                    )
        ccds.append(ccd)

    def _inv_median(arr: np.ndarray) -> float:
        med = float(np.median(arr))
        return (1.0 / med) if med > 0 else 1.0

    master = _combine_ccds(ccds, cfg, scale_fn=_inv_median)
    med_after = float(np.median(master.data))
    if med_after > 0:
        master.data = (master.data / med_after).astype(np.float32)

    master.header["IMAGETYP"] = "Master Flat"
    master.header["NCOMBINE"] = len(ccds)
    if flat_frames[0].metadata.filter_name:
        master.header["FILTER"] = flat_frames[0].metadata.filter_name
    master.header.add_history(
        f"Master Flat combined and median-normalized from {len(ccds)} frame(s)"
    )
    saved = _write_ccd_fits(master, output_path) if output_path is not None else None
    return master, saved


def calibrate_fits_image(
    fits_image: FitsImage,
    calibration_dir: str | Path | None,
    *,
    config: CalibrationConfig | None = None,
    output_dir: str | Path | None = None,
    masters_dir: str | Path | None = None,
    extensions: Sequence[str] = DEFAULT_FITS_EXTENSIONS,
    save_calibrated: bool = True,
    emit_warnings: bool = True,
) -> CalibrationResult:
    """Optionally calibrate a science FITS image using matching Bias/Dark/Flat frames.

    If calibration is disabled, the calibration directory is empty, or no frames match
    the science frame's sensor geometry/binning/filter, this function records clear
    warnings and returns the original raw ``FitsImage`` without raising an error.
    """
    cfg = config or CalibrationConfig()
    science_meta = fits_image.metadata
    warnings_list: list[str] = []

    def _finish_uncalibrated(reason: str) -> CalibrationResult:
        warnings_list.append(reason)
        if emit_warnings:
            py_warnings.warn(reason, UserWarning, stacklevel=2)
        return CalibrationResult(
            image=fits_image,
            calibrated=False,
            calstat="NONE",
            applied_bias=False,
            applied_dark=False,
            applied_flat=False,
            bias_count=0,
            dark_count=0,
            flat_count=0,
            selected_dark_night=None,
            output_path=None,
            master_bias_path=None,
            master_dark_path=None,
            master_flat_path=None,
            warnings=tuple(warnings_list),
        )

    if not cfg.enabled:
        return _finish_uncalibrated("Calibration is disabled in configuration; using raw image.")

    if calibration_dir is None:
        return _finish_uncalibrated("No calibration directory provided; using raw image.")

    indexed, scan_warnings = index_calibration_directory(
        calibration_dir, extensions=extensions
    )
    warnings_list.extend(scan_warnings)

    if not indexed:
        return _finish_uncalibrated(
            f"No FITS calibration frames found in {calibration_dir}; using raw image."
        )

    # Filter calibration library to matching sensor geometry / binning / instrument
    compatible = [f for f in indexed if _sensor_compatible(f.metadata, science_meta)]
    if not compatible:
        return _finish_uncalibrated(
            f"No calibration frames match {science_meta.path.name} "
            f"({science_meta.width}x{science_meta.height}, "
            f"bin {science_meta.x_binning}x{science_meta.y_binning}, "
            f"instrument={science_meta.instrument}); continuing with raw image."
        )

    bias_candidates = [f for f in compatible if f.frame_type == "bias"]
    dark_candidates = [f for f in compatible if f.frame_type == "dark"]
    flat_candidates = [
        f
        for f in compatible
        if f.frame_type == "flat"
        and (
            not science_meta.filter_name
            or (f.metadata.filter_name or "").strip().lower()
            == science_meta.filter_name.strip().lower()
        )
    ]

    selected_bias, bias_night = _select_nearest_night_group(
        bias_candidates,
        science_meta,
        prefer_nearest_night=cfg.prefer_nearest_night,
        max_date_diff_days=cfg.max_date_diff_days,
    )

    # For Darks, prefer matching exposure time first; fall back to scalable darks if needed
    exact_exp_darks = [
        f
        for f in dark_candidates
        if science_meta.exptime_s is not None
        and f.metadata.exptime_s is not None
        and abs(f.metadata.exptime_s - science_meta.exptime_s) <= max(0.05, 0.01 * science_meta.exptime_s)
    ]
    dark_pool = exact_exp_darks if exact_exp_darks else (
        [f for f in dark_candidates if (f.metadata.exptime_s or 0) > 0]
        if cfg.scale_dark_by_exptime
        else []
    )
    selected_dark, dark_night = _select_nearest_night_group(
        dark_pool,
        science_meta,
        prefer_nearest_night=cfg.prefer_nearest_night,
        max_date_diff_days=cfg.max_date_diff_days,
    )

    selected_flat, flat_night = _select_nearest_night_group(
        flat_candidates,
        science_meta,
        prefer_nearest_night=cfg.prefer_nearest_night,
        max_date_diff_days=cfg.max_date_diff_days,
    )

    if not selected_bias and not selected_dark and not selected_flat:
        return _finish_uncalibrated(
            f"No compatible Bias/Dark/Flat frames within {cfg.max_date_diff_days:.0f} days "
            f"for {science_meta.path.name}; continuing with raw image."
        )

    masters_root = (
        Path(masters_dir).expanduser().resolve()
        if masters_dir is not None and cfg.save_masters
        else None
    )
    geom_tag = f"{science_meta.width}x{science_meta.height}_bin{science_meta.x_binning}x{science_meta.y_binning}"

    master_bias: CCDData | None = None
    master_bias_path: Path | None = None
    if selected_bias:
        mb_out = (
            masters_root / f"master_bias_{geom_tag}_{_sanitize_token(bias_night)}.fit"
            if masters_root
            else None
        )
        master_bias, master_bias_path = build_master_bias(
            selected_bias, cfg, output_path=mb_out
        )
    else:
        warnings_list.append(
            f"No matching Bias frames for {science_meta.path.name}; skipping bias subtraction."
        )

    master_dark: CCDData | None = None
    master_dark_path: Path | None = None
    dark_is_bias_subtracted = master_bias is not None
    if selected_dark:
        dark_exp_tag = _sanitize_token(
            f"{selected_dark[0].metadata.exptime_s:.1f}s"
            if selected_dark[0].metadata.exptime_s is not None
            else "dark"
        )
        md_out = (
            masters_root
            / f"master_dark_{geom_tag}_{dark_exp_tag}_{_sanitize_token(dark_night)}.fit"
            if masters_root
            else None
        )
        master_dark, master_dark_path = build_master_dark(
            selected_dark, cfg, master_bias=master_bias, output_path=md_out
        )
    else:
        warnings_list.append(
            f"No matching Dark frames for {science_meta.path.name}; skipping dark subtraction."
        )

    master_flat: CCDData | None = None
    master_flat_path: Path | None = None
    if selected_flat:
        filt_tag = _sanitize_token(science_meta.filter_name, fallback="nofilter")
        mf_out = (
            masters_root
            / f"master_flat_{geom_tag}_{filt_tag}_{_sanitize_token(flat_night)}.fit"
            if masters_root
            else None
        )
        master_flat, master_flat_path = build_master_flat(
            selected_flat,
            cfg,
            master_bias=master_bias,
            master_dark=master_dark,
            dark_is_bias_subtracted=dark_is_bias_subtracted,
            output_path=mf_out,
        )
    else:
        warnings_list.append(
            f"No matching Flat frames (filter={science_meta.filter_name!r}) "
            f"for {science_meta.path.name}; skipping flat-field correction."
        )

    # Apply calibration steps to the science image
    ccd = CCDData(
        fits_image.data.astype(np.float32),
        meta=fits_image.header.copy(),
        unit=u.adu,
    )
    applied_bias = False
    applied_dark = False
    applied_flat = False
    calstat_chars: list[str] = []

    if master_bias is not None:
        ccd = ccdproc.subtract_bias(ccd, master_bias)
        applied_bias = True
        calstat_chars.append("B")

    if master_dark is not None:
        sci_exp = science_meta.exptime_s
        dark_exp = master_dark.header.get("EXPTIME")
        if sci_exp is not None and dark_exp is not None and float(dark_exp) > 0:
            needs_scale = abs(float(sci_exp) - float(dark_exp)) > 1e-3
            if needs_scale and not dark_is_bias_subtracted:
                warnings_list.append(
                    f"Skipping scaled dark subtraction for {science_meta.path.name}: "
                    "Master Bias is unavailable to separate bias before scaling dark exposure."
                )
            elif needs_scale and not cfg.scale_dark_by_exptime:
                warnings_list.append(
                    f"Skipping dark subtraction for {science_meta.path.name}: "
                    f"dark exposure ({dark_exp}s) != science exposure ({sci_exp}s)."
                )
            else:
                ccd = ccdproc.subtract_dark(
                    ccd,
                    master_dark,
                    exposure_time="EXPTIME",
                    exposure_unit=u.second,
                    scale=needs_scale,
                )
                applied_dark = True
                calstat_chars.append("D")
        else:
            ccd = ccdproc.subtract_dark(
                ccd,
                master_dark,
                exposure_time="EXPTIME",
                exposure_unit=u.second,
                scale=False,
            )
            applied_dark = True
            calstat_chars.append("D")

    if master_flat is not None:
        ccd = ccdproc.flat_correct(ccd, master_flat, min_value=cfg.min_flat_value)
        applied_flat = True
        calstat_chars.append("F")

    calstat = "".join(calstat_chars) or "NONE"
    ccd.header["CALSTAT"] = calstat
    ccd.header["CALBIAS"] = len(selected_bias) if applied_bias else 0
    ccd.header["CALDARK"] = len(selected_dark) if applied_dark else 0
    ccd.header["CALFLAT"] = len(selected_flat) if applied_flat else 0
    ccd.header.add_history(
        f"Calibrated by astro_processor (CALSTAT={calstat}, "
        f"bias={len(selected_bias)}, dark={len(selected_dark)}, flat={len(selected_flat)})"
    )

    output_path: Path | None = None
    if save_calibrated and output_dir is not None:
        out_dir = Path(output_dir).expanduser().resolve()
        output_path = _write_ccd_fits(ccd, out_dir / f"{science_meta.path.stem}_cal.fit")
        calibrated_meta = read_fits_metadata(
            output_path,
            default_focal_length_mm=science_meta.effective_focal_length_mm,
            tracking_mode=science_meta.tracking_mode,
        )
    else:
        calibrated_meta = science_meta

    cal_data = np.ascontiguousarray(ccd.data, dtype=np.float32)
    calibrated_image = FitsImage(
        data=cal_data,
        header=ccd.header.copy(),
        metadata=calibrated_meta,
    )

    if emit_warnings and warnings_list:
        for msg in warnings_list:
            py_warnings.warn(msg, UserWarning, stacklevel=2)

    return CalibrationResult(
        image=calibrated_image,
        calibrated=bool(calstat_chars),
        calstat=calstat,
        applied_bias=applied_bias,
        applied_dark=applied_dark,
        applied_flat=applied_flat,
        bias_count=len(selected_bias) if applied_bias else 0,
        dark_count=len(selected_dark) if applied_dark else 0,
        flat_count=len(selected_flat) if applied_flat else 0,
        selected_dark_night=dark_night if applied_dark else None,
        output_path=output_path,
        master_bias_path=master_bias_path,
        master_dark_path=master_dark_path,
        master_flat_path=master_flat_path,
        warnings=tuple(warnings_list),
    )


def calibrate_fits_file(
    science_path: str | Path,
    *,
    app_config: AppConfig | None = None,
    calibration_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
    masters_dir: str | Path | None = None,
    save_calibrated: bool = True,
    emit_warnings: bool = True,
) -> CalibrationResult:
    """Convenience wrapper to load and optionally calibrate a science FITS file."""
    default_focal = app_config.telescope.default_focal_length_mm if app_config else 4000.0
    min_focal = app_config.telescope.min_valid_focal_length_mm if app_config else 50.0
    cal_cfg = app_config.calibration if app_config else CalibrationConfig()
    cal_in = calibration_dir or (app_config.paths.calibration_dir if app_config else None)
    cal_out = output_dir or (app_config.paths.calibrated_dir if app_config else None)
    m_out = masters_dir or (app_config.paths.masters_dir if app_config else None)
    exts = app_config.fits_extensions if app_config else DEFAULT_FITS_EXTENSIONS

    science_img = load_fits_image(
        science_path,
        dtype=np.float32,
        default_focal_length_mm=default_focal,
        min_valid_focal_length_mm=min_focal,
    )
    return calibrate_fits_image(
        science_img,
        cal_in,
        config=cal_cfg,
        output_dir=cal_out,
        masters_dir=m_out,
        extensions=exts,
        save_calibrated=save_calibrated,
        emit_warnings=emit_warnings,
    )
