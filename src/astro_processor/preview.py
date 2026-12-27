"""Headless Matplotlib (Agg) preview rendering for astronomical FITS detections."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.visualization import (
    AsinhStretch,
    ImageNormalize,
    PercentileInterval,
    ZScaleInterval,
)
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse

from astro_processor.detector import FrameDetectionResult
from astro_processor.fits_io import FitsImage

_CLASS_STYLES: dict[str, dict[str, object]] = {
    "target": {
        "edgecolor": "#00E5FF",
        "linewidth": 1.6,
        "linestyle": "-",
        "alpha": 0.95,
        "label": "Target (object candidate)",
    },
    "star": {
        "edgecolor": "#FFB300",
        "linewidth": 1.0,
        "linestyle": "--",
        "alpha": 0.75,
        "label": "Star",
    },
    "unknown": {
        "edgecolor": "#FF4081",
        "linewidth": 1.2,
        "linestyle": ":",
        "alpha": 0.85,
        "label": "Unclassified",
    },
}


def _build_normalizer(data: np.ndarray) -> ImageNormalize:
    """Create a robust astronomical display stretch (ZScale with percentile fallback)."""
    finite = data[np.isfinite(data)]
    if finite.size == 0 or float(np.nanmin(finite)) == float(np.nanmax(finite)):
        return ImageNormalize(vmin=0.0, vmax=1.0)
    try:
        interval = ZScaleInterval()
        vmin, vmax = interval.get_limits(data)
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmax <= vmin:
            raise ValueError("Degenerate ZScale limits")
        return ImageNormalize(vmin=float(vmin), vmax=float(vmax), stretch=AsinhStretch())
    except Exception:
        return ImageNormalize(
            data, interval=PercentileInterval(99.5), stretch=AsinhStretch()
        )


def save_detection_preview(
    fits_image: FitsImage,
    result: FrameDetectionResult,
    output_path: str | Path,
    *,
    dpi: int = 150,
    max_target_labels: int = 30,
    max_star_labels: int = 10,
    show_stars: bool = True,
) -> Path:
    """Render an annotated headless PNG preview using Matplotlib's Agg backend.

    Draws ZScale-stretched FITS pixels with color-coded ellipses for targets and stars,
    preferring ``track_id`` (e.g. ``OBJ_001``) over ``detection_id`` (``DET_0001``)
    when tracking IDs are present.
    """
    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    data = fits_image.data
    height, width = data.shape[:2]
    norm = _build_normalizer(data)

    # Use Figure + FigureCanvasAgg directly so rendering is 100% headless & display-free
    fig = Figure(figsize=(10, 10), dpi=dpi, facecolor="#111318")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor("#111318")

    ax.imshow(data, origin="lower", cmap="gray", norm=norm, interpolation="nearest")

    # Scale minimum visible marker radius so annotations remain readable on 4K images
    min_radius_px = max(6.0, min(width, height) * 0.008)
    label_offset_px = max(6.0, min(width, height) * 0.009)

    target_labels_drawn = 0
    star_labels_drawn = 0

    for det in result.detections:
        if det.object_class == "star" and not show_stars:
            continue

        style = _CLASS_STYLES.get(det.object_class, _CLASS_STYLES["unknown"])
        semi_major = max(3.0 * det.a, min_radius_px)
        semi_minor = max(3.0 * det.b, min_radius_px * 0.65)

        ellipse = Ellipse(
            xy=(det.x, det.y),
            width=2.0 * semi_major,
            height=2.0 * semi_minor,
            angle=det.theta_deg,
            facecolor="none",
            edgecolor=str(style["edgecolor"]),
            linewidth=float(style["linewidth"]),
            linestyle=str(style["linestyle"]),
            alpha=float(style["alpha"]),
        )
        ax.add_patch(ellipse)

        label_text = det.track_id or det.detection_id
        should_label = False
        if det.object_class == "target" and target_labels_drawn < max_target_labels:
            should_label = True
            target_labels_drawn += 1
        elif det.object_class == "star" and star_labels_drawn < max_star_labels:
            should_label = True
            star_labels_drawn += 1
        elif det.object_class == "unknown" and target_labels_drawn < max_target_labels:
            should_label = True
            target_labels_drawn += 1

        if should_label:
            ax.text(
                det.x + label_offset_px,
                det.y + label_offset_px,
                f"{label_text} (e={det.elongation:.1f})",
                color=str(style["edgecolor"]),
                fontsize=7.5 if det.object_class == "target" else 6.5,
                fontweight="bold" if det.object_class == "target" else "normal",
                bbox={
                    "boxstyle": "round,pad=0.18",
                    "facecolor": "#111318",
                    "edgecolor": "none",
                    "alpha": 0.65,
                },
                clip_on=True,
            )

    mode_str = (
        result.tracking_mode_detected.value
        if result.tracking_mode_detected is not None
        else "UNKNOWN"
    )
    meta = result.metadata
    hint_str = (
        f"{meta.tracking_hint.mode.value} ({meta.tracking_hint.source})"
        if meta.tracking_hint.mode is not None
        else "none"
    )
    title = (
        f"{meta.path.name}  |  {meta.width}x{meta.height}  |  "
        f"Mode: {mode_str} (conf={result.tracking_confidence:.2f}, hint={hint_str})"
    )
    subtitle = (
        f"Targets: {result.target_count}  |  Stars: {result.star_count}  |  "
        f"Bkg: {result.background_median:.1f} +/- {result.background_rms:.1f} ADU  |  "
        f"UT: {meta.date_obs or 'N/A'}"
    )
    ax.set_title(f"{title}\n{subtitle}", color="white", fontsize=9.5, pad=10)
    ax.set_xlabel("X (px)", color="#CCCCCC", fontsize=8.5)
    ax.set_ylabel("Y (px)", color="#CCCCCC", fontsize=8.5)
    ax.tick_params(colors="#AAAAAA", labelsize=8)

    if result.warnings:
        warning_banner = "WARNING: " + " | ".join(result.warnings)
        ax.text(
            0.5,
            0.015,
            warning_banner,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            color="#FFE082",
            fontsize=8.0,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.35",
                "facecolor": "#7F1D1D",
                "edgecolor": "#F87171",
                "alpha": 0.9,
            },
        )

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=str(_CLASS_STYLES["target"]["edgecolor"]),
            lw=2.0,
            ls="-",
            label=f"Target ({result.target_count})",
        ),
        Line2D(
            [0],
            [0],
            color=str(_CLASS_STYLES["star"]["edgecolor"]),
            lw=1.4,
            ls="--",
            label=f"Star ({result.star_count})",
        ),
    ]
    legend = ax.legend(
        handles=legend_handles,
        loc="upper right",
        facecolor="#1B1F2A",
        edgecolor="#444B5A",
        labelcolor="white",
        fontsize=8.0,
    )
    legend.set_zorder(10)

    fig.tight_layout()
    fig.savefig(out, dpi=dpi, facecolor=fig.get_facecolor())
    return out


_TRACK_PALETTE: tuple[str, ...] = (
    "#00E5FF",
    "#76FF03",
    "#FF4081",
    "#FFEA00",
    "#E040FB",
    "#FF9100",
    "#18FFFF",
    "#69F0AE",
)


def _unwrap_ra_series_deg(ra_values: list[float]) -> list[float]:
    """Unwrap an ordered RA sequence cleanly across the 0°/360° meridian."""
    if not ra_values:
        return []
    out = [ra_values[0]]
    for prev_ra, curr_ra in zip(ra_values[:-1], ra_values[1:], strict=True):
        diff = ((curr_ra - prev_ra + 180.0) % 360.0) - 180.0
        out.append(out[-1] + diff)
    return out


def save_tracking_preview(
    tracking_result: object,
    output_path: str | Path,
    *,
    fits_images: object = None,
    predictions: dict[str, object] | None = None,
    title_override: str | None = None,
    dpi: int = 150,
    max_rejected_markers: int = 120,
    max_labeled_tracks: int = 10,
) -> Path:
    """Render a 3-panel headless PNG preview for multi-frame tracking & catalog matching.

    Panels:
    - Left: reference/max-stack FITS pixels (if provided) with pixel trajectories ``(x, y)``,
      quality rings (``near_edge`` / ``is_saturated``), and rejected star markers.
    - Top-right: unwrapped celestial sky tracks ``(RA, Dec)`` comparing observed ``O``
      vs catalog/conjunction predictions ``C``.
    - Bottom-right: ``(O - C)`` residuals (``Δα·cosδ``, ``Δδ``, ``sep`` in arcseconds)
      or angular rate summary when no catalog match is available.
    """
    from astro_processor.catalog_matcher import TrackPrediction
    from astro_processor.tracker import MultiFrameTrackingResult, signed_ra_diff_deg

    if not isinstance(tracking_result, MultiFrameTrackingResult):
        raise TypeError("tracking_result must be a MultiFrameTrackingResult.")

    out = Path(output_path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    fig = Figure(figsize=(15.5, 8.2), dpi=dpi, facecolor="#111318")
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0], height_ratios=[1.05, 0.95], hspace=0.33, wspace=0.25)
    ax_img = fig.add_subplot(gs[:, 0])
    ax_sky = fig.add_subplot(gs[0, 1])
    ax_res = fig.add_subplot(gs[1, 1])

    for ax in (ax_img, ax_sky, ax_res):
        ax.set_facecolor("#161A22")
        ax.tick_params(colors="#CCCCCC", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#3A4150")

    # Optional FITS image backdrop (single image or max-stack composite)
    frames_list: list[FitsImage] = []
    if isinstance(fits_images, FitsImage):
        frames_list = [fits_images]
    elif fits_images is not None:
        frames_list = [fi for fi in fits_images if isinstance(fi, FitsImage)]

    if frames_list:
        ref_shape = frames_list[0].data.shape[:2]
        same_shape = [fi.data for fi in frames_list if fi.data.shape[:2] == ref_shape]
        if len(same_shape) == 1:
            disp_data = np.asarray(same_shape[0], dtype=np.float32)
        else:
            disp_data = np.nanmax(np.stack([np.asarray(d, dtype=np.float32) for d in same_shape], axis=0), axis=0)
        norm = _build_normalizer(disp_data)
        ax_img.imshow(disp_data, origin="lower", cmap="gray", norm=norm, interpolation="nearest")
        h_img, w_img = disp_data.shape[:2]
        ax_img.set_xlim(-0.5, w_img - 0.5)
        ax_img.set_ylim(-0.5, h_img - 0.5)
    else:
        ax_img.grid(color="#2B3240", linestyle=":", linewidth=0.6)

    # Star rejection overlays (first frame positions / subtle markers)
    rej_items = tracking_result.star_rejections[:max_rejected_markers]
    if rej_items:
        ax_img.scatter(
            [r.x for r in rej_items],
            [r.y for r in rej_items],
            s=18,
            marker="x",
            color="#FFB300",
            alpha=0.45,
            linewidths=0.75,
            label=f"Rejected stars ({len(tracking_result.star_rejections)})",
            zorder=2,
        )

    pred_map: dict[str, TrackPrediction] = {}
    if predictions:
        for k, v in predictions.items():
            if isinstance(v, TrackPrediction):
                pred_map[k] = v

    has_any_oc = False
    first_t_utc: float | None = None
    all_t = [p.jd_utc for trk in tracking_result.tracks for p in trk.points if p.jd_utc is not None]
    if all_t:
        first_t_utc = min(all_t)

    # Select prominent tracks: ALL catalog-matched tracks + top unmatched tracks up to max_labeled_tracks
    matched_ids = [t.track_id for t in tracking_result.tracks if t.matched_object is not None]
    unmatched_sorted = sorted(
        (t for t in tracking_result.tracks if t.matched_object is None),
        key=lambda t: (len(t.points), float(np.mean([p.snr for p in t.points]))),
        reverse=True,
    )
    remaining_slots = max(0, int(max_labeled_tracks) - len(matched_ids))
    prominent_ids: set[str] = set(matched_ids) | {
        t.track_id for t in unmatched_sorted[:remaining_slots]
    }
    n_bg_tracks = max(0, len(tracking_result.tracks) - len(prominent_ids))
    bg_img_labeled = False
    bg_sky_labeled = False

    sky_ra_anchor: float | None = None
    prom_idx = 0
    # Draw background tracks first so prominent tracks always sit cleanly on top
    ordered_tracks = [
        *[t for t in tracking_result.tracks if t.track_id not in prominent_ids],
        *[t for t in tracking_result.tracks if t.track_id in prominent_ids],
    ]
    for trk in ordered_tracks:
        xs = [p.x for p in trk.points]
        ys = [p.y for p in trk.points]
        is_prominent = trk.track_id in prominent_ids

        if not is_prominent:
            bg_lbl = None
            if not bg_img_labeled:
                bg_lbl = f"Unmatched background tracks ({n_bg_tracks})"
                bg_img_labeled = True
            ax_img.plot(xs, ys, color="#64748B", linewidth=0.85, alpha=0.32, zorder=3, label=bg_lbl)
            ax_img.scatter(xs, ys, s=12, color="#64748B", alpha=0.32, linewidths=0.0, zorder=3)

            sky_pts = [p for p in trk.points if p.ra_deg is not None and p.dec_deg is not None]
            if sky_pts:
                raw_ras = [float(p.ra_deg) for p in sky_pts]  # type: ignore[arg-type]
                decs = [float(p.dec_deg) for p in sky_pts]  # type: ignore[arg-type]
                if sky_ra_anchor is None:
                    sky_ra_anchor = raw_ras[0]
                unw_ras = _unwrap_ra_series_deg(
                    [sky_ra_anchor + signed_ra_diff_deg(r0, sky_ra_anchor) for r0 in raw_ras]
                )
                sky_bg_lbl = None
                if not bg_sky_labeled:
                    sky_bg_lbl = f"Unmatched background ({n_bg_tracks})"
                    bg_sky_labeled = True
                ax_sky.plot(
                    unw_ras,
                    decs,
                    color="#64748B",
                    linewidth=0.75,
                    alpha=0.28,
                    marker=".",
                    markersize=3.0,
                    zorder=2,
                    label=sky_bg_lbl,
                )
            continue

        color = _TRACK_PALETTE[prom_idx % len(_TRACK_PALETTE)]
        prom_idx += 1
        tag = f"{trk.track_id}"
        if trk.matched_object:
            tag += f" | {trk.matched_object}"
        tag += f" [{trk.kinematic_class}]"

        ax_img.plot(xs, ys, color=color, linewidth=1.8, alpha=0.92, zorder=4, label=tag)
        ax_img.scatter(xs, ys, s=30, color=color, edgecolors="#111318", linewidths=0.6, zorder=5)
        ax_img.text(
            xs[0] + 10,
            ys[0] + 10,
            tag,
            color=color,
            fontsize=7.3,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "#111318", "edgecolor": color, "alpha": 0.78, "lw": 0.6},
            clip_on=True,
            zorder=6,
        )

        # Highlight near_edge / is_saturated quality rings without breaking trajectory
        for pt in trk.points:
            if pt.near_edge:
                ax_img.scatter([pt.x], [pt.y], s=110, facecolors="none", edgecolors="#FF5252", linewidths=1.3, zorder=6)
            if pt.is_saturated:
                ax_img.scatter([pt.x], [pt.y], s=155, facecolors="none", edgecolors="#FFD740", linewidths=1.2, linestyle="--", zorder=6)

        # Celestial sky panel (wrap-safe)
        sky_pts = [p for p in trk.points if p.ra_deg is not None and p.dec_deg is not None]
        if sky_pts:
            raw_ras = [float(p.ra_deg) for p in sky_pts]  # type: ignore[arg-type]
            decs = [float(p.dec_deg) for p in sky_pts]  # type: ignore[arg-type]
            if sky_ra_anchor is None:
                sky_ra_anchor = raw_ras[0]
            unw_ras = [
                sky_ra_anchor + signed_ra_diff_deg(r0, sky_ra_anchor)
                for r0 in raw_ras
            ]
            # Smooth consecutive step jumps if track spans widely
            unw_ras = _unwrap_ra_series_deg(unw_ras)
            ax_sky.plot(unw_ras, decs, color=color, linewidth=1.8, marker="o", markersize=4.5, zorder=4, label=f"{trk.track_id} (O)")

            mp = pred_map.get(trk.track_id)
            if mp is not None:
                c_ras: list[float] = []
                c_decs: list[float] = []
                for p_rd in mp.predicted_radec_deg:
                    if p_rd is not None:
                        c_ras.append(sky_ra_anchor + signed_ra_diff_deg(p_rd[0], sky_ra_anchor))
                        c_decs.append(p_rd[1])
                if c_ras:
                    c_ras = _unwrap_ra_series_deg(c_ras)
                    ax_sky.plot(c_ras, c_decs, color=color, linewidth=1.2, linestyle="--", marker="x", markersize=5.5, alpha=0.9, zorder=5, label=f"{trk.matched_object or trk.track_id} (C)")

        # Bottom-right residuals panel
        t_secs = [
            ((p.jd_utc - first_t_utc) * 86400.0) if (p.jd_utc is not None and first_t_utc is not None) else float(p.frame_index)
            for p in trk.points
        ]
        oc_pts = [
            (ts, p.o_c_ra_arcsec, p.o_c_dec_arcsec, p.o_c_sep_arcsec)
            for ts, p in zip(t_secs, trk.points, strict=True)
            if p.o_c_sep_arcsec is not None
        ]
        if oc_pts:
            has_any_oc = True
            ot = [item[0] for item in oc_pts]
            o_ra = [item[1] for item in oc_pts]
            o_dec = [item[2] for item in oc_pts]
            o_sep = [item[3] for item in oc_pts]
            rms_lbl = f"{trk.o_c_rms_arcsec:.2f}\"" if trk.o_c_rms_arcsec is not None else "N/A"
            ax_res.plot(ot, o_sep, color=color, linewidth=1.6, marker="o", markersize=4.0, label=f"{trk.track_id} sep (RMS={rms_lbl})")
            ax_res.plot(ot, o_ra, color=color, linewidth=0.9, linestyle="--", alpha=0.65)
            ax_res.plot(ot, o_dec, color=color, linewidth=0.9, linestyle=":", alpha=0.65)

    ax_img.set_title("Pixel Trajectories & Quality Flags", color="white", fontsize=10, pad=8)
    ax_img.set_xlabel("X (px)", color="#CCCCCC", fontsize=8.5)
    ax_img.set_ylabel("Y (px)", color="#CCCCCC", fontsize=8.5)
    if ax_img.get_legend_handles_labels()[0]:
        lg1 = ax_img.legend(loc="best", fontsize=6.8, facecolor="#1B1F2A", edgecolor="#444B5A", labelcolor="white")
        lg1.set_zorder(10)

    ax_sky.set_title("Celestial Sky Tracks (O vs C, Topocentric ICRS)", color="white", fontsize=10, pad=8)
    ax_sky.set_xlabel("RA (deg, unwrapped)", color="#CCCCCC", fontsize=8.5)
    ax_sky.set_ylabel("Dec (deg)", color="#CCCCCC", fontsize=8.5)
    ax_sky.grid(color="#2B3240", linestyle=":", linewidth=0.6)
    ax_sky.invert_xaxis()
    if ax_sky.get_legend_handles_labels()[0]:
        ax_sky.legend(loc="best", fontsize=6.6, facecolor="#1B1F2A", edgecolor="#444B5A", labelcolor="white")

    if has_any_oc:
        ax_res.set_title("Catalog Residuals (O - C): solid=sep, dashed=Δα·cosδ, dotted=Δδ", color="white", fontsize=9.2, pad=8)
        ax_res.set_xlabel("Elapsed Time (s) from first frame", color="#CCCCCC", fontsize=8.5)
        ax_res.set_ylabel("Residual (arcsec)", color="#CCCCCC", fontsize=8.5)
        ax_res.axhline(0.0, color="#667085", linewidth=0.8, linestyle="-")
        ax_res.grid(color="#2B3240", linestyle=":", linewidth=0.6)
        ax_res.legend(loc="best", fontsize=6.8, facecolor="#1B1F2A", edgecolor="#444B5A", labelcolor="white")
    else:
        ax_res.set_title("Earth-Fixed Drift Rate (arcsec/s)", color="white", fontsize=10, pad=8)
        ax_res.set_xlabel("Track ID", color="#CCCCCC", fontsize=8.5)
        ax_res.set_ylabel("Drift Rate (arcsec/s)", color="#CCCCCC", fontsize=8.5)
        prom_tracks = [t for t in tracking_result.tracks if t.track_id in prominent_ids]
        t_ids = [t.track_id for t in prom_tracks]
        drifts = [t.earth_fixed_drift_arcsec_s or 0.0 for t in prom_tracks]
        colors = [_TRACK_PALETTE[i % len(_TRACK_PALETTE)] for i in range(len(t_ids))]
        if t_ids:
            ax_res.bar(t_ids, drifts, color=colors, alpha=0.85)
            ax_res.tick_params(axis="x", rotation=25)
        ax_res.grid(color="#2B3240", linestyle=":", linewidth=0.6, axis="y")

    header_title = title_override or (
        f"Multi-Frame Tracking Preview  |  Frames: {len(tracking_result.enriched_frames)}  |  "
        f"Tracks: {len(tracking_result.tracks)}  |  Rejected Stars: {len(tracking_result.star_rejections)}"
    )
    fig.suptitle(header_title, color="white", fontsize=11.5, fontweight="bold", y=0.98)

    if tracking_result.warnings:
        warn_text = "WARNING: " + " | ".join(tracking_result.warnings[:3])
        fig.text(
            0.5,
            0.01,
            warn_text,
            ha="center",
            va="bottom",
            color="#FFE082",
            fontsize=7.5,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#7F1D1D", "edgecolor": "#F87171", "alpha": 0.9},
        )

    fig.subplots_adjust(left=0.055, right=0.975, top=0.90, bottom=0.09)
    fig.savefig(out, dpi=dpi, facecolor=fig.get_facecolor())
    return out
