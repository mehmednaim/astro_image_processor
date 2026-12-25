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
