# Astro Image Processor

A portable Python project designed for processing astronomical `.fit` / `.fits` images on Ubuntu (WSL and data center servers) using `astropy`, `ccdproc`, `numpy`, `scipy`, `sep`, `photutils`, and a local `astrometry.net` (`solve-field`) installation.

> This project is being developed with the assistance of **Gemini**, **Antigravity** and **Claude**.

## Project Structure

```text
astro_image_processor/
├── LICENSE                     # MIT License
├── config.yaml                 # Default project, astrometry, and plotting settings
├── .env.example                # Template for server-specific path configurations
├── .gitignore                  # Excludes large FITS/index files, .venv, and .env from Git
├── pyproject.toml              # Test (pytest) configuration
├── requirements.txt            # Python dependencies
├── data/
│   ├── raw/                    # Raw astronomical FITS images
│   ├── calibration/            # Raw Bias / Dark / Flat calibration frames
│   ├── calibrated/             # Calibrated images and masters/ directory
│   ├── catalogs/               # Catalog, ephemeris, and conjunction (.xlsx/.txt/.csv) files
│   └── processed/              # Final processed outputs (detections/, previews/, wcs/, tracks/)
├── src/
│   └── astro_processor/
│       ├── __init__.py
│       ├── config.py           # config.yaml + .env reader (no hardcoded paths)
│       ├── fits_io.py          # FITS reader, header summary, jd_mid, altitude, and tracking hint
│       ├── calibration.py      # Optional ccdproc-based Bias/Dark/Flat calibration
│       ├── detector.py         # SEP background, source detection, AUTO mode, and CSV/JSON output
│       ├── streak_detector.py  # Directional matched filter and edge-guarded star streak detection for NT frames
│       ├── preview.py          # Matplotlib (Agg) headless detection and track/O-C PNG preview generator
│       ├── wcs_solver.py       # Local astrometry.net (solve-field) WCS solver, .corr, and RA/Dec mapping
│       ├── tracker.py          # NT-priority 3-layer star rejection, kinematic tracking, and POD output
│       └── catalog_matcher.py  # Dual-mode ephemeris interpolation and TKS_Conj_*.xlsx matcher
└── tests/
    ├── test_config.py          # Configuration tests
    ├── test_fits_io.py         # FITS reading and header tests
    ├── test_calibration.py     # Bias/Dark/Flat calibration and fallback tests
    ├── test_detector.py        # Detection, AUTO tracking, and preview tests
    ├── test_streak_detector.py # Directional matched filter and edge-guard tests
    ├── test_wcs_solver.py      # Local WCS solver, XYLS, and RA/Dec transformation tests
    ├── test_tracker.py         # Multi-frame tracking, star rejection, RA 0°/360°, and gap tests
    └── test_catalog_matcher.py # Ephemeris interpolation, TIMESYS, and TKS_Conj matching tests