"""Dual-mode catalog and conjunction matcher (ephemeris time-series + TKS_Conj workbooks).

Mode 1 (``"ephemeris"``):
    Reads RA/Dec (or Az/El) time series from ``.xlsx``, ``.csv``, ``.tsv``, or
    semicolon/whitespace-delimited ``.txt`` (including ``uyduKoordinatlari.txt``),
    aligns timestamps across ``TIMESYS`` via ``astropy.time.Time``, interpolates
    on ``S^2`` unit vectors (cubic spline for >= 4 epochs, SLERP/great-circle
    propagation for 2-3 epochs or bounded extrapolation), and computes arcsecond
    ``(O - C)`` residuals.

Mode 2 (``"conjunction_workbook"``):
    Reads ``TKS_Conj_*.xlsx`` workbooks (``Configuration``, ``Final_Results_SP``,
    ``Final_Results_TLE``), reconstructs nominal GEO ``ITRS`` positions plus
    relative ``RIC [km]`` offsets around each ``TCA (UTC)``, transforms to
    **topocentric ICRS/J2000** using observer ``EarthLocation``, and performs
    optimal 1-to-1 track assignment.
"""

from __future__ import annotations

import csv
import math
import re
import unicodedata
import warnings as py_warnings
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import astropy.units as u
import numpy as np
from astropy.coordinates import (
    AltAz,
    CartesianRepresentation,
    EarthLocation,
    GCRS,
    ITRS,
    SkyCoord,
    get_body_barycentric_posvel,
)
from astropy.time import Time
from scipy.interpolate import CubicHermiteSpline, CubicSpline
from scipy.optimize import linear_sum_assignment

from astro_processor.config import (
    DEFAULT_PRIMARY_GEO_SLOTS,
    CatalogMatchingConfig,
    DefaultGeoSlotConfig,
    ObserverConfig,
)
from astro_processor.fits_io import (
    FitsMetadata,
    jd_to_astropy_time,
    parse_site_angle_deg,
    timesys_to_astropy_time,
)
from astro_processor.tracker import (
    MultiFrameTrackingResult,
    Track,
    TrackPoint,
    angular_separation_arcsec,
    propagate_unit_vec,
    radec_to_unit_vec,
    signed_ra_diff_deg,
    tangent_offsets_arcsec,
    unit_vec_to_radec,
)

GEO_RADIUS_KM: float = 42164.1696
_C_KM_PER_S: float = 299792.458
_LARGE_COST: float = 1e12

_SUPPORTED_EPHEMERIS_FRAMES: frozenset[str] = frozenset(
    {
        "topocentric_icrs",
        "topocentric_gcrs",
        "topocentric_j2000",
        "icrs",
        "j2000",
        "altaz",
        "azel",
        "topocentric_altaz",
    }
)
_SUPPORTED_ABERRATION_MODES: frozenset[str] = frozenset(
    {"astrometric", "apparent", "geometric"}
)
_BUILTIN_EXCEL_DATE_NUMFMTS: frozenset[int] = frozenset(
    {14, 15, 16, 17, 18, 19, 20, 21, 22, 27, 30, 36, 45, 46, 47, 50, 57}
)

_PRIMARY_SLOT_RE = re.compile(
    r"(?P<name>T[ÜU]RKSAT-[^\s\(]+)\s*\((?P<norad>\d+)\s*/\s*(?P<cospar>[^\)]+)\)",
    re.IGNORECASE,
)
_LON_RE = re.compile(
    r"Lon\s*=\s*(?P<lon>[+-]?\d+(?:\.\d+)?)\s*°?\s*(?P<ew>[EW])?(?:\s*\(±\s*(?P<tol>\d+(?:\.\d+)?)°?\))?",
    re.IGNORECASE,
)
_CELL_REF_RE = re.compile(r"^([A-Z]+)(\d+)$")


# ---------------------------------------------------------------------------
# Public data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ObserverLocation:
    """Resolved topocentric observer geodetic location."""

    lat_deg: float
    lon_deg: float
    elevation_m: float
    source: str  # "fits_header", "mixed", or "config_default"

    def to_earth_location(self) -> EarthLocation:
        return EarthLocation(
            lat=self.lat_deg * u.deg,
            lon=self.lon_deg * u.deg,
            height=self.elevation_m * u.m,
        )


@dataclass(frozen=True)
class EphemerisSeries:
    """Sorted celestial unit-vector ephemeris for a single catalog object."""

    object_name: str
    jd_utc: np.ndarray  # shape (N,), strictly ascending UTC JD
    unit_vecs: np.ndarray  # shape (N, 3), unit vectors in ICRS/GCRS
    norad_id: str | None = None
    coord_frame: str = "icrs"
    # Optional Cartesian ECEF (ITRS) samples (km, km/s); when present, ``unit_vecs`` is
    # only a placeholder and predictions use light-time-corrected ITRS->GCRS transforms.
    ecef_pos_km: np.ndarray | None = None
    ecef_vel_kms: np.ndarray | None = None
    station_name: str | None = None
    _interp_cache: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def is_ecef(self) -> bool:
        return self.ecef_pos_km is not None

    @property
    def t_min_jd(self) -> float:
        return float(self.jd_utc[0])

    @property
    def t_max_jd(self) -> float:
        return float(self.jd_utc[-1])


@dataclass(frozen=True)
class PrimaryGeoSlot:
    """Nominal GEO station-keeping slot extracted from ``Configuration`` sheet."""

    name: str
    norad_id: str | None
    cospar_id: str | None
    longitude_deg: float  # East-positive [-180, 180]
    box_tol_deg: float | None = None


@dataclass(frozen=True)
class ConjunctionEvent:
    """Single close-approach event extracted from ``Final_Results_SP`` or ``Final_Results_TLE``."""

    source_sheet: str  # "SP" or "TLE"
    primary_name: str
    secondary_name: str
    norad_id: str | None
    cospar_id: str | None
    epoch_jd_utc: float | None
    min_distance_km: float | None
    tca_jd_utc: float
    radial_km: float
    in_track_km: float
    cross_track_km: float
    ric_distance_mismatch: bool = False


@dataclass(frozen=True)
class LoadedCatalog:
    """Unified container returned by ``load_catalog``."""

    path: Path
    mode: str  # "ephemeris" or "conjunction_workbook"
    ephemerides: tuple[EphemerisSeries, ...] = ()
    primary_slots: tuple[PrimaryGeoSlot, ...] = ()
    conjunction_events: tuple[ConjunctionEvent, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class TrackPrediction:
    """Per-track predicted catalog positions aligned with observation epochs."""

    track_id: str
    object_name: str
    norad_id: str | None
    match_mode: str
    predicted_radec_deg: tuple[tuple[float, float] | None, ...]
    o_c_ra_arcsec: tuple[float | None, ...]
    o_c_dec_arcsec: tuple[float | None, ...]
    o_c_sep_arcsec: tuple[float | None, ...]
    o_c_rms_arcsec: float | None
    match_quality: str | None = None
    quality_flags: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Observer resolution
# ---------------------------------------------------------------------------


def resolve_observer_location(
    metadata: FitsMetadata | Sequence[FitsMetadata] | None = None,
    observer_cfg: ObserverConfig | None = None,
) -> ObserverLocation:
    """Resolve topocentric observer location from FITS header(s) with config fallbacks."""
    cfg = observer_cfg or ObserverConfig()
    metas: list[FitsMetadata] = []
    if isinstance(metadata, FitsMetadata):
        metas = [metadata]
    elif metadata is not None:
        metas = list(metadata)

    lat_deg: float | None = None
    lon_deg: float | None = None
    elev_m: float | None = None
    for m in metas:
        if lat_deg is None and m.site_lat is not None:
            lat_deg = parse_site_angle_deg(m.site_lat, is_lat=True)
        if lon_deg is None and m.site_lon is not None:
            lon_deg = parse_site_angle_deg(m.site_lon, is_lat=False)
        if elev_m is None and m.site_elevation_m is not None:
            elev_m = float(m.site_elevation_m)

    from_header_count = sum(v is not None for v in (lat_deg, lon_deg, elev_m))
    if from_header_count == 3:
        source = "fits_header"
    elif from_header_count > 0:
        source = "mixed"
    else:
        source = "config_default"

    return ObserverLocation(
        lat_deg=lat_deg if lat_deg is not None else float(cfg.default_lat_deg),
        lon_deg=lon_deg if lon_deg is not None else float(cfg.default_lon_deg),
        elevation_m=elev_m if elev_m is not None else float(cfg.default_elevation_m),
        source=source,
    )


# ---------------------------------------------------------------------------
# XLSX reader (openpyxl with pure-stdlib XML fallback)
# ---------------------------------------------------------------------------


def _col_letters_to_index(letters: str) -> int:
    idx = 0
    for ch in letters.upper():
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _is_excel_date_format_code(fmt_code: str) -> bool:
    cleaned = re.sub(r'"[^"]*"', "", fmt_code)
    cleaned = re.sub(r"\[[^\]]*\]", "", cleaned)
    cleaned = re.sub(r"\\.", "", cleaned).lower()
    return any(tok in cleaned for tok in ("y", "d", "h", "s"))


def _read_xlsx_sheets_stdlib(path: Path) -> dict[str, list[list[Any]]]:
    """Read ``.xlsx`` sheets via zipfile + ElementTree (handles sparse cells, inlineStr & date styles)."""
    ns_main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    ns_rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    m_tag = lambda name: f"{{{ns_main}}}{name}"

    sheets: dict[str, list[list[Any]]] = {}
    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in names:
            ss_root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in ss_root.findall(f".//{m_tag('si')}"):
                shared_strings.append(
                    "".join(t.text or "" for t in si.findall(f".//{m_tag('t')}"))
                )

        date_xf_indices: set[int] = set()
        if "xl/styles.xml" in names:
            st_root = ET.fromstring(zf.read("xl/styles.xml"))
            custom_fmts: dict[int, str] = {}
            for nf in st_root.findall(f".//{m_tag('numFmts')}/{m_tag('numFmt')}"):
                try:
                    custom_fmts[int(nf.attrib["numFmtId"])] = nf.attrib.get("formatCode", "")
                except (KeyError, ValueError):
                    continue
            for xf_idx, xf in enumerate(
                st_root.findall(f".//{m_tag('cellXfs')}/{m_tag('xf')}")
            ):
                try:
                    nf_id = int(xf.attrib.get("numFmtId", "0"))
                except ValueError:
                    continue
                if nf_id in _BUILTIN_EXCEL_DATE_NUMFMTS or (
                    nf_id in custom_fmts and _is_excel_date_format_code(custom_fmts[nf_id])
                ):
                    date_xf_indices.add(xf_idx)

        wb_root = ET.fromstring(zf.read("xl/workbook.xml"))
        rels_root = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rels = {
            rel.attrib["Id"]: rel.attrib["Target"]
            for rel in rels_root
            if "Id" in rel.attrib and "Target" in rel.attrib
        }

        for sheet_el in wb_root.findall(f".//{m_tag('sheet')}"):
            s_name = sheet_el.attrib["name"]
            r_id = sheet_el.attrib[f"{{{ns_rel}}}id"]
            target = rels[r_id].lstrip("/")
            if not target.startswith("xl/"):
                target = "xl/" + target
            if target not in names:
                sheets[s_name] = []
                continue
            s_root = ET.fromstring(zf.read(target))
            rows_out: list[list[Any]] = []
            for row_el in s_root.findall(f".//{m_tag('sheetData')}/{m_tag('row')}"):
                row_map: dict[int, Any] = {}
                max_col = -1
                for c_el in row_el.findall(m_tag("c")):
                    ref = c_el.attrib.get("r", "")
                    m_ref = _CELL_REF_RE.match(ref)
                    col_idx = _col_letters_to_index(m_ref.group(1)) if m_ref else (max_col + 1)
                    c_type = c_el.attrib.get("t", "")
                    style_attr = c_el.attrib.get("s")
                    style_idx = int(style_attr) if (style_attr and style_attr.isdigit()) else -1
                    v_el = c_el.find(m_tag("v"))
                    is_el = c_el.find(m_tag("is"))
                    val: Any = None
                    if c_type == "s" and v_el is not None and v_el.text is not None:
                        val = shared_strings[int(v_el.text)]
                    elif c_type == "inlineStr" and is_el is not None:
                        val = "".join(t.text or "" for t in is_el.findall(f".//{m_tag('t')}"))
                    elif c_type == "b" and v_el is not None and v_el.text is not None:
                        val = v_el.text == "1"
                    elif c_type == "str" and v_el is not None:
                        val = v_el.text or ""
                    elif v_el is not None and v_el.text is not None:
                        raw_txt = v_el.text.strip()
                        try:
                            f_num = float(raw_txt)
                            if style_idx in date_xf_indices and math.isfinite(f_num) and f_num > 0.0:
                                val = datetime(1899, 12, 30) + timedelta(days=f_num)
                            else:
                                val = f_num
                        except ValueError:
                            val = raw_txt
                    if val is not None:
                        row_map[col_idx] = val
                        if col_idx > max_col:
                            max_col = col_idx
                if max_col >= 0:
                    rows_out.append([row_map.get(i) for i in range(max_col + 1)])
                else:
                    rows_out.append([])
            sheets[s_name] = rows_out
    return sheets


def read_xlsx_sheets(
    path: str | Path,
    *,
    force_stdlib: bool = False,
) -> dict[str, list[list[Any]]]:
    """Read all worksheets of an ``.xlsx`` workbook into row/column lists.

    Uses ``openpyxl`` when installed (unless ``force_stdlib=True``) and falls back
    seamlessly to a pure-stdlib zipfile/XML reader.
    """
    fpath = Path(path).expanduser().resolve()
    if not fpath.is_file():
        raise FileNotFoundError(f"Workbook not found: {fpath}")

    if not force_stdlib:
        try:
            import openpyxl

            wb = openpyxl.load_workbook(fpath, data_only=True, read_only=True)
            try:
                out: dict[str, list[list[Any]]] = {}
                for name in wb.sheetnames:
                    ws = wb[name]
                    rows: list[list[Any]] = []
                    for row in ws.iter_rows(values_only=True):
                        rows.append(list(row))
                    out[name] = rows
                return out
            finally:
                wb.close()
        except ImportError:
            pass

    return _read_xlsx_sheets_stdlib(fpath)


# ---------------------------------------------------------------------------
# Timestamp & numeric parsing helpers
# ---------------------------------------------------------------------------


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    text = str(value).strip().replace(",", ".")
    if not text:
        return None
    try:
        fval = float(text)
        return fval if math.isfinite(fval) else None
    except ValueError:
        return None


_DOTTED_TIME_RE = re.compile(
    r"^\s*(?P<d>\d{1,2})\.\s*(?P<mo>\d{1,2})\.\s*(?P<y>\d{4})\s+"
    r"(?P<h>\d{1,2})\.\s*(?P<mi>\d{1,2})\.\s*(?P<s>\d{1,2}(?:\.\d*)?)\s*$"
)


def _dotted_time_to_iso(text: str) -> str | None:
    """Convert fixed-width ``D. M.YYYY H.M.S[.fff]`` text to an ISO-8601 string."""
    m = _DOTTED_TIME_RE.match(text)
    if m is None:
        return None
    sec = m.group("s")
    sec_int, _, frac = sec.partition(".")
    iso = (
        f"{int(m.group('y')):04d}-{int(m.group('mo')):02d}-{int(m.group('d')):02d}"
        f"T{int(m.group('h')):02d}:{int(m.group('mi')):02d}:{int(sec_int):02d}"
    )
    return iso + ("." + frac if frac else "")


def _parse_timestamp_to_jd_utc(
    value: Any,
    *,
    is_mjd: bool = False,
    timesys: str = "UTC",
    time_offset_s: float = 0.0,
    warnings_out: list[str] | None = None,
) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, datetime):
        try:
            t = timesys_to_astropy_time(value, timesys)
            return float((t + time_offset_s * u.s).utc.jd)
        except Exception:
            return None

    num = _parse_float(value)
    if num is not None:
        if is_mjd:
            if not (0.0 < num < 200000.0):
                return None
            jd_val = num + 2400000.5
        elif 2000000.0 <= num <= 3000000.0:
            jd_val = num
        elif 40000.0 <= num <= 90000.0:
            if warnings_out is not None:
                warnings_out.append(
                    f"Ambiguous numeric timestamp {num!r} in [40000, 90000] without an MJD "
                    "column header; skipping row instead of assuming Excel serial date."
                )
            return None
        else:
            return None
        t = jd_to_astropy_time(jd_val, timesys)
        return float((t + time_offset_s * u.s).utc.jd)

    text = str(value).strip()
    if not text:
        return None

    dotted_iso = _dotted_time_to_iso(text)
    if dotted_iso is not None:
        try:
            t = timesys_to_astropy_time(dotted_iso, timesys)
            return float((t + time_offset_s * u.s).utc.jd)
        except Exception:
            return None

    # Handle European DD.MM.YYYY HH:MM:SS(.fff) seen in TKS_Conj_*.xlsx
    for fmt in (
        "%d.%m.%Y %H:%M:%S.%f",
        "%d.%m.%Y %H:%M:%S",
        "%d.%m.%Y %H:%M",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
    ):
        try:
            dt = datetime.strptime(text, fmt)
            t = timesys_to_astropy_time(dt.isoformat(), timesys)
            return float((t + time_offset_s * u.s).utc.jd)
        except ValueError:
            continue

    try:
        t = timesys_to_astropy_time(text, timesys)
        return float((t + time_offset_s * u.s).utc.jd)
    except Exception:
        return None


_TURKISH_ASCII_TRANS = str.maketrans(
    {
        "İ": "I",
        "I": "I",
        "ı": "i",
        "Ğ": "G",
        "ğ": "g",
        "Ü": "U",
        "ü": "u",
        "Ş": "S",
        "ş": "s",
        "Ö": "O",
        "ö": "o",
        "Ç": "C",
        "ç": "c",
    }
)


def _normalize_sat_name(raw: Any) -> str:
    """Normalize satellite names across Turkish/ASCII letters, case, hyphens, and whitespace."""
    if raw is None:
        return ""
    text = str(raw).strip().translate(_TURKISH_ASCII_TRANS)
    text = "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )
    return re.sub(r"[\s\-_]+", "", text.upper())


def _normalize_col_name(raw: Any) -> str:
    if raw is None:
        return ""
    text = str(raw).strip().translate(_TURKISH_ASCII_TRANS)
    text = "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    ).lower()
    # Normalize optional spacing before unit brackets/parentheses (e.g. "Min Distance[km]" -> "min distance [km]")
    text = re.sub(r"\s*([\[\(])", r" \1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _find_header_column(
    headers: Sequence[str],
    candidates: Sequence[str],
    *,
    exclude_indices: set[int] | None = None,
    word_boundary: bool = False,
) -> int | None:
    excluded = exclude_indices or set()
    norm_headers = [_normalize_col_name(h) for h in headers]
    for cand in candidates:
        nc = _normalize_col_name(cand)
        for idx, nh in enumerate(norm_headers):
            if idx not in excluded and nh == nc:
                return idx
    for cand in candidates:
        nc = _normalize_col_name(cand)
        if not nc:
            continue
        pat = re.compile(rf"(?<![a-z0-9]){re.escape(nc)}(?![a-z0-9])") if word_boundary else None
        for idx, nh in enumerate(norm_headers):
            if idx in excluded:
                continue
            if pat is not None:
                if pat.search(nh):
                    return idx
            elif nc in nh:
                return idx
    return None


def _coerce_default_primary_geo_slots(
    raw_slots: (
        Sequence[PrimaryGeoSlot | DefaultGeoSlotConfig | Mapping[str, Any]]
        | Mapping[str, Any]
        | None
    ),
) -> list[PrimaryGeoSlot]:
    """Convert configured fallback GEO slot definitions into ``PrimaryGeoSlot`` objects."""
    if raw_slots is None:
        raw_slots = DEFAULT_PRIMARY_GEO_SLOTS
    slots: list[PrimaryGeoSlot] = []
    if isinstance(raw_slots, Mapping):
        for sat_name, spec in raw_slots.items():
            name_str = str(sat_name).strip()
            if not name_str:
                continue
            if isinstance(spec, Mapping):
                lon_val = _parse_float(spec.get("longitude_deg"))
                if lon_val is None:
                    continue
                tol_val = _parse_float(spec.get("box_tol_deg", 0.1))
                slots.append(
                    PrimaryGeoSlot(
                        name=name_str,
                        norad_id=None,
                        cospar_id=None,
                        longitude_deg=lon_val,
                        box_tol_deg=tol_val,
                    )
                )
            else:
                lon_val = _parse_float(spec)
                if lon_val is not None:
                    slots.append(
                        PrimaryGeoSlot(
                            name=name_str,
                            norad_id=None,
                            cospar_id=None,
                            longitude_deg=lon_val,
                            box_tol_deg=0.1,
                        )
                    )
        return slots

    for item in raw_slots:
        if isinstance(item, PrimaryGeoSlot):
            slots.append(item)
        elif isinstance(item, DefaultGeoSlotConfig):
            slots.append(
                PrimaryGeoSlot(
                    name=item.name,
                    norad_id=None,
                    cospar_id=None,
                    longitude_deg=float(item.longitude_deg),
                    box_tol_deg=(
                        float(item.box_tol_deg) if item.box_tol_deg is not None else None
                    ),
                )
            )
        elif isinstance(item, Mapping):
            name_str = str(item.get("name", "")).strip()
            lon_val = _parse_float(item.get("longitude_deg"))
            if name_str and lon_val is not None:
                tol_val = _parse_float(item.get("box_tol_deg", 0.1))
                slots.append(
                    PrimaryGeoSlot(
                        name=name_str,
                        norad_id=None,
                        cospar_id=None,
                        longitude_deg=lon_val,
                        box_tol_deg=tol_val,
                    )
                )
    return slots


def _detect_conjunction_workbook(sheets: dict[str, list[list[Any]]]) -> bool:
    names_lower = {k.strip().lower() for k in sheets}
    if "final_results_sp" in names_lower or "final_results_tle" in names_lower:
        return True
    if "configuration" in names_lower:
        for name, rows in sheets.items():
            if name.strip().lower() == "configuration":
                joined = " ".join(str(c) for row in rows for c in row if c is not None)
                if "lon=" in joined.lower() and ("turksat" in joined.lower() or "türksat" in joined.lower()):
                    return True
    return False


# ---------------------------------------------------------------------------
# Mode 2 parser: TKS_Conj_*.xlsx
# ---------------------------------------------------------------------------


def _parse_conjunction_sheets(
    path: Path,
    sheets: dict[str, list[list[Any]]],
    *,
    default_primary_geo_slots: (
        Sequence[PrimaryGeoSlot | DefaultGeoSlotConfig | Mapping[str, Any]]
        | Mapping[str, Any]
        | None
    ) = None,
) -> LoadedCatalog:
    warnings_list: list[str] = []
    primary_slots: list[PrimaryGeoSlot] = []
    events: list[ConjunctionEvent] = []

    sheet_by_lower = {k.strip().lower(): (k, v) for k, v in sheets.items()}

    if "configuration" in sheet_by_lower:
        _, cfg_rows = sheet_by_lower["configuration"]
        for row in cfg_rows:
            if len(row) < 2:
                continue
            a_val = str(row[0] or "").strip()
            b_val = str(row[1] or "").strip()
            pm = _PRIMARY_SLOT_RE.search(a_val)
            lm = _LON_RE.search(b_val)
            if pm and lm:
                lon_val = float(lm.group("lon"))
                ew = (lm.group("ew") or "E").upper()
                if ew == "W":
                    lon_val = -lon_val
                tol_val = float(lm.group("tol")) if lm.group("tol") else None
                primary_slots.append(
                    PrimaryGeoSlot(
                        name=pm.group("name"),
                        norad_id=pm.group("norad"),
                        cospar_id=pm.group("cospar").strip(),
                        longitude_deg=lon_val,
                        box_tol_deg=tol_val,
                    )
                )

    def _parse_event_sheet(key: str, source_label: str) -> None:
        if key not in sheet_by_lower:
            return
        _, rows = sheet_by_lower[key]
        header_idx: int | None = None
        for r_i, row in enumerate(rows[:10]):
            norm_row = [_normalize_col_name(c) for c in row]
            if any("tks" == c for c in norm_row) and any("tca" in c for c in norm_row):
                header_idx = r_i
                break
        if header_idx is None:
            warnings_list.append(f"Could not locate header row in sheet {key!r}.")
            return
        headers = [str(c or "") for c in rows[header_idx]]
        c_tks = _find_header_column(headers, ("tks",))
        c_sec = _find_header_column(headers, ("sec.obj.", "sec obj", "secondary"))
        c_norad = _find_header_column(headers, ("norad id", "norad"))
        c_cospar = _find_header_column(headers, ("cospar id", "cospar"))
        c_epoch = _find_header_column(
            headers, ("sp epoch (utc)", "tle epoch (utc)", "epoch (utc)", "epoch")
        )
        c_min_d = _find_header_column(
            headers, ("min distance [km]", "min distance[km]", "min distance")
        )
        c_tca = _find_header_column(headers, ("tca (utc)", "tca"))
        c_rad = _find_header_column(headers, ("radial [km]", "radial"))
        c_in = _find_header_column(headers, ("in track [km]", "in-track", "intrack"))
        c_cross = _find_header_column(headers, ("cross track [km]", "cross-track", "crosstrack"))

        if None in (c_tks, c_sec, c_tca, c_rad, c_in, c_cross):
            warnings_list.append(
                f"Sheet {key!r} is missing required columns (TKS, Sec.Obj., TCA, RIC)."
            )
            return

        for row in rows[header_idx + 1 :]:
            if len(row) <= max(c_tks, c_sec, c_tca, c_rad, c_in, c_cross):  # type: ignore[arg-type]
                continue
            tks_name = str(row[c_tks] or "").strip()  # type: ignore[index]
            sec_name = str(row[c_sec] or "").strip()  # type: ignore[index]
            if not tks_name or not sec_name:
                continue
            tca_jd = _parse_timestamp_to_jd_utc(row[c_tca], timesys="UTC")  # type: ignore[index]
            rad_km = _parse_float(row[c_rad])  # type: ignore[index]
            in_km = _parse_float(row[c_in])  # type: ignore[index]
            cross_km = _parse_float(row[c_cross])  # type: ignore[index]
            if tca_jd is None or rad_km is None or in_km is None or cross_km is None:
                continue
            norad_val = (
                str(int(round(float(row[c_norad]))))
                if (c_norad is not None and c_norad < len(row) and _parse_float(row[c_norad]) is not None)
                else (str(row[c_norad]).strip() if (c_norad is not None and c_norad < len(row) and row[c_norad]) else None)
            )
            cospar_val = (
                str(row[c_cospar]).strip()
                if (c_cospar is not None and c_cospar < len(row) and row[c_cospar])
                else None
            )
            epoch_jd = (
                _parse_timestamp_to_jd_utc(row[c_epoch], timesys="UTC")
                if (c_epoch is not None and c_epoch < len(row))
                else None
            )
            min_d = (
                _parse_float(row[c_min_d])
                if (c_min_d is not None and c_min_d < len(row))
                else None
            )
            ric_norm = math.sqrt(rad_km * rad_km + in_km * in_km + cross_km * cross_km)
            ric_mismatch = False
            if min_d is not None:
                abs_diff = abs(ric_norm - min_d)
                rel_diff = abs_diff / max(abs(min_d), 1e-6)
                if min_d < 0.0 or (abs_diff > 0.05 and rel_diff > 0.02):
                    ric_mismatch = True
                    warnings_list.append(
                        f"RIC norm ({ric_norm:.4f} km) differs from Min Distance "
                        f"({min_d:.4f} km) for {sec_name} vs {tks_name} ({source_label}); "
                        "verify RIC frame/units."
                    )
            events.append(
                ConjunctionEvent(
                    source_sheet=source_label,
                    primary_name=tks_name,
                    secondary_name=sec_name,
                    norad_id=norad_val,
                    cospar_id=cospar_val,
                    epoch_jd_utc=epoch_jd,
                    min_distance_km=min_d,
                    tca_jd_utc=tca_jd,
                    radial_km=rad_km,
                    in_track_km=in_km,
                    cross_track_km=cross_km,
                    ric_distance_mismatch=ric_mismatch,
                )
            )

    _parse_event_sheet("final_results_sp", "SP")
    _parse_event_sheet("final_results_tle", "TLE")

    if not primary_slots and events:
        fallback_slots = _coerce_default_primary_geo_slots(default_primary_geo_slots)
        if fallback_slots:
            primary_slots.extend(fallback_slots)
            warnings_list.append(
                "Conjunction workbook contains events without a Configuration primary GEO slot "
                f"table (e.g. legacy Configuration_SP/Configuration_TLE format); activating "
                f"{len(fallback_slots)} fallback default_primary_geo_slots."
            )

    return LoadedCatalog(
        path=path,
        mode="conjunction_workbook",
        primary_slots=tuple(primary_slots),
        conjunction_events=tuple(events),
        warnings=tuple(dict.fromkeys(warnings_list)),
    )


# ---------------------------------------------------------------------------
# Mode 1 parser: Ephemeris / reference RA-Dec or Az-El tables
# ---------------------------------------------------------------------------


def _validate_ephemeris_frame_and_aberration(
    catalog_frame: str,
    catalog_aberration_mode: str = "astrometric",
) -> tuple[str, str]:
    frame_norm = re.sub(r"[\s\-]+", "_", (catalog_frame or "").strip().lower())
    if frame_norm not in _SUPPORTED_EPHEMERIS_FRAMES:
        raise ValueError(
            f"Unsupported catalog_frame={catalog_frame!r}: Mode 1 ephemeris matching "
            "requires topocentric ICRS/J2000 (or topocentric AltAz) coordinates; "
            "geocentric, TEME, or Earth-fixed frames introduce large parallax/precession errors."
        )
    aberr_norm = (catalog_aberration_mode or "").strip().lower()
    if aberr_norm not in _SUPPORTED_ABERRATION_MODES:
        raise ValueError(
            f"Unsupported catalog_aberration_mode={catalog_aberration_mode!r}: "
            "expected 'astrometric', 'apparent', or 'geometric'."
        )
    return frame_norm, aberr_norm


def _apply_relativistic_aberration(u_vec: np.ndarray, beta_vec: np.ndarray) -> np.ndarray:
    """Apply exact special-relativistic aberration shift ``beta_vec = v / c`` to unit vector ``u_vec``."""
    u_norm = u_vec / max(float(np.linalg.norm(u_vec)), 1e-15)
    b2 = float(np.dot(beta_vec, beta_vec))
    if b2 <= 1e-30:
        return u_norm
    gamma_inv = math.sqrt(max(0.0, 1.0 - b2))
    bu = float(np.dot(beta_vec, u_norm))
    u_shifted = (
        gamma_inv * u_norm
        + beta_vec
        + ((1.0 - gamma_inv) * bu / b2) * beta_vec
    ) / (1.0 + bu)
    return u_shifted / max(float(np.linalg.norm(u_shifted)), 1e-15)


def _ephemeris_unit_vec_to_astrometric_icrs(
    u_in: np.ndarray,
    jd_utc: float,
    aberration_mode: str,
    observer_location: ObserverLocation | None,
) -> np.ndarray:
    """Convert an ephemeris topocentric direction into WCS star-catalog astrometric ICRS."""
    if aberration_mode == "astrometric":
        return u_in
    obstime = Time(jd_utc, format="jd", scale="utc")
    _, earth_vel = get_body_barycentric_posvel("earth", obstime)
    v_earth_kms = earth_vel.xyz.to_value(u.km / u.s)
    if aberration_mode == "geometric":
        return _apply_relativistic_aberration(u_in, -v_earth_kms / _C_KM_PER_S)
    # "apparent": remove both annual and diurnal stellar aberration
    obs_loc = observer_location or resolve_observer_location()
    _, obs_vel = obs_loc.to_earth_location().get_gcrs_posvel(obstime)
    v_tot_kms = v_earth_kms + obs_vel.xyz.to_value(u.km / u.s)
    return _apply_relativistic_aberration(u_in, -v_tot_kms / _C_KM_PER_S)


def _parse_ephemeris_rows(
    path: Path,
    rows: list[list[Any]],
    *,
    catalog_timesys: str = "UTC",
    catalog_time_offset_s: float = 0.0,
    catalog_frame: str = "topocentric_icrs",
    catalog_aberration_mode: str = "astrometric",
    observer_location: ObserverLocation | None = None,
) -> LoadedCatalog:
    frame_norm, aberr_norm = _validate_ephemeris_frame_and_aberration(
        catalog_frame, catalog_aberration_mode
    )
    warnings_list: list[str] = []
    if not rows:
        return LoadedCatalog(
            path=path, mode="ephemeris", warnings=("Catalog table is empty.",)
        )

    header_idx: int | None = None
    for idx, row in enumerate(rows[:10]):
        norm = [_normalize_col_name(c) for c in row]
        has_time = any(
            tok in cell
            for cell in norm
            for tok in ("jd_mid", "jd", "mjd", "utc", "date", "epoch", "time")
        )
        has_coord = (
            any("ra" in c for c in norm) and any("dec" in c for c in norm)
        ) or (any("az" in c for c in norm) and any("el" in c or "alt" in c for c in norm))
        if has_time and has_coord:
            header_idx = idx
            break

    if header_idx is None:
        return LoadedCatalog(
            path=path,
            mode="ephemeris",
            warnings=(f"Could not detect time + sky-coordinate headers in {path.name}.",),
        )

    headers = [str(c or "") for c in rows[header_idx]]
    c_obj = _find_header_column(
        headers,
        ("uyduadi", "uydu adi", "object", "matched_object", "satellite", "sat_name", "name", "target"),
    )
    c_norad = _find_header_column(headers, ("norad id", "norad_id", "norad"))
    c_timesys = _find_header_column(headers, ("timesys", "time_scale", "scale"))
    c_frame = _find_header_column(
        headers,
        ("coord_frame", "ref_frame", "reference_frame", "frame"),
        word_boundary=True,
    )
    # Resolve MJD and JD_MID before JD with token boundaries so "jd" never steals "mjd"
    c_mjd = _find_header_column(
        headers,
        ("mjd_mid", "mjd-mid", "mjd_avg", "mjd-avg", "mjd_obs", "mjd-obs", "mjd"),
        word_boundary=True,
    )
    used_time_cols: set[int] = {c for c in (c_mjd,) if c is not None}
    c_jd_mid = _find_header_column(
        headers,
        ("jd_mid", "jd-mid", "jd_avg", "jd-avg"),
        exclude_indices=used_time_cols,
        word_boundary=True,
    )
    if c_jd_mid is not None:
        used_time_cols.add(c_jd_mid)
    c_jd = _find_header_column(
        headers,
        ("jd", "jd_obs", "jd-obs"),
        exclude_indices=used_time_cols,
        word_boundary=True,
    )
    if c_jd is not None:
        used_time_cols.add(c_jd)
    c_time = _find_header_column(
        headers,
        ("utc", "date_obs", "date-obs", "epoch", "time"),
        exclude_indices=used_time_cols,
    )
    c_ra = _find_header_column(headers, ("ra_deg", "ra(derece)", "ra (deg)", "ra"))
    c_dec = _find_header_column(headers, ("dec_deg", "dec(derece)", "dec (deg)", "dec"))
    c_az = _find_header_column(headers, ("az_deg", "az(derece)", "azimuth", "az"))
    c_el = _find_header_column(headers, ("el_deg", "el(derece)", "alt_deg", "elevation", "alt", "el"))

    use_azel = (c_ra is None or c_dec is None) and (c_az is not None and c_el is not None)
    if use_azel and aberr_norm == "geometric":
        azel_geom_warn = (
            "catalog_aberration_mode='geometric' is not supported for Az/El catalogs "
            "(Astropy AltAz->ICRS always treats Az/El as observed/apparent horizontal "
            "coordinates); proceeding with standard AltAz->ICRS conversion."
        )
        warnings_list.append(azel_geom_warn)
        py_warnings.warn(azel_geom_warn, UserWarning, stacklevel=2)
    if (use_azel or aberr_norm == "apparent") and observer_location is None:
        observer_location = resolve_observer_location()
        if use_azel:
            warnings_list.append(
                "Az/El catalog detected without explicit observer_location; using default Ankara/Gölbaşı site."
            )

    earth_loc = observer_location.to_earth_location() if (use_azel and observer_location) else None

    grouped: dict[str, list[tuple[float, np.ndarray, str | None]]] = defaultdict(list)
    for row in rows[header_idx + 1 :]:
        if not row:
            continue
        if c_frame is not None and c_frame < len(row) and row[c_frame] is not None:
            row_frame_txt = str(row[c_frame]).strip()
            if row_frame_txt:
                _validate_ephemeris_frame_and_aberration(row_frame_txt, aberr_norm)

        row_ts = (
            str(row[c_timesys]).strip()
            if (c_timesys is not None and c_timesys < len(row) and row[c_timesys])
            else catalog_timesys
        )
        jd_utc: float | None = None
        if c_jd_mid is not None and c_jd_mid < len(row):
            jd_utc = _parse_timestamp_to_jd_utc(
                row[c_jd_mid],
                timesys=row_ts,
                time_offset_s=catalog_time_offset_s,
                warnings_out=warnings_list,
            )
        if jd_utc is None and c_mjd is not None and c_mjd < len(row):
            jd_utc = _parse_timestamp_to_jd_utc(
                row[c_mjd],
                is_mjd=True,
                timesys=row_ts,
                time_offset_s=catalog_time_offset_s,
                warnings_out=warnings_list,
            )
        if jd_utc is None and c_jd is not None and c_jd < len(row):
            jd_utc = _parse_timestamp_to_jd_utc(
                row[c_jd],
                timesys=row_ts,
                time_offset_s=catalog_time_offset_s,
                warnings_out=warnings_list,
            )
        if jd_utc is None and c_time is not None and c_time < len(row):
            jd_utc = _parse_timestamp_to_jd_utc(
                row[c_time],
                timesys=row_ts,
                time_offset_s=catalog_time_offset_s,
                warnings_out=warnings_list,
            )
        if jd_utc is None:
            continue

        u_sky: np.ndarray | None = None
        if not use_azel:
            if c_ra is None or c_dec is None or max(c_ra, c_dec) >= len(row):
                continue
            ra_deg = _parse_float(row[c_ra])
            dec_deg = _parse_float(row[c_dec])
            if ra_deg is not None and dec_deg is not None:
                u_raw = radec_to_unit_vec(ra_deg, dec_deg)
                u_sky = _ephemeris_unit_vec_to_astrometric_icrs(
                    u_raw, jd_utc, aberr_norm, observer_location
                )
        else:
            if max(c_az, c_el) >= len(row) or earth_loc is None:  # type: ignore[arg-type]
                continue
            az_v = _parse_float(row[c_az])  # type: ignore[index]
            el_v = _parse_float(row[c_el])  # type: ignore[index]
            if az_v is not None and el_v is not None:
                obstime = Time(jd_utc, format="jd", scale="utc")
                aa = SkyCoord(
                    az=az_v * u.deg,
                    alt=el_v * u.deg,
                    frame=AltAz(obstime=obstime, location=earth_loc),
                ).icrs
                u_sky = radec_to_unit_vec(float(aa.ra.deg) % 360.0, float(aa.dec.deg))

        if u_sky is None:
            continue
        obj_name = (
            str(row[c_obj]).strip()
            if (c_obj is not None and c_obj < len(row) and row[c_obj] is not None and str(row[c_obj]).strip())
            else path.stem
        )
        norad_val = (
            str(row[c_norad]).strip()
            if (c_norad is not None and c_norad < len(row) and row[c_norad] is not None and str(row[c_norad]).strip())
            else None
        )
        grouped[obj_name].append((jd_utc, u_sky, norad_val))

    ephemerides: list[EphemerisSeries] = []
    for obj_name in sorted(grouped.keys()):
        samples = sorted(grouped[obj_name], key=lambda item: item[0])
        # Deduplicate identical timestamps by averaging unit vectors
        dedup_t: list[float] = []
        dedup_u: list[np.ndarray] = []
        norad_id: str | None = None
        for t_val, u_vec, nid in samples:
            if norad_id is None and nid is not None:
                norad_id = nid
            if dedup_t and abs(t_val - dedup_t[-1]) < 1e-10:
                merged = dedup_u[-1] + u_vec
                norm = float(np.linalg.norm(merged))
                dedup_u[-1] = merged / norm if norm > 0.0 else u_vec
            else:
                dedup_t.append(t_val)
                dedup_u.append(u_vec)
        ephemerides.append(
            EphemerisSeries(
                object_name=obj_name,
                jd_utc=np.array(dedup_t, dtype=np.float64),
                unit_vecs=np.vstack(dedup_u),
                norad_id=norad_id,
                coord_frame=frame_norm,
            )
        )

    return LoadedCatalog(
        path=path,
        mode="ephemeris",
        ephemerides=tuple(ephemerides),
        warnings=tuple(dict.fromkeys(warnings_list)),
    )


_ECEF_COL_RE = re.compile(
    r"\b(?P<name>[XYZ]|V[XYZ])\s*\(\s*(?P<unit>k?m(?:\s*/\s*s)?)\s*\)", re.IGNORECASE
)
_ECEF_LEAD_TIME_RE = re.compile(
    r"^\s*(?:"
    r"\d{1,2}\.\s*\d{1,2}\.\s*\d{4}\s+\d{1,2}\.\s*\d{1,2}\.\s*\d{1,2}(?:\.\d*)?"
    r"|\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d*)?)?)?Z?"
    r"|\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d*)?"
    r")"
)


def _looks_like_ecef_ephemeris(text: str) -> bool:
    for ln in text.splitlines()[:60]:
        if re.search(r"\btime\b", ln, re.IGNORECASE):
            names = {m.group("name").upper() for m in _ECEF_COL_RE.finditer(ln)}
            if {"X", "Y", "Z"} <= names:
                return True
    return False


def _parse_ecef_ephemeris_text(
    path: Path,
    text: str,
    *,
    catalog_timesys: str = "UTC",
    catalog_time_offset_s: float = 0.0,
) -> LoadedCatalog:
    """Parse a Cartesian ECEF (ITRS) ephemeris text file (``TIME X Y Z [Vx Vy Vz]``)."""
    warnings_list: list[str] = []
    station: str | None = None
    sat_name: str | None = None
    columns: list[tuple[str, str]] | None = None
    times: list[float] = []
    rows_num: list[list[float]] = []
    for raw in text.splitlines():
        line = raw.strip().lstrip("#").strip()
        if not line:
            continue
        if columns is None:
            m_st = re.match(r"STATION\s*NAME\s*:\s*(.*)$", line, re.IGNORECASE)
            if m_st:
                station = m_st.group(1).strip() or None
                continue
            m_sat = re.match(r"SATELLITE\s*:\s*(.*)$", line, re.IGNORECASE)
            if m_sat:
                sat_name = m_sat.group(1).strip() or None
                continue
            if re.search(r"\btime\b", line, re.IGNORECASE):
                cols = [
                    (m.group("name").upper(), re.sub(r"\s+", "", m.group("unit").lower()))
                    for m in _ECEF_COL_RE.finditer(line)
                ]
                if {"X", "Y", "Z"} <= {c[0] for c in cols}:
                    columns = cols
            continue
        if raw.lstrip().startswith("#"):
            continue
        m_t = _ECEF_LEAD_TIME_RE.match(raw)
        if m_t is None:
            continue
        t_txt = m_t.group(0).strip()
        jd = _parse_timestamp_to_jd_utc(
            t_txt,
            timesys=catalog_timesys,
            time_offset_s=catalog_time_offset_s,
            warnings_out=warnings_list,
        )
        if jd is None:
            continue
        vals = [_parse_float(tok) for tok in re.split(r"[\s,;]+", raw[m_t.end():].strip()) if tok]
        if len(vals) < len(columns) or any(v is None for v in vals[: len(columns)]):
            continue
        times.append(jd)
        rows_num.append([float(v) for v in vals[: len(columns)]])  # type: ignore[arg-type]

    if columns is None or not times:
        return LoadedCatalog(
            path=path,
            mode="ephemeris",
            warnings=(f"Could not parse ECEF ephemeris rows in {path.name}.",),
        )

    arr = np.asarray(rows_num, dtype=np.float64)
    idx = {name: i for i, (name, _) in enumerate(columns)}
    unit_of = dict(columns)

    def _pick(names: tuple[str, ...], scale_m: float, scale_km: float) -> np.ndarray:
        out = np.empty((len(arr), 3), dtype=np.float64)
        for k, nm in enumerate(names):
            out[:, k] = arr[:, idx[nm]] * (scale_m if unit_of[nm].startswith("m") and "k" not in unit_of[nm] else scale_km)
        return out

    pos_km = _pick(("X", "Y", "Z"), 1e-3, 1.0)
    vel_kms: np.ndarray | None = None
    if {"VX", "VY", "VZ"} <= set(idx):
        vel_kms = _pick(("VX", "VY", "VZ"), 1e-3, 1.0)

    order = np.argsort(times, kind="stable")
    t_arr = np.asarray(times, dtype=np.float64)[order]
    pos_km = pos_km[order]
    if vel_kms is not None:
        vel_kms = vel_kms[order]
    keep = np.concatenate(([True], np.diff(t_arr) > 1e-10))
    t_arr, pos_km = t_arr[keep], pos_km[keep]
    if vel_kms is not None:
        vel_kms = vel_kms[keep]

    norms = np.linalg.norm(pos_km, axis=1)
    series = EphemerisSeries(
        object_name=sat_name or path.stem,
        jd_utc=t_arr,
        unit_vecs=pos_km / np.maximum(norms, 1e-15)[:, None],  # geocentric placeholder
        coord_frame="icrs",
        ecef_pos_km=pos_km,
        ecef_vel_kms=vel_kms,
        station_name=station,
    )
    return LoadedCatalog(
        path=path,
        mode="ephemeris",
        ephemerides=(series,),
        warnings=tuple(dict.fromkeys(warnings_list)),
    )


def _read_delimited_rows(path: Path) -> list[list[Any]]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    if not lines:
        return []
    first = lines[0]
    if ";" in first:
        delim = ";"
    elif "\t" in first:
        delim = "\t"
    elif "," in first:
        delim = ","
    else:
        return [ln.split() for ln in lines]
    reader = csv.reader(lines, delimiter=delim)
    return [row for row in reader if any(cell.strip() for cell in row)]


def load_catalog(
    path: str | Path,
    *,
    catalog_timesys: str = "UTC",
    catalog_time_offset_s: float = 0.0,
    catalog_frame: str = "topocentric_icrs",
    catalog_aberration_mode: str = "astrometric",
    observer_location: ObserverLocation | None = None,
    force_stdlib_xlsx: bool = False,
    default_primary_geo_slots: (
        Sequence[PrimaryGeoSlot | DefaultGeoSlotConfig | Mapping[str, Any]]
        | Mapping[str, Any]
        | None
    ) = None,
) -> LoadedCatalog:
    """Auto-detect and load either an ephemeris table or a ``TKS_Conj_*.xlsx`` workbook."""
    fpath = Path(path).expanduser().resolve()
    if not fpath.is_file():
        raise FileNotFoundError(f"Catalog file not found: {fpath}")

    suffix = fpath.suffix.lower()
    if suffix in (".xlsx", ".xlsm"):
        sheets = read_xlsx_sheets(fpath, force_stdlib=force_stdlib_xlsx)
        if _detect_conjunction_workbook(sheets):
            return _parse_conjunction_sheets(
                fpath,
                sheets,
                default_primary_geo_slots=default_primary_geo_slots,
            )
        _validate_ephemeris_frame_and_aberration(catalog_frame, catalog_aberration_mode)
        # Try first sheet containing time + coordinate headers
        collected_warnings: list[str] = []
        for rows in sheets.values():
            parsed = _parse_ephemeris_rows(
                fpath,
                rows,
                catalog_timesys=catalog_timesys,
                catalog_time_offset_s=catalog_time_offset_s,
                catalog_frame=catalog_frame,
                catalog_aberration_mode=catalog_aberration_mode,
                observer_location=observer_location,
            )
            if parsed.ephemerides:
                return parsed
            collected_warnings.extend(parsed.warnings)
        return LoadedCatalog(
            path=fpath,
            mode="ephemeris",
            warnings=tuple(
                dict.fromkeys(
                    [
                        *collected_warnings,
                        f"No recognizable ephemeris or conjunction sheets found in {fpath.name}.",
                    ]
                )
            ),
        )

    raw_text = fpath.read_text(encoding="utf-8-sig", errors="replace")
    if _looks_like_ecef_ephemeris(raw_text):
        _validate_ephemeris_frame_and_aberration(catalog_frame, catalog_aberration_mode)
        return _parse_ecef_ephemeris_text(
            fpath,
            raw_text,
            catalog_timesys=catalog_timesys,
            catalog_time_offset_s=catalog_time_offset_s,
        )

    rows = _read_delimited_rows(fpath)
    return _parse_ephemeris_rows(
        fpath,
        rows,
        catalog_timesys=catalog_timesys,
        catalog_time_offset_s=catalog_time_offset_s,
        catalog_frame=catalog_frame,
        catalog_aberration_mode=catalog_aberration_mode,
        observer_location=observer_location,
    )


# ---------------------------------------------------------------------------
# Prediction engines (S^2 ephemeris interpolation & Topocentric ICRS GEO+RIC)
# ---------------------------------------------------------------------------


def _slerp_unit_vec(u0: np.ndarray, u1: np.ndarray, frac: float) -> np.ndarray:
    a = u0 / max(float(np.linalg.norm(u0)), 1e-15)
    b = u1 / max(float(np.linalg.norm(u1)), 1e-15)
    dot = max(-1.0, min(1.0, float(np.dot(a, b))))
    omega = math.acos(dot)
    if omega < 1e-10:
        res = (1.0 - frac) * a + frac * b
        return res / max(float(np.linalg.norm(res)), 1e-15)
    sin_o = math.sin(omega)
    w0 = math.sin((1.0 - frac) * omega) / sin_o
    w1 = math.sin(frac * omega) / sin_o
    res = w0 * a + w1 * b
    return res / max(float(np.linalg.norm(res)), 1e-15)


def interpolate_ephemeris_radec(
    series: EphemerisSeries,
    jd_obs_utc: float,
    *,
    max_extrapolation_s: float = 120.0,
    observer_location: ObserverLocation | None = None,
    aberration_mode: str = "astrometric",
) -> tuple[float, float] | None:
    """Interpolate (or narrowly extrapolate) an ``EphemerisSeries`` on ``S^2`` at ``jd_obs_utc``.

    ECEF series are interpolated in ITRS (cubic Hermite with velocities, else cubic spline)
    and converted with the light-time loop in :func:`ecef_series_to_topocentric_icrs`.
    """
    if series.is_ecef:
        return _interpolate_ecef_radec(
            series,
            jd_obs_utc,
            max_extrapolation_s=max_extrapolation_s,
            observer_location=observer_location,
            aberration_mode=aberration_mode,
        )
    ts = series.jd_utc
    uv = series.unit_vecs
    n = len(ts)
    if n == 0:
        return None
    extrap_days = max(0.0, float(max_extrapolation_s)) / 86400.0
    if jd_obs_utc < ts[0] - extrap_days or jd_obs_utc > ts[-1] + extrap_days:
        return None
    if n == 1:
        return unit_vec_to_radec(uv[0])

    # Exact hit
    pos = int(np.searchsorted(ts, jd_obs_utc))
    if pos < n and abs(ts[pos] - jd_obs_utc) < 1e-11:
        return unit_vec_to_radec(uv[pos])
    if pos > 0 and abs(ts[pos - 1] - jd_obs_utc) < 1e-11:
        return unit_vec_to_radec(uv[pos - 1])

    # Interior cubic spline on S^2 when >= 4 epochs exist
    if n >= 4 and ts[0] <= jd_obs_utc <= ts[-1]:
        # Only spline locally if the bracketing interval is reasonable (<= 1 hour)
        gap_s = (ts[pos] - ts[pos - 1]) * 86400.0
        if gap_s <= 3600.0:
            spline = CubicSpline(ts, uv, axis=0, bc_type="not-a-knot")
            u_est = spline(jd_obs_utc)
            return unit_vec_to_radec(u_est)
        frac = (jd_obs_utc - ts[pos - 1]) / (ts[pos] - ts[pos - 1])
        return unit_vec_to_radec(_slerp_unit_vec(uv[pos - 1], uv[pos], frac))

    # Interior SLERP for 2-3 epochs
    if ts[0] <= jd_obs_utc <= ts[-1]:
        frac = (jd_obs_utc - ts[pos - 1]) / (ts[pos] - ts[pos - 1])
        return unit_vec_to_radec(_slerp_unit_vec(uv[pos - 1], uv[pos], frac))

    # Bounded great-circle constant-rate extrapolation outside [t_min, t_max]
    if jd_obs_utc < ts[0]:
        dt_pair = (ts[1] - ts[0]) * 86400.0
        dt_ext = (jd_obs_utc - ts[0]) * 86400.0
        u0, u1 = uv[0], uv[1]
        frac = dt_ext / dt_pair if dt_pair > 0.0 else 0.0
        return unit_vec_to_radec(_slerp_unit_vec(u0, u1, frac))
    else:
        dt_pair = (ts[-1] - ts[-2]) * 86400.0
        dt_ext = (jd_obs_utc - ts[-1]) * 86400.0
        u0, u1 = uv[-2], uv[-1]
        frac = 1.0 + (dt_ext / dt_pair if dt_pair > 0.0 else 0.0)
        return unit_vec_to_radec(_slerp_unit_vec(u0, u1, frac))


def geo_itrs_to_topocentric_icrs(
    itrs_pos_km: np.ndarray,
    jd_obs_utc: float,
    observer_location: ObserverLocation,
    *,
    include_light_time: bool = True,
    aberration_mode: str = "astrometric",
) -> tuple[float, float]:
    """Transform an Earth-fixed ``ITRS`` satellite position (km) to topocentric ICRS ``(ra, dec)``.

    By default computes the light-time retarded (``t_emit = t_obs - rho / c``) **astrometric**
    ICRS direction (annual stellar aberration removed with ``-v_earth_bary / c`` so predicted
    coordinates match star-catalog WCS plate solutions directly without invoking finite-distance
    ``GCRS -> ICRS`` barycentric origin shifts).
    """
    aberr_norm = (aberration_mode or "").strip().lower()
    if aberr_norm not in _SUPPORTED_ABERRATION_MODES:
        raise ValueError(
            f"Unsupported aberration_mode={aberration_mode!r}: "
            "expected 'astrometric', 'apparent', or 'geometric'."
        )

    obstime = Time(jd_obs_utc, format="jd", scale="utc")
    cart_itrs = CartesianRepresentation(
        x=float(itrs_pos_km[0]) * u.km,
        y=float(itrs_pos_km[1]) * u.km,
        z=float(itrs_pos_km[2]) * u.km,
    )
    obs_gcrs, obs_vel = observer_location.to_earth_location().get_gcrs_posvel(obstime)
    obs_xyz = obs_gcrs.xyz.to_value(u.km)

    sat_gcrs = (
        ITRS(cart_itrs, obstime=obstime)
        .transform_to(GCRS(obstime=obstime))
        .cartesian.xyz.to_value(u.km)
    )
    if include_light_time:
        tau_s = float(np.linalg.norm(sat_gcrs - obs_xyz)) / _C_KM_PER_S
        for _ in range(2):
            t_emit = obstime - tau_s * u.s
            sat_gcrs = (
                ITRS(cart_itrs, obstime=t_emit)
                .transform_to(GCRS(obstime=t_emit))
                .cartesian.xyz.to_value(u.km)
            )
            tau_s = float(np.linalg.norm(sat_gcrs - obs_xyz)) / _C_KM_PER_S

    topo_vec = sat_gcrs - obs_xyz
    u_geom = topo_vec / max(float(np.linalg.norm(topo_vec)), 1e-15)
    return _geom_dir_to_radec(u_geom, obstime, obs_vel, aberr_norm)


def _geom_dir_to_radec(
    u_geom: np.ndarray,
    obstime: Time,
    obs_vel: Any,
    aberr_norm: str,
) -> tuple[float, float]:
    """Apply the approved aberration mode to a light-time-retarded GCRS unit direction."""
    if aberr_norm == "geometric":
        return unit_vec_to_radec(u_geom)
    if aberr_norm == "apparent":
        v_obs_kms = obs_vel.xyz.to_value(u.km / u.s)
        u_app = _apply_relativistic_aberration(u_geom, v_obs_kms / _C_KM_PER_S)
        return unit_vec_to_radec(u_app)

    # "astrometric": WCS star-catalog frame (light-time retarded BCRS direction)
    _, earth_vel = get_body_barycentric_posvel("earth", obstime)
    v_earth_kms = earth_vel.xyz.to_value(u.km / u.s)
    u_astro = _apply_relativistic_aberration(u_geom, -v_earth_kms / _C_KM_PER_S)
    return unit_vec_to_radec(u_astro)


def _ecef_position_at(series: EphemerisSeries, jd_utc: float) -> np.ndarray:
    """Interpolate ECEF position (km) at ``jd_utc``: cubic Hermite if velocities exist."""
    cache = series._interp_cache
    interp = cache.get("pos")
    t0 = float(series.jd_utc[0])
    if interp is None:
        t_s = (series.jd_utc - t0) * 86400.0
        pos = series.ecef_pos_km
        if len(t_s) == 1:
            interp = lambda _t, p=pos[0]: p  # noqa: E731
        elif series.ecef_vel_kms is not None:
            hs = CubicHermiteSpline(t_s, pos, series.ecef_vel_kms, axis=0)
            interp = hs
        elif len(t_s) >= 3:
            interp = CubicSpline(t_s, pos, axis=0, bc_type="not-a-knot")
        else:
            interp = lambda t, ts=t_s, p=pos: p[0] + (p[1] - p[0]) * (t - ts[0]) / (ts[1] - ts[0])  # noqa: E731
        cache["pos"] = interp
    return np.asarray(interp((jd_utc - t0) * 86400.0), dtype=np.float64)


def ecef_series_to_topocentric_icrs(
    series: EphemerisSeries,
    jd_obs_utc: float,
    observer_location: ObserverLocation,
    *,
    aberration_mode: str = "astrometric",
) -> tuple[float, float]:
    """Topocentric ICRS ``(ra, dec)`` from an ECEF ephemeris using a 2-iteration light-time loop.

    The observer is placed in GCRS at ``t_obs``; the satellite is interpolated in ECEF at
    ``t_emit = t_obs - tau``, rotated ITRS->GCRS with ``obstime=t_emit`` on both frames, and
    ``tau = |r_sat_gcrs(t_emit) - r_obs_gcrs(t_obs)| / c`` is refined. The final direction goes
    through the approved aberration path (``-v_earth_BCRS / c`` for astrometric mode).
    """
    aberr_norm = (aberration_mode or "").strip().lower()
    if aberr_norm not in _SUPPORTED_ABERRATION_MODES:
        raise ValueError(
            f"Unsupported aberration_mode={aberration_mode!r}: "
            "expected 'astrometric', 'apparent', or 'geometric'."
        )
    obstime = Time(jd_obs_utc, format="jd", scale="utc")
    obs_gcrs, obs_vel = observer_location.to_earth_location().get_gcrs_posvel(obstime)
    obs_xyz = obs_gcrs.xyz.to_value(u.km)

    tau_s = 0.0
    sat_gcrs = obs_xyz
    for _ in range(2):
        t_emit = obstime - tau_s * u.s
        jd_emit = float(t_emit.utc.jd)
        p_km = _ecef_position_at(series, jd_emit)
        cart = CartesianRepresentation(
            x=float(p_km[0]) * u.km, y=float(p_km[1]) * u.km, z=float(p_km[2]) * u.km
        )
        sat_gcrs = (
            ITRS(cart, obstime=t_emit)
            .transform_to(GCRS(obstime=t_emit))
            .cartesian.xyz.to_value(u.km)
        )
        tau_s = float(np.linalg.norm(sat_gcrs - obs_xyz)) / _C_KM_PER_S

    topo_vec = sat_gcrs - obs_xyz
    u_geom = topo_vec / max(float(np.linalg.norm(topo_vec)), 1e-15)
    return _geom_dir_to_radec(u_geom, obstime, obs_vel, aberr_norm)


def _interpolate_ecef_radec(
    series: EphemerisSeries,
    jd_obs_utc: float,
    *,
    max_extrapolation_s: float,
    observer_location: ObserverLocation | None,
    aberration_mode: str,
) -> tuple[float, float] | None:
    ts = series.jd_utc
    if len(ts) == 0:
        return None
    # Account for the ~0.13 s light-time when bounding the emission-time window.
    extrap_days = max(0.0, float(max_extrapolation_s)) / 86400.0
    if jd_obs_utc < ts[0] - extrap_days or jd_obs_utc > ts[-1] + extrap_days + 1.0 / 86400.0:
        return None
    loc = observer_location or resolve_observer_location()
    return ecef_series_to_topocentric_icrs(
        series, jd_obs_utc, loc, aberration_mode=aberration_mode
    )


def predict_geo_slot_topocentric_icrs(
    slot: PrimaryGeoSlot,
    jd_obs_utc: float,
    observer_location: ObserverLocation,
    *,
    ric_offset_km: tuple[float, float, float] = (0.0, 0.0, 0.0),
    include_light_time: bool = True,
    aberration_mode: str = "astrometric",
) -> tuple[float, float]:
    """Predict topocentric ICRS ``(ra_deg, dec_deg)`` for a nominal GEO slot (+ optional RIC offset)."""
    lam = math.radians(slot.longitude_deg)
    e_r = np.array([math.cos(lam), math.sin(lam), 0.0], dtype=np.float64)
    # Eastward in-track unit vector and Northward cross-track unit vector
    e_i = np.array([-math.sin(lam), math.cos(lam), 0.0], dtype=np.float64)
    e_c = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dr, di, dc = ric_offset_km
    pos_km = GEO_RADIUS_KM * e_r + dr * e_r + di * e_i + dc * e_c
    return geo_itrs_to_topocentric_icrs(
        pos_km,
        jd_obs_utc,
        observer_location,
        include_light_time=include_light_time,
        aberration_mode=aberration_mode,
    )


def _point_jd_utc(pt: TrackPoint) -> float | None:
    if getattr(pt, "is_synthetic_time", False):
        return None
    if pt.jd_utc is not None:
        return pt.jd_utc
    if pt.jd_mid is not None:
        return float(jd_to_astropy_time(pt.jd_mid, pt.timesys).utc.jd)
    return None


def _compute_residuals(
    track: Track,
    predictions: Sequence[tuple[float, float] | None],
) -> tuple[
    tuple[float | None, ...],
    tuple[float | None, ...],
    tuple[float | None, ...],
    float | None,
]:
    o_c_ra: list[float | None] = []
    o_c_dec: list[float | None] = []
    o_c_sep: list[float | None] = []
    seps_valid: list[float] = []
    for pt, pred in zip(track.points, predictions, strict=True):
        if pred is None or pt.ra_deg is None or pt.dec_deg is None:
            o_c_ra.append(None)
            o_c_dec.append(None)
            o_c_sep.append(None)
        else:
            dra, ddec = tangent_offsets_arcsec(pt.ra_deg, pt.dec_deg, pred[0], pred[1])
            sep = angular_separation_arcsec(pt.ra_deg, pt.dec_deg, pred[0], pred[1])
            o_c_ra.append(dra)
            o_c_dec.append(ddec)
            o_c_sep.append(sep)
            seps_valid.append(sep)
    if not seps_valid:
        return tuple(o_c_ra), tuple(o_c_dec), tuple(o_c_sep), None
    rms = float(math.sqrt(float(np.mean(np.square(seps_valid)))))
    return tuple(o_c_ra), tuple(o_c_dec), tuple(o_c_sep), rms


def _build_conjunction_candidates(
    catalog: LoadedCatalog,
    cfg: CatalogMatchingConfig,
) -> list[tuple[str, str | None, PrimaryGeoSlot, ConjunctionEvent | None]]:
    """Build list of ``(display_name, norad_id, primary_slot, optional_event)`` candidates."""
    slot_map = {_normalize_sat_name(s.name): s for s in catalog.primary_slots}
    # Always include primary GEO slots themselves
    candidates: list[tuple[str, str | None, PrimaryGeoSlot, ConjunctionEvent | None]] = [
        (s.name, s.norad_id, s, None) for s in catalog.primary_slots
    ]

    events = list(catalog.conjunction_events)
    if cfg.prefer_sp_over_tle:
        # Deduplicate (primary, norad_id, 5-min TCA bucket) keeping SP over TLE
        by_key: dict[tuple[str, str, int], ConjunctionEvent] = {}
        for ev in events:
            t_bucket = int(round(ev.tca_jd_utc * 86400.0 / 300.0))
            key = (
                _normalize_sat_name(ev.primary_name),
                ev.norad_id or _normalize_sat_name(ev.secondary_name),
                t_bucket,
            )
            existing = by_key.get(key)
            if existing is None or (existing.source_sheet == "TLE" and ev.source_sheet == "SP"):
                by_key[key] = ev
        events = list(by_key.values())

    for ev in events:
        slot = slot_map.get(_normalize_sat_name(ev.primary_name))
        if slot is None:
            continue
        label = f"{ev.secondary_name} ({ev.source_sheet} vs {ev.primary_name})"
        candidates.append((label, ev.norad_id, slot, ev))
    return candidates


def match_tracks_to_catalog(
    tracking_result: MultiFrameTrackingResult,
    catalog: LoadedCatalog | str | Path,
    *,
    config: CatalogMatchingConfig | None = None,
    observer_location: ObserverLocation | None = None,
    observer_config: ObserverConfig | None = None,
    emit_warnings: bool = True,
) -> tuple[MultiFrameTrackingResult, dict[str, TrackPrediction]]:
    """Match tracked objects against either an ephemeris table or a ``TKS_Conj_*.xlsx`` workbook.

    Returns ``(updated_tracking_result, predictions_by_track_id)`` where every matched
    ``Track`` and ``TrackPoint`` carries ``matched_object`` and arcsecond ``(O - C)`` residuals.
    """
    cfg = config or CatalogMatchingConfig()
    if observer_location is None:
        metas = [fr.metadata for fr in tracking_result.enriched_frames]
        observer_location = resolve_observer_location(metas, observer_config)

    loaded = (
        catalog
        if isinstance(catalog, LoadedCatalog)
        else load_catalog(
            catalog,
            catalog_timesys=cfg.catalog_timesys,
            catalog_time_offset_s=cfg.catalog_time_offset_s,
            catalog_frame=cfg.catalog_frame,
            catalog_aberration_mode=cfg.catalog_aberration_mode,
            observer_location=observer_location,
            default_primary_geo_slots=cfg.default_primary_geo_slots,
        )
    )

    if (
        loaded.mode == "conjunction_workbook"
        and not loaded.primary_slots
        and loaded.conjunction_events
        and cfg.default_primary_geo_slots
    ):
        fallback_slots = _coerce_default_primary_geo_slots(cfg.default_primary_geo_slots)
        if fallback_slots:
            loaded = replace(
                loaded,
                primary_slots=tuple(fallback_slots),
                warnings=tuple(
                    dict.fromkeys(
                        [
                            *loaded.warnings,
                            "Conjunction workbook contains events without a Configuration primary GEO slot "
                            f"table (e.g. legacy Configuration_SP/Configuration_TLE format); activating "
                            f"{len(fallback_slots)} fallback default_primary_geo_slots.",
                        ]
                    )
                ),
            )

    if loaded.mode == "ephemeris":
        _validate_ephemeris_frame_and_aberration(
            cfg.catalog_frame, cfg.catalog_aberration_mode
        )
        for series in loaded.ephemerides:
            _validate_ephemeris_frame_and_aberration(
                series.coord_frame, cfg.catalog_aberration_mode
            )

    warnings_list = list(tracking_result.warnings)
    warnings_list.extend(loaded.warnings)

    tracks = list(tracking_result.tracks)
    if not tracks:
        return tracking_result, {}

    synth_tracks: set[str] = set()
    for trk in tracks:
        if any(
            getattr(pt, "is_synthetic_time", False)
            or (pt.jd_utc is None and pt.jd_mid is None)
            for pt in trk.points
        ):
            synth_tracks.add(trk.track_id)
            warnings_list.append(
                f"Track {trk.track_id} contains synthetic or missing observation timestamp(s); "
                "excluding synthetic-epoch points from catalog O-C matching."
            )

    if loaded.mode == "ephemeris":
        if not loaded.ephemerides:
            warnings_list.append("Ephemeris catalog contains no usable object time series.")
            return replace(tracking_result, warnings=tuple(dict.fromkeys(warnings_list))), {}

        gate = cfg.ephemeris_match_gate_arcsec
        n_trk = len(tracks)
        n_cat = len(loaded.ephemerides)
        cost = np.full((n_trk, n_cat), _LARGE_COST, dtype=np.float64)
        cache: dict[tuple[int, int], TrackPrediction] = {}

        for ti, trk in enumerate(tracks):
            q_flags = ("synthetic_time_excluded",) if trk.track_id in synth_tracks else ()
            for ci, series in enumerate(loaded.ephemerides):
                preds: list[tuple[float, float] | None] = []
                for pt in trk.points:
                    t_utc = _point_jd_utc(pt)
                    preds.append(
                        interpolate_ephemeris_radec(
                            series,
                            t_utc,
                            max_extrapolation_s=cfg.max_extrapolation_s,
                            observer_location=observer_location,
                            aberration_mode=cfg.catalog_aberration_mode,
                        )
                        if t_utc is not None
                        else None
                    )
                dra, ddec, dsep, rms = _compute_residuals(trk, preds)
                if rms is not None and rms <= gate:
                    cost[ti, ci] = rms
                    cache[(ti, ci)] = TrackPrediction(
                        track_id=trk.track_id,
                        object_name=series.object_name,
                        norad_id=series.norad_id,
                        match_mode="ephemeris",
                        predicted_radec_deg=tuple(preds),
                        o_c_ra_arcsec=dra,
                        o_c_dec_arcsec=ddec,
                        o_c_sep_arcsec=dsep,
                        o_c_rms_arcsec=rms,
                        match_quality="ephemeris_exact",
                        quality_flags=q_flags,
                    )

        row_ind, col_ind = linear_sum_assignment(cost)
        matched_preds: dict[str, TrackPrediction] = {}
        new_tracks: list[Track] = []
        matched_map = {
            int(r): cache[(int(r), int(c))]
            for r, c in zip(row_ind, col_ind, strict=True)
            if cost[r, c] < _LARGE_COST * 0.5 and (int(r), int(c)) in cache
        }
        for ti, trk in enumerate(tracks):
            mp = matched_map.get(ti)
            if mp is None:
                if trk.track_id in synth_tracks:
                    new_tracks.append(
                        replace(trk, quality_flags=("synthetic_time_excluded",))
                    )
                else:
                    new_tracks.append(trk)
                continue
            matched_preds[trk.track_id] = mp
            new_pts = tuple(
                replace(
                    pt,
                    matched_object=mp.object_name,
                    o_c_ra_arcsec=mp.o_c_ra_arcsec[pi],
                    o_c_dec_arcsec=mp.o_c_dec_arcsec[pi],
                    o_c_sep_arcsec=mp.o_c_sep_arcsec[pi],
                )
                for pi, pt in enumerate(trk.points)
            )
            new_tracks.append(
                replace(
                    trk,
                    points=new_pts,
                    matched_object=mp.object_name,
                    matched_norad_id=mp.norad_id,
                    match_mode=mp.match_mode,
                    o_c_rms_arcsec=mp.o_c_rms_arcsec,
                    match_quality=mp.match_quality,
                    quality_flags=mp.quality_flags,
                )
            )

        unique_warnings = tuple(dict.fromkeys(warnings_list))
        if emit_warnings and unique_warnings:
            for msg in unique_warnings:
                py_warnings.warn(msg, UserWarning, stacklevel=2)
        return (
            replace(tracking_result, tracks=tuple(new_tracks), warnings=unique_warnings),
            matched_preds,
        )

    # Mode 2: Conjunction workbook (TKS_Conj_*.xlsx)
    candidates = _build_conjunction_candidates(loaded, cfg)
    if not candidates:
        warnings_list.append("Conjunction workbook contains no GEO slots or TCA events.")
        return replace(tracking_result, warnings=tuple(dict.fromkeys(warnings_list))), {}

    gate = cfg.conjunction_match_gate_arcsec
    tca_win_days = cfg.conjunction_tca_window_s / 86400.0
    n_trk = len(tracks)
    n_cand = len(candidates)
    cost = np.full((n_trk, n_cand), _LARGE_COST, dtype=np.float64)
    cache = {}
    cand_meta: dict[tuple[int, int], tuple[PrimaryGeoSlot, ConjunctionEvent | None, float | None]] = {}
    neg_ric_rms_by_pair: dict[tuple[int, int], float] = {}
    pos_ric_rms_by_pair: dict[tuple[int, int], float] = {}

    # Per-track assignment penalty (added to the LSA cost only, never to reported O-C RMS):
    # stationary-like, long, gap-free tracks win contested candidates over short drifting ones.
    max_pts = max((len(t.points) for t in tracks), default=1) or 1
    track_penalty: list[float] = []
    for trk in tracks:
        n_pts = len(trk.points)
        shortfall = 1.0 - min(1.0, n_pts / max_pts)
        gap_frac = trk.gap_count / max(1, n_pts + trk.gap_count)
        track_penalty.append(
            gate
            * (
                (0.0 if trk.kinematic_class == "geo_stationary_like" else 1.0)
                + 0.5 * shortfall
                + 0.25 * gap_frac
            )
        )

    for ti, trk in enumerate(tracks):
        for ci, (label, norad_id, slot, ev) in enumerate(candidates):
            preds: list[tuple[float, float] | None] = []
            preds_neg: list[tuple[float, float] | None] = []
            check_neg = (
                ev is not None
                and math.sqrt(
                    ev.radial_km**2 + ev.in_track_km**2 + ev.cross_track_km**2
                )
                > 0.5
            )
            for pt in trk.points:
                t_utc = _point_jd_utc(pt)
                if t_utc is None:
                    preds.append(None)
                    if check_neg:
                        preds_neg.append(None)
                    continue
                if ev is not None:
                    if abs(t_utc - ev.tca_jd_utc) > tca_win_days:
                        preds.append(None)
                        if check_neg:
                            preds_neg.append(None)
                        continue
                    ric = (ev.radial_km, ev.in_track_km, ev.cross_track_km)
                    preds.append(
                        predict_geo_slot_topocentric_icrs(
                            slot, t_utc, observer_location, ric_offset_km=ric
                        )
                    )
                    if check_neg:
                        neg_ric = (-ev.radial_km, -ev.in_track_km, -ev.cross_track_km)
                        preds_neg.append(
                            predict_geo_slot_topocentric_icrs(
                                slot, t_utc, observer_location, ric_offset_km=neg_ric
                            )
                        )
                else:
                    preds.append(
                        predict_geo_slot_topocentric_icrs(slot, t_utc, observer_location)
                    )
            dra, ddec, dsep, rms = _compute_residuals(trk, preds)
            if rms is not None:
                pos_ric_rms_by_pair[(ti, ci)] = rms
            if check_neg:
                _, _, _, rms_neg = _compute_residuals(trk, preds_neg)
                if rms_neg is not None:
                    neg_ric_rms_by_pair[(ti, ci)] = rms_neg
            if rms is not None and rms <= gate:
                cost[ti, ci] = rms + track_penalty[ti]
                cand_meta[(ti, ci)] = (slot, ev, rms)
                cache[(ti, ci)] = TrackPrediction(
                    track_id=trk.track_id,
                    object_name=label,
                    norad_id=norad_id,
                    match_mode="conjunction_workbook",
                    predicted_radec_deg=tuple(preds),
                    o_c_ra_arcsec=dra,
                    o_c_dec_arcsec=ddec,
                    o_c_sep_arcsec=dsep,
                    o_c_rms_arcsec=rms,
                    match_quality="conjunction_approx",
                )

    row_ind, col_ind = linear_sum_assignment(cost)
    matched_preds = {}
    new_tracks = []
    matched_idx_map = {
        int(r): int(c)
        for r, c in zip(row_ind, col_ind, strict=True)
        if cost[r, c] < _LARGE_COST * 0.5 and (int(r), int(c)) in cache
    }

    # Check opposite-sign RIC suspicion even when +RIC missed gate or matched slot instead
    sign_suspect_tracks: set[int] = set()
    for ti, trk in enumerate(tracks):
        for ci, (label, _, slot, ev) in enumerate(candidates):
            if ev is None:
                continue
            rms_neg = neg_ric_rms_by_pair.get((ti, ci))
            rms_pos = pos_ric_rms_by_pair.get((ti, ci))
            if rms_neg is not None and rms_neg <= gate:
                if rms_pos is None or (rms_neg + 10.0 < rms_pos and rms_neg < 0.7 * rms_pos):
                    sign_suspect_tracks.add(ti)
                    pos_txt = f"{rms_pos:.1f}\"" if rms_pos is not None else "unmatched"
                    warnings_list.append(
                        f"Track {trk.track_id}: inverted RIC (-R, -I, -C) for "
                        f"{ev.secondary_name} yields much lower O-C RMS ({rms_neg:.1f}\" vs "
                        f"{pos_txt}); verify workbook RIC sign convention."
                    )

    for ti, trk in enumerate(tracks):
        ci_win = matched_idx_map.get(ti)
        if ci_win is None:
            unmatched_flags: list[str] = []
            if trk.track_id in synth_tracks:
                unmatched_flags.append("synthetic_time_excluded")
            if ti in sign_suspect_tracks:
                unmatched_flags.append("ric_sign_suspect")
            if unmatched_flags:
                new_tracks.append(replace(trk, quality_flags=tuple(unmatched_flags)))
            else:
                new_tracks.append(trk)
            continue

        base_mp = cache[(ti, ci_win)]
        slot, ev, _ = cand_meta[(ti, ci_win)]
        flags: list[str] = ["conjunction_approx"]
        if trk.track_id in synth_tracks:
            flags.append("synthetic_time_excluded")

        if slot.box_tol_deg is not None and slot.box_tol_deg > 0.0:
            box_arcsec = slot.box_tol_deg * 3600.0 * (GEO_RADIUS_KM / 37500.0)
            flags.append("slot_box_uncertainty")
            warnings_list.append(
                f"Track {trk.track_id} matched in Mode 2 (conjunction_approx): nominal slot "
                f"{slot.name} has ±{slot.box_tol_deg:.2f}° (~±{box_arcsec:.0f}\") "
                "station-keeping box uncertainty (O-C reflects nominal model uncertainty)."
            )
        else:
            flags.append("nominal_slot_approx")
            warnings_list.append(
                f"Track {trk.track_id} matched in Mode 2 (conjunction_approx) against "
                f"nominal 0°-inclination GEO slot {slot.name} without station-keeping ephemeris."
            )

        valid_times = [t_u for t_u in (_point_jd_utc(p) for p in trk.points) if t_u is not None]
        t_ref = valid_times[len(valid_times) // 2] if valid_times else None
        ambig_thresh = min(
            gate,
            max(120.0, ((slot.box_tol_deg or 0.05) * 3600.0 * (GEO_RADIUS_KM / 37500.0))),
        )

        if ev is not None:
            if valid_times:
                max_dt_tca_s = max(abs((t_u - ev.tca_jd_utc) * 86400.0) for t_u in valid_times)
                if max_dt_tca_s > 60.0:
                    flags.append("large_tca_offset")
                    warnings_list.append(
                        f"Track {trk.track_id} observed up to |t - TCA| = {max_dt_tca_s:.1f}s "
                        f"from {ev.secondary_name} TCA; static TCA RIC offset lacks relative "
                        "velocity propagation."
                    )
            if ev.ric_distance_mismatch:
                flags.append("ric_min_distance_mismatch")
            if t_ref is not None:
                p_ra, p_dec = predict_geo_slot_topocentric_icrs(slot, t_ref, observer_location)
                e_ra, e_dec = predict_geo_slot_topocentric_icrs(
                    slot,
                    t_ref,
                    observer_location,
                    ric_offset_km=(ev.radial_km, ev.in_track_km, ev.cross_track_km),
                )
                ps_sep = angular_separation_arcsec(p_ra, p_dec, e_ra, e_dec)
                if ps_sep <= ambig_thresh:
                    flags.append("primary_secondary_ambiguous")
                    warnings_list.append(
                        f"Track {trk.track_id}: primary {slot.name} and secondary "
                        f"{ev.secondary_name} separation ({ps_sep:.1f}\") lies within "
                        "nominal slot uncertainty/gate."
                    )
        elif t_ref is not None:
            for _, _, other_slot, other_ev in candidates:
                if (
                    other_ev is not None
                    and _normalize_sat_name(other_slot.name) == _normalize_sat_name(slot.name)
                    and abs(t_ref - other_ev.tca_jd_utc) <= tca_win_days
                ):
                    p_ra, p_dec = predict_geo_slot_topocentric_icrs(
                        slot, t_ref, observer_location
                    )
                    e_ra, e_dec = predict_geo_slot_topocentric_icrs(
                        slot,
                        t_ref,
                        observer_location,
                        ric_offset_km=(
                            other_ev.radial_km,
                            other_ev.in_track_km,
                            other_ev.cross_track_km,
                        ),
                    )
                    ps_sep = angular_separation_arcsec(p_ra, p_dec, e_ra, e_dec)
                    if ps_sep <= ambig_thresh:
                        flags.append("primary_secondary_ambiguous")
                        warnings_list.append(
                            f"Track {trk.track_id}: primary {slot.name} and secondary "
                            f"{other_ev.secondary_name} separation ({ps_sep:.1f}\") lies "
                            "within nominal slot uncertainty/gate."
                        )
                        break

        if ti in sign_suspect_tracks:
            flags.append("ric_sign_suspect")

        q_tuple = tuple(dict.fromkeys(flags))
        mp = replace(base_mp, quality_flags=q_tuple)
        matched_preds[trk.track_id] = mp
        new_pts = tuple(
            replace(
                pt,
                matched_object=mp.object_name,
                o_c_ra_arcsec=mp.o_c_ra_arcsec[pi],
                o_c_dec_arcsec=mp.o_c_dec_arcsec[pi],
                o_c_sep_arcsec=mp.o_c_sep_arcsec[pi],
            )
            for pi, pt in enumerate(trk.points)
        )
        new_tracks.append(
            replace(
                trk,
                points=new_pts,
                matched_object=mp.object_name,
                matched_norad_id=mp.norad_id,
                match_mode=mp.match_mode,
                o_c_rms_arcsec=mp.o_c_rms_arcsec,
                match_quality=mp.match_quality,
                quality_flags=mp.quality_flags,
            )
        )

    unique_warnings = tuple(dict.fromkeys(warnings_list))
    if emit_warnings and unique_warnings:
        for msg in unique_warnings:
            py_warnings.warn(msg, UserWarning, stacklevel=2)
    return (
        replace(tracking_result, tracks=tuple(new_tracks), warnings=unique_warnings),
        matched_preds,
    )
