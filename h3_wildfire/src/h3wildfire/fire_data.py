"""Ingest INPE BDQueimadas annual active-fire detections into H3 fire tables.

This module downloads (and caches) the INPE Programa Queimadas annual
"all satellites" archives for Brazil, filters the detections to the pilot AOI
and H3 grid, converts the satellite overpass time from UTC to the configured
local timezone (``America/Cuiaba``), and writes two tables:

* ``data/interim/fire_points.parquet`` -- one row per retained active-fire
  detection (point/event table with H3 cell, local time, coordinates, FRP and
  source context fields).
* ``data/processed/fire_cell_day.parquet`` -- one row per H3 cell and local
  calendar day with at least one detection (the positive label table with
  detection counts, FRP aggregates, satellite diversity and first/last local
  detection times).

Source
------
INPE BDQueimadas, product ``focos_br_todos-sats`` (all satellites), annual CSV
archives:
https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/Brasil_todos_sats/

One ZIP per calendar year; each ZIP contains one UTF-8 CSV named
``focos_br_todos-sats_<year>.csv`` with a header and the columns
``latitude, longitude, data_pas, satelite, pais, estado, municipio, bioma,
numero_dias_sem_chuva, precipitacao, risco_fogo, id_area_industrial, frp``.
The source files are distributed by INPE's Programa Queimadas under the
Creative Commons Attribution-ShareAlike 4.0 International licence (CC BY-SA
4.0); see https://data.inpe.br/queimadas/portal/faq/ (items 36 and 46).

Method and decisions
--------------------
1. **Download/caching.** Archives are streamed to
   ``<raw_fire>/focos_br_todos-sats_<year>.zip`` and validated as ZIP files
   containing the expected CSV. SHA-256 checksums, byte sizes, source
   Last-Modified dates and retrieval timestamps are recorded in
   ``<raw_fire>/manifest.json``. A cached archive is reused only when its
   checksum matches the manifest; a missing/unavailable year is reported and
   skipped so the available years can still be processed.
2. **Memory-efficient parsing.** The (large, ~0.4 GB uncompressed) CSV is
   streamed from the ZIP in chunks with only the required columns and is
   filtered to the AOI bounding box chunk by chunk, so only AOI rows are ever
   held in memory. Exact duplicate source rows are removed and counted; no
   other source row is dropped for content reasons (all satellites are kept).
3. **Spatial filter.** A detection is kept when its coordinates lie inside the
   configured ``aoi.bbox_wgs84`` **and** it maps to an H3 cell that is present
   in the pilot grid (``<grid>/<aoi>_res<res>_cells.parquet``). Detections in
   the AOI that map to a cell outside the grid (for example a border cell
   whose centre is outside Brazil and was therefore excluded when the grid was
   built) are counted and dropped.
4. **Time.** ``data_pas`` is the satellite overpass time in UTC (INPE FAQ 43;
   INPE data-governance document for the active-fire product). It is parsed as
   UTC and converted to the configured timezone (``America/Cuiaba``, UTC-4
   with no DST in 2019-2024). ``utc_time`` is timezone-aware UTC,
   ``local_time`` is timezone-aware ``America/Cuiaba``, and ``local_date`` is
   the calendar date of ``local_time``. Detections are attributed to local
   days, so a detection at 00:30 UTC belongs to the previous local day.
   Rows whose ``local_date`` falls outside the configured label window
   ``[time.history_start, time.test_end]`` are dropped and counted.
5. **Cell-day aggregation.** Only positive cell-days are stored (at least one
   detection). Zero/negative cell-days are implicitly the remaining rows of
   the full ``grid cells x local days`` panel; the sanity report computes the
   positive rate against that denominator.
6. **FRP.** ``frp`` is Fire Radiative Power in MW as published by INPE (empty
   for some satellites, e.g. geostationary GOES-16, depending on the year).
   The point table keeps the raw value or NaN. Cell-day ``frp_sum``,
   ``frp_max`` and ``frp_mean`` aggregate only detections with a valid FRP.
   For cell-days with no FRP-bearing detection (``n_frp_valid == 0``),
   ``frp_sum`` is 0.0 (sum of an empty set, so dense numeric pipelines do not
   propagate NaN) while ``frp_max`` and ``frp_mean`` are NaN (undefined);
   ``n_frp_valid`` and ``n_detections`` expose the coverage. FRP availability
   varies by satellite and year, so FRP aggregates are not automatically
   comparable across years.
7. **Source context fields.** ``state``, ``municipality`` and ``biome`` come
   from the INPE CSV (GADM/IBGE reference layers, as documented by INPE).
   ``days_without_rain``, ``precipitation_mm`` and ``fire_risk`` are INPE
   source attributes carried for reference only; ``-999`` is INPE's invalid
   sentinel and is converted to NaN in those three fields.

The table schemas are documented by :data:`POINTS_COLUMNS` and
:data:`CELL_DAY_COLUMNS`. Run the pipeline with
``scripts/01_download_fire.py`` (see its docstring for the CLI).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import h3
import pandas as pd
import requests

LOGGER = logging.getLogger(__name__)

#: Human-readable provenance constants used in the manifest and reports.
INPE_PROGRAM = "INPE Programa Queimadas / BDQueimadas"
INPE_FAQ_URL = "https://data.inpe.br/queimadas/portal/faq/"
INPE_LICENSE = "CC BY-SA 4.0"

#: Source timezone and default local timezone (the YAML config supplies it).
UTC = "UTC"
DEFAULT_LOCAL_TIMEZONE = "America/Cuiaba"

#: File names of the two output tables (paths come from the YAML config).
FIRE_POINTS_FILENAME = "fire_points.parquet"
FIRE_CELL_DAY_FILENAME = "fire_cell_day.parquet"
MANIFEST_FILENAME = "manifest.json"

#: Columns read from every annual source CSV (file order is not assumed).
SOURCE_READ_COLUMNS: tuple[str, ...] = (
    "latitude",
    "longitude",
    "data_pas",
    "satelite",
    "pais",
    "estado",
    "municipio",
    "bioma",
    "numero_dias_sem_chuva",
    "precipitacao",
    "risco_fogo",
    "id_area_industrial",
    "frp",
)

#: Source columns parsed as floats; the others are read as strings and trimmed.
SOURCE_NUMERIC_COLUMNS: tuple[str, ...] = (
    "latitude",
    "longitude",
    "numero_dias_sem_chuva",
    "precipitacao",
    "risco_fogo",
    "id_area_industrial",
    "frp",
)
SOURCE_STRING_COLUMNS: tuple[str, ...] = (
    "data_pas",
    "satelite",
    "pais",
    "estado",
    "municipio",
    "bioma",
)

#: INPE uses -999 as "invalid" in some numeric context fields.
INPE_INVALID_SENTINEL = -999.0

#: Schema of ``data/interim/fire_points.parquet`` (one row per detection).
POINTS_COLUMNS: tuple[str, ...] = (
    "h3_cell",
    "local_date",
    "local_time",
    "utc_time",
    "lat",
    "lon",
    "frp",
    "satellite",
    "state",
    "municipality",
    "biome",
    "days_without_rain",
    "precipitation_mm",
    "fire_risk",
    "source_year",
)

#: Schema of ``data/processed/fire_cell_day.parquet`` (positive cell-days).
CELL_DAY_COLUMNS: tuple[str, ...] = (
    "h3_cell",
    "local_date",
    "n_detections",
    "n_frp_valid",
    "frp_sum",
    "frp_max",
    "frp_mean",
    "n_satellites",
    "satellites",
    "first_detection_local",
    "last_detection_local",
)

#: Satellite-name prefix -> sensor/orbit family, used only for reporting.
_SATELLITE_FAMILY_RULES: tuple[tuple[str, str], ...] = (
    ("NOAA-20", "VIIRS"),
    ("NOAA-21", "VIIRS"),
    ("NPP", "VIIRS"),
    ("AQUA", "MODIS"),
    ("TERRA", "MODIS"),
    ("GOES", "GEO"),
    ("MSG", "GEO"),
    ("METOP", "AVHRR"),
    ("NOAA-", "AVHRR"),
)
_SATELLITE_FAMILY_ORDER: tuple[str, ...] = ("GEO", "MODIS", "VIIRS", "AVHRR", "OTHER")

_USER_AGENT = "h3wildfire-fire-ingest/0.1 (INPE BDQueimadas research data ingestion)"
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_SHA256_CHUNK_BYTES = 1024 * 1024


class ArchiveUnavailable(RuntimeError):
    """Raised when an annual source archive is not available at the source."""


@dataclass(frozen=True)
class ArchiveInfo:
    """Metadata parsed from the INPE directory listing for one annual archive."""

    year: int
    filename: str
    size_label: str | None = None
    last_modified: str | None = None


@dataclass
class FireIngestResult:
    """Container returned by :func:`run_ingest`."""

    points: pd.DataFrame
    cell_day: pd.DataFrame
    grid: pd.DataFrame
    years_requested: list[int]
    years_ingested: list[int]
    missing_years: list[int]
    archives: list[dict[str, Any]]
    year_stats: list[dict[str, Any]]
    report: dict[str, Any] = field(default_factory=dict)
    output_paths: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def fire_zip_filename(year: int, product: str = "focos_br_todos-sats") -> str:
    """Return the INPE annual archive file name for ``year``."""
    return f"{product}_{int(year)}.zip"


def annual_zip_url(base_url: str, year: int, product: str = "focos_br_todos-sats") -> str:
    """Return the download URL of the annual archive for ``year``."""
    return f"{str(base_url).rstrip('/')}/{fire_zip_filename(year, product)}"


def satellite_family(satellite: str) -> str:
    """Map an INPE ``satelite`` label to a coarse sensor/orbit family."""
    name = str(satellite).strip().upper()
    for prefix, family in _SATELLITE_FAMILY_RULES:
        if name.startswith(prefix):
            return family
    return "OTHER"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _default_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": _USER_AGENT})
    return session


def sha256_file(path: str | Path, chunk_size: int = _SHA256_CHUNK_BYTES) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _human_bytes(n_bytes: int | float) -> str:
    n = float(n_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024.0 or unit == "GiB":
            return f"{n:,.1f} {unit}" if unit != "B" else f"{int(n):,} B"
        n /= 1024.0
    return f"{n:,.1f} GiB"


def _parse_local_window(cfg: dict[str, Any]) -> tuple[date, date]:
    start = date.fromisoformat(str(cfg["time"]["history_start"]))
    end = date.fromisoformat(str(cfg["time"]["test_end"]))
    if end < start:
        raise ValueError(f"Invalid label window: {start} > {end}")
    return start, end


def _resolve_years(cfg: dict[str, Any], years: Iterable[int] | None) -> list[int]:
    if years is None:
        years = cfg["labels"]["years"]
    resolved = sorted({int(y) for y in years})
    if not resolved:
        raise ValueError("No years requested for fire ingestion.")
    return resolved


def fire_output_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    """Return the output paths derived from the configured ``paths`` block."""
    return {
        "fire_points": Path(cfg["paths"]["interim"]) / FIRE_POINTS_FILENAME,
        "fire_cell_day": Path(cfg["paths"]["processed"]) / FIRE_CELL_DAY_FILENAME,
    }


def grid_path(cfg: dict[str, Any]) -> Path:
    """Return the pilot H3 cell table path (same convention as ``grid.py``)."""
    return (
        Path(cfg["paths"]["grid"])
        / f"{cfg['aoi']['name']}_res{int(cfg['h3']['resolution'])}_cells.parquet"
    )


def manifest_path(cfg: dict[str, Any]) -> Path:
    """Return the provenance manifest path inside the raw fire cache."""
    return Path(cfg["paths"]["raw_fire"]) / MANIFEST_FILENAME


# ---------------------------------------------------------------------------
# Download and cache management
# ---------------------------------------------------------------------------


def _listing_pattern(product: str) -> re.Pattern[str]:
    return re.compile(
        r'href="(?P<filename>'
        + re.escape(product)
        + r'_(?P<year>\d{4})\.zip)"'
        r'.*?class="indexcollastmod">\s*(?P<last_modified>[^<]*?)\s*</td>'
        r'\s*<td class="indexcolsize">\s*(?P<size>[^<]*?)\s*</td>',
        re.DOTALL,
    )


def list_available_archives(
    base_url: str,
    product: str = "focos_br_todos-sats",
    timeout: float = 60.0,
    session: requests.Session | None = None,
) -> dict[int, ArchiveInfo]:
    """Parse the INPE directory listing and return annual archives by year.

    Raises :class:`requests.RequestException` when the listing cannot be
    fetched; callers may then fall back to trying the annual URLs directly.
    """
    session = session or _default_session()
    response = session.get(str(base_url).rstrip("/") + "/", timeout=timeout)
    response.raise_for_status()
    text = response.content.decode("utf-8", errors="replace")
    archives: dict[int, ArchiveInfo] = {}
    for match in _listing_pattern(product).finditer(text):
        year = int(match.group("year"))
        archives[year] = ArchiveInfo(
            year=year,
            filename=match.group("filename"),
            size_label=match.group("size") or None,
            last_modified=match.group("last_modified") or None,
        )
    return archives


def validate_archive(
    path: str | Path, year: int, product: str = "focos_br_todos-sats"
) -> dict[str, Any]:
    """Check that ``path`` is a readable ZIP holding the expected annual CSV."""
    expected_member = f"{product}_{int(year)}.csv"
    with zipfile.ZipFile(path) as zf:
        csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if len(csv_members) != 1:
            raise ValueError(
                f"Expected exactly one CSV in {path}, found {csv_members or 'none'}"
            )
        member = csv_members[0]
        if Path(member).name != expected_member:
            raise ValueError(
                f"Unexpected CSV member in {path}: {member!r} (expected {expected_member!r})"
            )
        info = zf.getinfo(member)
    return {
        "zip_member": member,
        "uncompressed_bytes": int(info.file_size),
        "compressed_bytes": int(info.compress_size),
    }


def _download_to_file(
    url: str,
    destination: str | Path,
    session: requests.Session | None = None,
    timeout: float = 600.0,
    retries: int = 3,
) -> dict[str, Any]:
    """Stream ``url`` to ``destination`` with retries and a length check.

    HTTP 404/410 raise :class:`ArchiveUnavailable` immediately (no retry);
    other transport errors are retried with a short exponential backoff.
    """
    session = session or _default_session()
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_exc: BaseException | None = None

    for attempt in range(1, retries + 1):
        try:
            with session.get(url, stream=True, timeout=timeout) as response:
                if response.status_code in (404, 410):
                    raise ArchiveUnavailable(f"HTTP {response.status_code} for {url}")
                response.raise_for_status()
                content_length = response.headers.get("content-length")
                expected = int(content_length) if content_length else None
                content_encoding = response.headers.get("content-encoding", "").lower()
                written = 0
                with destination.open("wb") as fh:
                    for chunk in response.iter_content(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                        if chunk:
                            fh.write(chunk)
                            written += len(chunk)
                if expected is not None and content_encoding in ("", "identity"):
                    if written != expected:
                        raise OSError(
                            f"Incomplete download for {url}: got {written} of {expected} bytes"
                        )
                return {
                    "bytes": written,
                    "content_length": expected,
                    "last_modified": response.headers.get("last-modified"),
                    "url": url,
                }
        except ArchiveUnavailable:
            raise
        except (requests.RequestException, OSError) as exc:
            last_exc = exc
            try:
                destination.unlink(missing_ok=True)
            except OSError:
                pass
            if attempt < retries:
                wait = 2**attempt
                LOGGER.warning(
                    "[download] %s failed (attempt %d/%d): %s; retrying in %ds",
                    url,
                    attempt,
                    retries,
                    exc,
                    wait,
                )
                time.sleep(wait)
    raise OSError(f"Failed to download {url} after {retries} attempts: {last_exc}")


def ensure_cached_archive(
    cfg: dict[str, Any],
    year: int,
    archive_info: ArchiveInfo | None = None,
    refresh: bool = False,
    allow_download: bool = True,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Ensure the annual archive for ``year`` is cached and verified.

    Returns a manifest entry with ``status`` ``"cached"`` or ``"downloaded"``,
    or a ``"unavailable"`` entry with a ``reason``. The checksum of a cached
    file is compared with the manifest; on mismatch the file is re-downloaded.
    """
    base_url = str(cfg["labels"]["base_url"])
    product = str(cfg["labels"]["product"])
    raw_dir = Path(cfg["paths"]["raw_fire"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    filename = fire_zip_filename(year, product)
    url = annual_zip_url(base_url, year, product)
    destination = raw_dir / filename
    manifest = load_manifest(cfg)
    previous = manifest.get("archives", {}).get(str(year), {})
    now = _utc_now_iso()

    if destination.exists() and not refresh:
        try:
            meta = validate_archive(destination, year, product)
            digest = sha256_file(destination)
            previous_sha = previous.get("sha256")
            if previous_sha and digest != previous_sha:
                LOGGER.warning(
                    "[cache] %s checksum differs from manifest; re-downloading.", filename
                )
            else:
                entry = {
                    "year": int(year),
                    "filename": filename,
                    "url": url,
                    "bytes": int(destination.stat().st_size),
                    "sha256": digest,
                    "zip_member": meta["zip_member"],
                    "uncompressed_bytes": meta["uncompressed_bytes"],
                    "source_last_modified": (
                        archive_info.last_modified
                        if archive_info is not None and archive_info.last_modified
                        else previous.get("source_last_modified")
                    ),
                    "retrieved_at_utc": previous.get("retrieved_at_utc"),
                    "verified_at_utc": now,
                    "status": "cached",
                }
                LOGGER.info(
                    "[cache] %s verified: %s, sha256=%s",
                    filename,
                    _human_bytes(entry["bytes"]),
                    digest[:16],
                )
                return entry
        except (zipfile.BadZipFile, OSError, ValueError) as exc:
            LOGGER.warning("[cache] %s invalid (%s); re-downloading.", filename, exc)

    if not allow_download:
        return {
            "year": int(year),
            "filename": filename,
            "status": "unavailable",
            "reason": "no valid cached archive and downloads are disabled (offline mode)",
            "checked_at_utc": now,
        }

    LOGGER.info("[download] %s -> %s", url, destination)
    part = destination.with_name(destination.name + ".part")
    try:
        download_info = _download_to_file(url, part, session=session)
        meta = validate_archive(part, year, product)
        digest = sha256_file(part)
        part.replace(destination)
    except ArchiveUnavailable as exc:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        LOGGER.warning("[download] %s unavailable: %s", filename, exc)
        return {
            "year": int(year),
            "filename": filename,
            "url": url,
            "status": "unavailable",
            "reason": str(exc),
            "checked_at_utc": now,
        }
    except (requests.RequestException, zipfile.BadZipFile, OSError, ValueError) as exc:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
        LOGGER.warning("[download] %s failed: %s", filename, exc)
        return {
            "year": int(year),
            "filename": filename,
            "url": url,
            "status": "unavailable",
            "reason": f"{type(exc).__name__}: {exc}",
            "checked_at_utc": now,
        }

    entry = {
        "year": int(year),
        "filename": filename,
        "url": url,
        "bytes": int(destination.stat().st_size),
        "sha256": digest,
        "zip_member": meta["zip_member"],
        "uncompressed_bytes": meta["uncompressed_bytes"],
        "source_last_modified": (
            archive_info.last_modified
            if archive_info is not None and archive_info.last_modified
            else download_info.get("last_modified")
        ),
        "retrieved_at_utc": now,
        "verified_at_utc": now,
        "status": "downloaded",
    }
    LOGGER.info(
        "[download] %s done: %s, sha256=%s",
        filename,
        _human_bytes(entry["bytes"]),
        digest[:16],
    )
    return entry


def load_manifest(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read the provenance manifest (empty dict when absent/unreadable)."""
    path = manifest_path(cfg)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("Ignoring unreadable manifest %s: %s", path, exc)
        return {}
    return data if isinstance(data, dict) else {}


def save_manifest(cfg: dict[str, Any], manifest: dict[str, Any]) -> Path:
    """Write the provenance manifest atomically."""
    path = manifest_path(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    tmp.replace(path)
    return path


def download_archives(
    cfg: dict[str, Any],
    years: Sequence[int],
    refresh: bool = False,
    allow_download: bool = True,
    session: requests.Session | None = None,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Download/verify all requested annual archives and update the manifest.

    Returns ``(available_entries, missing_years)``. Missing years are reported
    in the manifest and printed; processing continues with the available ones.
    """
    years = sorted({int(y) for y in years})
    product = str(cfg["labels"]["product"])
    base_url = str(cfg["labels"]["base_url"])
    raw_dir = Path(cfg["paths"]["raw_fire"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    listing: dict[int, ArchiveInfo] = {}
    try:
        listing = list_available_archives(base_url, product, session=session)
        LOGGER.info(
            "[source] %d annual archives listed at %s", len(listing), base_url
        )
    except (requests.RequestException, OSError, ValueError) as exc:
        LOGGER.warning(
            "[source] could not read directory listing (%s); trying direct URLs.", exc
        )

    manifest = load_manifest(cfg)
    archives: dict[str, Any] = dict(manifest.get("archives", {}))
    unavailable: dict[str, Any] = dict(manifest.get("unavailable", {}))
    entries: list[dict[str, Any]] = []
    missing: list[int] = []

    for year in years:
        archive_info = listing.get(year)
        if listing and archive_info is None:
            # The source listing is authoritative; still reuse a valid cache if
            # the year was archived from an earlier snapshot.
            entry = ensure_cached_archive(
                cfg,
                year,
                archive_info=None,
                refresh=False,
                allow_download=False,
                session=session,
            )
            if entry["status"] != "unavailable":
                LOGGER.warning(
                    "[source] %d is not listed at the source; using cached %s.",
                    year,
                    entry["filename"],
                )
            else:
                entry = {
                    "year": int(year),
                    "filename": fire_zip_filename(year, product),
                    "status": "unavailable",
                    "reason": "archive not present in the source directory listing and no valid cache",
                    "checked_at_utc": _utc_now_iso(),
                }
        else:
            entry = ensure_cached_archive(
                cfg,
                year,
                archive_info=archive_info,
                refresh=refresh,
                allow_download=allow_download,
                session=session,
            )

        if entry["status"] == "unavailable":
            missing.append(year)
            unavailable[str(year)] = entry
            archives.pop(str(year), None)
            LOGGER.warning(
                "Source year %d unavailable (%s); continuing with the available years.",
                year,
                entry.get("reason"),
            )
        else:
            entries.append(entry)
            archives[str(year)] = entry
            unavailable.pop(str(year), None)

    manifest = {
        "source": {
            "program": INPE_PROGRAM,
            "product": product,
            "base_url": base_url,
            "license": INPE_LICENSE,
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "faq_url": INPE_FAQ_URL,
            "citation": "INPE. Banco de Dados de queimadas. http://www.inpe.br/queimadas/bdqueimadas",
        },
        "generated_at_utc": _utc_now_iso(),
        "years_requested": years,
        "years_available": sorted(int(e["year"]) for e in entries),
        "missing_years": sorted(missing),
        "archives": dict(sorted(archives.items())),
        "unavailable": dict(sorted(unavailable.items())),
    }
    save_manifest(cfg, manifest)
    LOGGER.info("[cache] manifest written to %s", manifest_path(cfg))
    return entries, missing


# ---------------------------------------------------------------------------
# Parsing and filtering
# ---------------------------------------------------------------------------


def _pd_dtypes() -> dict[str, str]:
    dtypes = {column: "string" for column in SOURCE_STRING_COLUMNS}
    dtypes.update({column: "float64" for column in SOURCE_NUMERIC_COLUMNS})
    return dtypes


def read_aoi_detections(
    zip_path: str | Path,
    bbox: Sequence[float],
    chunksize: int = 500_000,
    drop_exact_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stream one annual archive and return only the rows inside ``bbox``.

    The CSV is read from the ZIP in chunks with the required columns only, so
    memory use stays bounded by ``chunksize`` plus the (small) AOI subset.
    Exact duplicate rows inside the AOI are removed and counted.
    """
    min_lon, min_lat, max_lon, max_lat = (float(v) for v in bbox)
    stats: dict[str, Any] = {
        "rows_scanned": 0,
        "rows_missing_coords": 0,
        "rows_in_bbox": 0,
        "rows_duplicate_exact": 0,
        "rows_after_dedupe": 0,
        "chunks": 0,
    }
    parts: list[pd.DataFrame] = []
    dtypes = _pd_dtypes()

    with zipfile.ZipFile(zip_path) as zf:
        csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
        if len(csv_members) != 1:
            raise ValueError(
                f"Expected exactly one CSV in {zip_path}, found {csv_members or 'none'}"
            )
        member = csv_members[0]
        stats["zip_member"] = member
        with zf.open(member) as fh:
            reader = pd.read_csv(
                fh,
                usecols=list(SOURCE_READ_COLUMNS),
                chunksize=int(chunksize),
                skipinitialspace=True,
                encoding="utf-8",
                dtype=dtypes,
            )
            for chunk in reader:
                stats["chunks"] += 1
                stats["rows_scanned"] += len(chunk)
                missing_coords = chunk["latitude"].isna() | chunk["longitude"].isna()
                stats["rows_missing_coords"] += int(missing_coords.sum())
                in_bbox = (
                    chunk["latitude"].between(min_lat, max_lat, inclusive="both")
                    & chunk["longitude"].between(min_lon, max_lon, inclusive="both")
                )
                stats["rows_in_bbox"] += int(in_bbox.sum())
                if in_bbox.any():
                    parts.append(chunk.loc[in_bbox])

    if parts:
        raw = pd.concat(parts, ignore_index=True)
    else:
        raw = pd.DataFrame(columns=list(SOURCE_READ_COLUMNS))

    if drop_exact_duplicates and not raw.empty:
        before = len(raw)
        raw = raw.drop_duplicates(subset=list(SOURCE_READ_COLUMNS), keep="first")
        raw = raw.reset_index(drop=True)
        stats["rows_duplicate_exact"] = int(before - len(raw))
    stats["rows_after_dedupe"] = int(len(raw))
    return raw, stats


def _empty_points_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "h3_cell": pd.Series([], dtype="string"),
            "local_date": pd.Series([], dtype="object"),
            "local_time": pd.Series([], dtype="datetime64[us, America/Cuiaba]"),
            "utc_time": pd.Series([], dtype="datetime64[us, UTC]"),
            "lat": pd.Series([], dtype="float64"),
            "lon": pd.Series([], dtype="float64"),
            "frp": pd.Series([], dtype="float64"),
            "satellite": pd.Series([], dtype="string"),
            "state": pd.Series([], dtype="string"),
            "municipality": pd.Series([], dtype="string"),
            "biome": pd.Series([], dtype="string"),
            "days_without_rain": pd.Series([], dtype="float64"),
            "precipitation_mm": pd.Series([], dtype="float64"),
            "fire_risk": pd.Series([], dtype="float64"),
            "source_year": pd.Series([], dtype="int16"),
        }
    )


def prepare_points(
    raw: pd.DataFrame,
    source_year: int,
    cfg: dict[str, Any],
    grid_cells: set[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Convert AOI rows into the point-table schema and apply grid/time filters."""
    stats: dict[str, Any] = {}
    if raw.empty:
        stats.update(
            {
                "rows_invalid_time": 0,
                "rows_not_in_grid": 0,
                "rows_outside_local_window": 0,
                "rows_retained": 0,
                "rows_country_not_brasil": 0,
                "rows_industrial_flag_nonzero": 0,
                "rows_missing_satellite": 0,
                "rows_missing_frp": 0,
                "rows_negative_frp": 0,
                "rows_sentinel_days_without_rain": 0,
                "rows_sentinel_precipitation_mm": 0,
                "rows_sentinel_fire_risk": 0,
            }
        )
        return _empty_points_frame(), stats

    df = raw.copy()
    tz = str(cfg["time"].get("timezone", DEFAULT_LOCAL_TIMEZONE))
    resolution = int(cfg["h3"]["resolution"])
    window_start, window_end = _parse_local_window(cfg)

    # Trim text fields and normalise missing strings.
    for source, target in (
        ("satelite", "satellite"),
        ("estado", "state"),
        ("municipio", "municipality"),
        ("bioma", "biome"),
    ):
        values = df[source].astype("string").str.strip()
        df[target] = values.mask(values == "")

    country = df["pais"].astype("string").str.strip().str.upper()
    stats["rows_country_not_brasil"] = int((~country.fillna("").eq("BRASIL")).sum())

    industrial = pd.to_numeric(df["id_area_industrial"], errors="coerce")
    stats["rows_industrial_flag_nonzero"] = int(
        (industrial.notna() & (industrial != 0)).sum()
    )

    # INPE numeric context fields; -999 is the documented invalid sentinel.
    for source, target in (
        ("numero_dias_sem_chuva", "days_without_rain"),
        ("precipitacao", "precipitation_mm"),
        ("risco_fogo", "fire_risk"),
    ):
        values = pd.to_numeric(df[source], errors="coerce").astype("float64")
        stats[f"rows_sentinel_{target}"] = int((values == INPE_INVALID_SENTINEL).sum())
        df[target] = values.mask(values == INPE_INVALID_SENTINEL)

    # UTC overpass time -> local timezone.
    utc_time = pd.to_datetime(df["data_pas"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    valid_time = utc_time.notna()
    stats["rows_invalid_time"] = int((~valid_time).sum())
    df = df.loc[valid_time].reset_index(drop=True)
    utc_time = utc_time.loc[valid_time].reset_index(drop=True).dt.tz_localize(UTC)
    local_time = utc_time.dt.tz_convert(tz)

    missing_satellite = int(df["satellite"].isna().sum())
    stats["rows_missing_satellite"] = missing_satellite
    df["satellite"] = df["satellite"].fillna("UNKNOWN")

    # H3 assignment and grid membership.
    cells = pd.Series(
        [
            h3.latlng_to_cell(float(lat), float(lon), resolution)
            for lat, lon in zip(df["latitude"].to_numpy(), df["longitude"].to_numpy())
        ],
        index=df.index,
        dtype="string",
    )
    in_grid = cells.isin(grid_cells)
    stats["rows_not_in_grid"] = int((~in_grid).sum())
    df = df.loc[in_grid].reset_index(drop=True)
    utc_time = utc_time.loc[in_grid].reset_index(drop=True)
    local_time = local_time.loc[in_grid].reset_index(drop=True)
    cells = cells.loc[in_grid].reset_index(drop=True)

    # Attribute detections to local days and keep the configured label window.
    local_date = local_time.dt.date
    in_window = (local_date >= window_start) & (local_date <= window_end)
    outside = ~in_window
    stats["rows_outside_local_window"] = int(outside.sum())
    if outside.any():
        stats["outside_local_date_counts"] = {
            str(key): int(value)
            for key, value in local_date.loc[outside].value_counts().sort_index().items()
        }
        df = df.loc[in_window].reset_index(drop=True)
        utc_time = utc_time.loc[in_window].reset_index(drop=True)
        local_time = local_time.loc[in_window].reset_index(drop=True)
        cells = cells.loc[in_window].reset_index(drop=True)
        local_date = local_date.loc[in_window].reset_index(drop=True)

    points = pd.DataFrame(
        {
            "h3_cell": cells.astype("string"),
            "local_date": local_date,
            "local_time": local_time,
            "utc_time": utc_time,
            "lat": df["latitude"].astype("float64"),
            "lon": df["longitude"].astype("float64"),
            "frp": df["frp"].astype("float64"),
            "satellite": df["satellite"].astype("string"),
            "state": df["state"].astype("string"),
            "municipality": df["municipality"].astype("string"),
            "biome": df["biome"].astype("string"),
            "days_without_rain": df["days_without_rain"].astype("float64"),
            "precipitation_mm": df["precipitation_mm"].astype("float64"),
            "fire_risk": df["fire_risk"].astype("float64"),
            "source_year": pd.Series(
                [int(source_year)] * len(df), index=df.index, dtype="int16"
            ),
        }
    )
    stats["rows_retained"] = int(len(points))
    stats["rows_missing_frp"] = int(points["frp"].isna().sum())
    stats["rows_negative_frp"] = int((points["frp"] < 0).sum())
    return points[list(POINTS_COLUMNS)], stats


def _empty_cell_day_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "h3_cell": pd.Series([], dtype="string"),
            "local_date": pd.Series([], dtype="object"),
            "n_detections": pd.Series([], dtype="int64"),
            "n_frp_valid": pd.Series([], dtype="int64"),
            "frp_sum": pd.Series([], dtype="float64"),
            "frp_max": pd.Series([], dtype="float64"),
            "frp_mean": pd.Series([], dtype="float64"),
            "n_satellites": pd.Series([], dtype="int64"),
            "satellites": pd.Series([], dtype="string"),
            "first_detection_local": pd.Series(
                [], dtype="datetime64[us, America/Cuiaba]"
            ),
            "last_detection_local": pd.Series(
                [], dtype="datetime64[us, America/Cuiaba]"
            ),
        }
    )


def aggregate_cell_day(
    points: pd.DataFrame,
    grid_cells: set[str] | None = None,
) -> pd.DataFrame:
    """Aggregate detections to one row per (H3 cell, local date).

    FRP aggregates use only detections with a valid FRP. When a cell-day has
    no FRP-bearing detection (``n_frp_valid == 0``), ``frp_sum`` is 0.0 (the
    sum of an empty set, so dense numeric pipelines get a finite value) while
    ``frp_max`` and ``frp_mean`` are NaN; ``n_frp_valid`` records how many
    detections contributed. ``frp_sum`` therefore means "sum over FRP-bearing
    detections", not "sum over all detections".
    """
    if points.empty:
        return _empty_cell_day_frame()

    grouped = points.groupby(["h3_cell", "local_date"], sort=True)
    cell_day = pd.DataFrame(
        {
            "n_detections": grouped.size(),
            "n_frp_valid": grouped["frp"].count(),
            "frp_sum": grouped["frp"].sum(),
            "frp_max": grouped["frp"].max(),
            "frp_mean": grouped["frp"].mean(),
            "n_satellites": grouped["satellite"].nunique(),
            "satellites": grouped["satellite"].agg(
                lambda values: "|".join(sorted({str(v) for v in values.dropna()}))
            ),
            "first_detection_local": grouped["local_time"].min(),
            "last_detection_local": grouped["local_time"].max(),
        }
    ).reset_index()
    cell_day = cell_day[list(CELL_DAY_COLUMNS)]
    cell_day = cell_day.sort_values(["h3_cell", "local_date"]).reset_index(drop=True)

    if grid_cells is not None:
        unknown = set(cell_day["h3_cell"]) - set(grid_cells)
        if unknown:
            raise ValueError(
                f"{len(unknown)} cell-day H3 cells are not in the pilot grid, e.g. {sorted(unknown)[:3]}"
            )
    return cell_day


def _write_parquet_atomic(frame: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_parquet(tmp, index=False, compression="zstd")
    tmp.replace(path)
    return path


def write_fire_tables(
    points: pd.DataFrame, cell_day: pd.DataFrame, cfg: dict[str, Any]
) -> dict[str, Path]:
    """Write both parquet tables atomically to the configured paths."""
    paths = fire_output_paths(cfg)
    _write_parquet_atomic(points, paths["fire_points"])
    _write_parquet_atomic(cell_day, paths["fire_cell_day"])
    LOGGER.info("[write] %s (%d rows)", paths["fire_points"], len(points))
    LOGGER.info("[write] %s (%d rows)", paths["fire_cell_day"], len(cell_day))
    return paths


# ---------------------------------------------------------------------------
# Sanity checks and reporting
# ---------------------------------------------------------------------------


def _share_table(series: pd.Series, name: str = "n") -> pd.DataFrame:
    """Return counts and percentage shares of a Series, sorted by count."""
    counts = series.value_counts(dropna=False)
    table = pd.DataFrame({name: counts.astype("int64")})
    table["share_pct"] = (table[name] / table[name].sum() * 100.0).round(2)
    return table


def build_sanity_report(cfg: dict[str, Any], result: FireIngestResult) -> dict[str, Any]:
    """Compute the sanity-check report for the ingested fire tables."""
    points = result.points
    cell_day = result.cell_day
    grid = result.grid
    resolution = int(cfg["h3"]["resolution"])
    bbox = [float(v) for v in cfg["aoi"]["bbox_wgs84"]]
    min_lon, min_lat, max_lon, max_lat = bbox
    window_start, window_end = _parse_local_window(cfg)
    tz = str(cfg["time"].get("timezone", DEFAULT_LOCAL_TIMEZONE))
    grid_cells = set(grid["h3_cell"])
    n_cells = int(len(grid))

    all_dates = pd.date_range(window_start, window_end, freq="D")
    n_days = int(len(all_dates))
    total_grid_days = n_cells * n_days

    report: dict[str, Any] = {
        "inputs": {
            "project_root": str(cfg["paths"].get("root", "")),
            "aoi_name": str(cfg["aoi"]["name"]),
            "bbox": bbox,
            "h3_resolution": resolution,
            "timezone": tz,
            "label_window": [window_start.isoformat(), window_end.isoformat()],
            "local_days": n_days,
            "years_requested": list(result.years_requested),
            "years_ingested": list(result.years_ingested),
            "missing_years": list(result.missing_years),
            "grid_path": str(grid_path(cfg)),
            "grid_cells": n_cells,
        },
        "archives": list(result.archives),
        "year_stats": list(result.year_stats),
    }

    # ---- points -----------------------------------------------------------
    local_date_dt = pd.to_datetime(points["local_date"])
    utc_date = points["utc_time"].dt.tz_localize(None).dt.normalize()
    wall_offset_hours = (
        points["local_time"].dt.tz_localize(None) - points["utc_time"].dt.tz_localize(None)
    ).dt.total_seconds() / 3600.0
    key_columns = ["lat", "lon", "utc_time", "satellite"]

    points_report: dict[str, Any] = {
        "rows": int(len(points)),
        "unique_cells": int(points["h3_cell"].nunique()),
        "unique_municipalities": int(points["municipality"].nunique(dropna=True)),
        "unique_states": int(points["state"].nunique(dropna=True)),
        "unique_biomes": int(points["biome"].nunique(dropna=True)),
        "unique_satellites": int(points["satellite"].nunique()),
        "utc_min": str(points["utc_time"].min()),
        "utc_max": str(points["utc_time"].max()),
        "local_min": str(points["local_time"].min()),
        "local_max": str(points["local_time"].max()),
        "local_date_min": str(points["local_date"].min()),
        "local_date_max": str(points["local_date"].max()),
        "lat_min": float(points["lat"].min()),
        "lat_max": float(points["lat"].max()),
        "lon_min": float(points["lon"].min()),
        "lon_max": float(points["lon"].max()),
        "by_source_year": _share_table(
            points["source_year"].astype("int64"), name="rows"
        ),
        "by_local_year": _share_table(
            pd.Series(local_date_dt.dt.year, name="local_year"), name="rows"
        ),
        "by_state": _share_table(points["state"], name="rows"),
        "by_biome": _share_table(points["biome"], name="rows"),
        "by_satellite": _share_table(points["satellite"], name="rows"),
        "by_family": _share_table(
            points["satellite"].map(satellite_family), name="rows"
        ),
    }

    family_by_year = pd.crosstab(
        points["source_year"], points["satellite"].map(satellite_family)
    )
    family_by_year = family_by_year.reindex(
        columns=[f for f in _SATELLITE_FAMILY_ORDER if f in family_by_year.columns],
        fill_value=0,
    )
    satellite_by_year = pd.crosstab(points["source_year"], points["satellite"])
    sat_order = points["satellite"].value_counts().index.tolist()
    satellite_by_year = satellite_by_year.reindex(columns=sat_order, fill_value=0)
    points_report["family_by_year"] = family_by_year
    points_report["satellite_by_year"] = satellite_by_year

    # FRP coverage: overall, by satellite, and by source year.
    frp_by_satellite = points.groupby("satellite")["frp"].agg(
        n="size", n_frp="count", frp_mean="mean", frp_max="max"
    )
    frp_by_satellite["frp_sum"] = points.groupby("satellite")["frp"].sum(min_count=1)
    frp_by_satellite["n_frp_missing"] = (
        frp_by_satellite["n"] - frp_by_satellite["n_frp"]
    )
    frp_by_satellite["frp_missing_pct"] = (
        frp_by_satellite["n_frp_missing"] / frp_by_satellite["n"] * 100.0
    ).round(1)
    frp_by_satellite["share_pct"] = (
        frp_by_satellite["n"] / max(len(points), 1) * 100.0
    ).round(2)
    frp_by_satellite["family"] = [satellite_family(s) for s in frp_by_satellite.index]
    frp_by_satellite = frp_by_satellite[
        [
            "n",
            "share_pct",
            "family",
            "n_frp",
            "n_frp_missing",
            "frp_missing_pct",
            "frp_mean",
            "frp_max",
            "frp_sum",
        ]
    ].sort_values("n", ascending=False)
    points_report["frp_by_satellite"] = frp_by_satellite

    frp_by_year = points.groupby("source_year")["frp"].agg(n="size", n_frp="count")
    frp_by_year["n_frp_missing"] = frp_by_year["n"] - frp_by_year["n_frp"]
    frp_by_year["frp_missing_pct"] = (
        frp_by_year["n_frp_missing"] / frp_by_year["n"] * 100.0
    ).round(1)
    points_report["frp_by_year"] = frp_by_year

    frp_missing_matrix = (
        points.assign(frp_missing=points["frp"].isna())
        .pivot_table(
            index="satellite",
            columns="source_year",
            values="frp_missing",
            aggfunc="sum",
            fill_value=0,
        )
        .reindex(sat_order)
        .astype("int64")
    )
    points_report["frp_missing_by_satellite_year"] = frp_missing_matrix
    points_report["frp_negative_rows"] = int((points["frp"] < 0).sum())
    points_report["frp_negative_values"] = sorted(
        {round(float(v), 2) for v in points.loc[points["frp"] < 0, "frp"].unique()}
    )
    points_report["frp_negative_by_year"] = {
        str(int(year)): int(count)
        for year, count in points.loc[points["frp"] < 0, "source_year"]
        .value_counts()
        .sort_index()
        .items()
    }
    points_report["frp_min"] = float(points["frp"].min())
    points_report["frp_max"] = float(points["frp"].max())

    missing = pd.DataFrame(
        {
            "n_missing": [int(points[c].isna().sum()) for c in POINTS_COLUMNS],
            "pct_missing": [
                round(float(points[c].isna().mean() * 100.0), 3) for c in POINTS_COLUMNS
            ],
        },
        index=list(POINTS_COLUMNS),
    )
    points_report["missing"] = missing

    non_default_offset = wall_offset_hours != -4.0
    points_report["time_conversion"] = {
        "wall_clock_offset_hours": sorted(
            {round(float(v), 2) for v in wall_offset_hours.unique()}
        ),
        "rows_local_date_differs_from_utc_date": int((local_date_dt != utc_date).sum()),
        "rows_local_year_differs_from_utc_year": int(
            (local_date_dt.dt.year != points["utc_time"].dt.year).sum()
        ),
        "rows_non_utc_minus4_offset": int(non_default_offset.sum()),
        "non_utc_minus4_offsets": sorted(
            {round(float(v), 2) for v in wall_offset_hours[non_default_offset].unique()}
        ),
        "non_utc_minus4_date_min": (
            str(points.loc[non_default_offset, "local_date"].min())
            if non_default_offset.any()
            else None
        ),
        "non_utc_minus4_date_max": (
            str(points.loc[non_default_offset, "local_date"].max())
            if non_default_offset.any()
            else None
        ),
        "local_time_roundtrip_to_utc_ok": bool(
            (points["local_time"].dt.tz_convert(UTC) == points["utc_time"]).all()
        ),
    }
    points_report["duplicates"] = {
        "source_exact_duplicates_removed": int(
            sum(int(s.get("rows_duplicate_exact", 0)) for s in result.year_stats)
        ),
        "output_exact_duplicate_rows": int(
            points.duplicated(subset=list(POINTS_COLUMNS), keep=False).sum()
        ),
        "output_key_duplicate_rows_lat_lon_utc_sat": int(
            points.duplicated(subset=key_columns, keep=False).sum()
        ),
    }
    points_report["outside_bbox_rows"] = int(
        (
            (points["lat"] < min_lat)
            | (points["lat"] > max_lat)
            | (points["lon"] < min_lon)
            | (points["lon"] > max_lon)
        ).sum()
    )
    points_report["outside_label_window_rows"] = int(
        ((local_date_dt.dt.date < window_start) | (local_date_dt.dt.date > window_end)).sum()
    )
    report["points"] = points_report

    # ---- cell-day ---------------------------------------------------------
    cell_day_year = pd.to_datetime(cell_day["local_date"]).dt.year
    days_by_year = pd.Series(all_dates.year, name="local_days").value_counts().sort_index()
    positive_by_year = cell_day_year.value_counts().sort_index()
    active_by_year = cell_day.groupby(cell_day_year)["h3_cell"].nunique()
    by_year = pd.DataFrame(
        {
            "local_days": days_by_year.astype("int64"),
            "grid_days": (days_by_year * n_cells).astype("int64"),
        }
    )
    by_year["ingested"] = by_year.index.isin(set(result.years_ingested))
    by_year["active_cells"] = (
        active_by_year.reindex(by_year.index).fillna(0).astype("int64")
    )
    by_year["positive_cell_days"] = (
        positive_by_year.reindex(by_year.index).fillna(0).astype("int64")
    )
    by_year["positive_rate_pct"] = (
        by_year["positive_cell_days"] / by_year["grid_days"] * 100.0
    ).round(3)

    n_positive = int(len(cell_day))
    covered_mask = by_year["ingested"]
    covered_days = int(by_year.loc[covered_mask, "local_days"].sum())
    covered_grid_days = int(by_year.loc[covered_mask, "grid_days"].sum())
    covered_positive = int(by_year.loc[covered_mask, "positive_cell_days"].sum())
    cell_day_report: dict[str, Any] = {
        "rows": n_positive,
        "total_grid_days": int(total_grid_days),
        "positive_cell_days": n_positive,
        "positive_rate_pct": round(n_positive / max(total_grid_days, 1) * 100.0, 3),
        "covered_local_days": covered_days,
        "covered_grid_days": covered_grid_days,
        "covered_positive_cell_days": covered_positive,
        "covered_positive_rate_pct": round(
            covered_positive / max(covered_grid_days, 1) * 100.0, 3
        ),
        "active_cells": int(points["h3_cell"].nunique()),
        "grid_cells": n_cells,
        "active_cell_share_pct": round(
            points["h3_cell"].nunique() / max(n_cells, 1) * 100.0, 2
        ),
        "by_year": by_year,
        "n_detections_sum": int(cell_day["n_detections"].sum()),
        "n_detections_max": int(cell_day["n_detections"].max())
        if n_positive
        else 0,
        "n_detections_mean": round(float(cell_day["n_detections"].mean()), 2)
        if n_positive
        else 0.0,
        "n_detections_median": float(cell_day["n_detections"].median())
        if n_positive
        else 0.0,
        "n_frp_valid_sum": int(cell_day["n_frp_valid"].sum()),
        "frp_sum_total": round(float(cell_day["frp_sum"].sum()), 2)
        if n_positive
        else 0.0,
        "frp_max": float(cell_day["frp_max"].max()) if n_positive else float("nan"),
        "n_satellites_min": int(cell_day["n_satellites"].min()) if n_positive else 0,
        "n_satellites_max": int(cell_day["n_satellites"].max()) if n_positive else 0,
        "n_satellites_mean": round(float(cell_day["n_satellites"].mean()), 2)
        if n_positive
        else 0.0,
        "cell_days_without_frp": int((cell_day["n_frp_valid"] == 0).sum()),
        "cell_days_partial_frp": int(
            (
                (cell_day["n_frp_valid"] > 0)
                & (cell_day["n_frp_valid"] < cell_day["n_detections"])
            ).sum()
        ),
        "cell_days_full_frp": int(
            (cell_day["n_frp_valid"] == cell_day["n_detections"]).sum()
        ),
    }
    report["cell_day"] = cell_day_report

    # ---- reconciliation checks -------------------------------------------
    retained_sum = int(sum(int(s.get("rows_retained", 0)) for s in result.year_stats))
    checks: dict[str, bool] = {
        "points_rows_equal_cell_day_n_detections_sum": bool(
            int(cell_day["n_detections"].sum()) == len(points)
        ),
        "points_frp_count_equal_cell_day_n_frp_valid_sum": bool(
            int(cell_day["n_frp_valid"].sum()) == int(points["frp"].notna().sum())
        ),
        "all_points_in_grid": bool(points["h3_cell"].isin(grid_cells).all()),
        "all_cell_day_cells_in_grid": bool(cell_day["h3_cell"].isin(grid_cells).all()),
        "all_points_in_aoi_bbox": bool(
            points["lat"].between(min_lat, max_lat).all()
            and points["lon"].between(min_lon, max_lon).all()
        ),
        "all_points_in_label_window": bool(
            (local_date_dt.dt.date >= window_start).all()
            and (local_date_dt.dt.date <= window_end).all()
        ),
        "cell_day_keys_unique": bool(
            not cell_day.duplicated(subset=["h3_cell", "local_date"]).any()
        ),
        "n_satellites_between_1_and_distinct_satellites": bool(
            cell_day["n_satellites"].between(1, points["satellite"].nunique()).all()
        ),
        "n_detections_at_least_one": bool((cell_day["n_detections"] >= 1).all()),
        "local_time_roundtrip_to_utc": bool(
            (points["local_time"].dt.tz_convert(UTC) == points["utc_time"]).all()
        ),
        "local_date_matches_local_time": bool(
            (local_date_dt == points["local_time"].dt.tz_localize(None).dt.normalize()).all()
        ),
        "points_source_years_within_ingested_years": bool(
            set(points["source_year"].unique()) <= set(result.years_ingested)
        ),
        "year_retained_counts_sum_to_points_rows": bool(retained_sum == len(points)),
        "active_cells_equal_points_and_cell_day_cells": bool(
            points["h3_cell"].nunique() == cell_day["h3_cell"].nunique()
        ),
        "frp_sum_zero_when_no_valid_frp": bool(
            (cell_day.loc[cell_day["n_frp_valid"] == 0, "frp_sum"] == 0.0).all()
        ),
        "source_years_cover_requested_ingested": bool(
            set(points["source_year"].unique()) == set(result.years_ingested)
        ),
        "grid_cell_count_matches_grid_table": bool(n_cells == len(grid_cells)),
    }
    report["checks"] = checks
    report["check_failures"] = [name for name, ok in checks.items() if not ok]

    warnings: list[str] = []
    if points_report["frp_negative_rows"]:
        warnings.append(
            f"{points_report['frp_negative_rows']} source detections have a negative FRP "
            f"(values {points_report['frp_negative_values']} MW in source year(s) "
            f"{sorted(points_report['frp_negative_by_year'])}); kept as published and "
            "included in the FRP aggregates."
        )
    if result.missing_years:
        warnings.append(
            f"source years {result.missing_years} were unavailable; the tables cover only "
            f"{result.years_ingested} and the 'all grid-days' denominator still spans the "
            "configured label window (see the covered-window note)."
        )
    report["warnings"] = warnings
    return report


def _describe_outputs(
    paths: dict[str, Path], points: pd.DataFrame, cell_day: pd.DataFrame
) -> dict[str, Any]:
    descriptions: dict[str, Any] = {}
    for key, path in paths.items():
        frame = points if key == "fire_points" else cell_day
        descriptions[key] = {
            "path": str(path),
            "rows": int(len(frame)),
            "bytes": int(Path(path).stat().st_size),
            "sha256": sha256_file(path),
        }
    return descriptions


def format_sanity_report(report: dict[str, Any]) -> str:
    """Render the sanity report as plain text for the console/log."""
    inputs = report["inputs"]
    points = report["points"]
    cell_day = report["cell_day"]
    lines: list[str] = []
    add = lines.append

    def fmt_int(value: Any) -> str:
        try:
            return f"{int(value):,}"
        except (TypeError, ValueError):
            return str(value)

    add("=" * 78)
    add("INPE BDQueimadas fire ingestion -- sanity checks")
    add("=" * 78)
    add(
        f"AOI: {inputs['aoi_name']}  bbox={inputs['bbox']}  H3 res={inputs['h3_resolution']}"
    )
    add(
        f"Timezone: {inputs['timezone']}  local label window: "
        f"{inputs['label_window'][0]} .. {inputs['label_window'][1]} "
        f"({inputs['local_days']:,} local days)"
    )
    add(f"Grid: {inputs['grid_cells']:,} H3 cells  ({inputs['grid_path']})")
    add(f"Years requested: {inputs['years_requested']}")
    add(f"Years ingested:  {inputs['years_ingested']}")
    add(f"Missing years:   {inputs['missing_years'] or 'none'}")

    add("")
    add("-- Source archives (cached under data/raw/fire) --")
    for entry in report["archives"]:
        add(
            f"  {entry['year']}: {entry['filename']}  {_human_bytes(entry['bytes'])}  "
            f"sha256={str(entry['sha256'])[:16]}...  status={entry['status']}  "
            f"src_last_modified={entry.get('source_last_modified') or 'n/a'}"
        )

    add("")
    add("-- Raw scan and filters by source year (AOI = bbox) --")
    raw = pd.DataFrame(report["year_stats"])
    if not raw.empty:
        raw_view = raw[
            [
                "year",
                "rows_scanned",
                "rows_in_bbox",
                "rows_duplicate_exact",
                "rows_retained",
                "rows_not_in_grid",
                "rows_outside_local_window",
                "rows_invalid_time",
            ]
        ].copy()
        raw_view.columns = [
            "year",
            "rows_scanned",
            "aoi_bbox",
            "exact_dups_removed",
            "retained",
            "not_in_grid",
            "outside_window",
            "invalid_time",
        ]
        add(raw_view.to_string(index=False))
        add(
            "  TOTALS: "
            f"scanned={fmt_int(raw['rows_scanned'].sum())}  "
            f"AOI_bbox={fmt_int(raw['rows_in_bbox'].sum())}  "
            f"exact_dups_removed={fmt_int(raw['rows_duplicate_exact'].sum())}  "
            f"retained={fmt_int(raw['rows_retained'].sum())}  "
            f"not_in_grid={fmt_int(raw['rows_not_in_grid'].sum())}  "
            f"outside_window={fmt_int(raw['rows_outside_local_window'].sum())}  "
            f"invalid_time={fmt_int(raw['rows_invalid_time'].sum())}"
        )
        add(
            "  Source QA (AOI rows before grid/time filters): "
            f"missing_coords={fmt_int(raw['rows_missing_coords'].sum())}  "
            f"non_Brazil={fmt_int(raw['rows_country_not_brasil'].sum())}  "
            f"industrial_flag_nonzero={fmt_int(raw['rows_industrial_flag_nonzero'].sum())}  "
            f"missing_satellite={fmt_int(raw['rows_missing_satellite'].sum())}  "
            f"sentinel_-999_masked: days_without_rain={fmt_int(raw['rows_sentinel_days_without_rain'].sum())}, "
            f"precipitation_mm={fmt_int(raw['rows_sentinel_precipitation_mm'].sum())}, "
            f"fire_risk={fmt_int(raw['rows_sentinel_fire_risk'].sum())}"
        )

    add("")
    add("-- fire_points.parquet --")
    add(f"  rows: {fmt_int(points['rows'])}")
    add(
        f"  unique cells: {points['unique_cells']:,} / {inputs['grid_cells']:,} grid cells; "
        f"satellites: {points['unique_satellites']}; states: {points['unique_states']}; "
        f"municipalities: {points['unique_municipalities']}; biomes: {points['unique_biomes']}"
    )
    add(f"  UTC range:   {points['utc_min']}  ..  {points['utc_max']}")
    add(f"  local range: {points['local_min']}  ..  {points['local_max']}")
    add(
        f"  local dates: {points['local_date_min']}  ..  {points['local_date_max']}  "
        f"(outside window: {points['outside_label_window_rows']})"
    )
    add(
        f"  lat range: [{points['lat_min']:.6f}, {points['lat_max']:.6f}]  "
        f"lon range: [{points['lon_min']:.6f}, {points['lon_max']:.6f}]  "
        f"(outside bbox: {points['outside_bbox_rows']})"
    )
    conv = points["time_conversion"]
    add(
        f"  UTC->{inputs['timezone']} wall-clock offset(s): {conv['wall_clock_offset_hours']} h; "
        f"local_date differs from UTC date for {fmt_int(conv['rows_local_date_differs_from_utc_date'])} rows "
        f"({conv['rows_local_date_differs_from_utc_date'] / max(points['rows'], 1) * 100:.2f}%); "
        f"local year differs for {fmt_int(conv['rows_local_year_differs_from_utc_year'])} rows; "
        f"roundtrip OK: {conv['local_time_roundtrip_to_utc_ok']}"
    )
    if conv["rows_non_utc_minus4_offset"]:
        add(
            f"  Note: {fmt_int(conv['rows_non_utc_minus4_offset'])} rows fall in a non-UTC-4 offset period "
            f"({conv['non_utc_minus4_offsets']} h, IANA DST in early 2019; local dates "
            f"{conv['non_utc_minus4_date_min']} .. {conv['non_utc_minus4_date_max']}); conversion uses IANA tzdata."
        )
    dups = points["duplicates"]
    add(
        f"  duplicates: {dups['source_exact_duplicates_removed']} exact source rows removed before H3; "
        f"exact duplicate rows in output: {dups['output_exact_duplicate_rows']}; "
        f"duplicate (lat, lon, utc_time, satellite) rows: {dups['output_key_duplicate_rows_lat_lon_utc_sat']}"
    )

    add("")
    add("  Rows by source year:")
    add(points["by_source_year"].to_string())
    add("")
    add("  Rows by state:")
    add(points["by_state"].to_string())
    add("")
    add("  Rows by biome:")
    add(points["by_biome"].to_string())
    add("")
    add("  Rows by satellite (all detections kept):")
    sat_table = points["by_satellite"].copy()
    sat_table["family"] = [satellite_family(s) for s in sat_table.index]
    add(sat_table[["rows", "share_pct", "family"]].to_string())
    add("")
    add("  Rows by satellite family:")
    add(points["by_family"].to_string())
    add("")
    add("  Satellite mix by source year (counts; rows = source year):")
    family_year = points["family_by_year"].copy()
    family_year.index.name = "year"
    add(family_year.to_string())
    add("  Full satellite x source-year count matrix:")
    satellite_year = points["satellite_by_year"].copy()
    satellite_year.index.name = "year"
    add(satellite_year.to_string())

    add("")
    add("  Missing values in fire_points (columns with any missing):")
    missing = points["missing"]
    missing_nonzero = missing[missing["n_missing"] > 0]
    if missing_nonzero.empty:
        add("    none")
    else:
        add(missing_nonzero.to_string())
        clean = [c for c in missing.index if missing.loc[c, "n_missing"] == 0]
        add(f"    zero missing in: {', '.join(clean)}")
    add(
        f"  FRP: valid={fmt_int(points['frp_by_satellite']['n_frp'].sum())}, "
        f"missing={fmt_int(points['frp_by_satellite']['n_frp_missing'].sum())} "
        f"of {fmt_int(points['rows'])}; range=[{points['frp_min']:.1f}, "
        f"{points['frp_max']:.1f}] MW; negative={points['frp_negative_rows']}"
        + (
            f" ({points['frp_negative_values']} MW, kept as published)"
            if points["frp_negative_rows"]
            else ""
        )
    )
    add("  FRP availability by satellite (n_frp_missing / n):")
    add(points["frp_by_satellite"].to_string())
    add("  FRP missing by source year:")
    add(points["frp_by_year"].to_string())
    add("  FRP missing counts by satellite x source year:")
    add(points["frp_missing_by_satellite_year"].to_string())

    add("")
    add("-- fire_cell_day.parquet (positive cell-days only) --")
    add(f"  rows (positive cell-days): {fmt_int(cell_day['positive_cell_days'])}")
    add(
        f"  total grid-days: {fmt_int(cell_day['total_grid_days'])} "
        f"= {inputs['grid_cells']:,} cells x {inputs['local_days']:,} local days"
    )
    add(
        f"  positive rate: {cell_day['positive_rate_pct']:.3f}% of all grid-days"
    )
    add(
        f"  active cells: {cell_day['active_cells']:,} / {cell_day['grid_cells']:,} "
        f"({cell_day['active_cell_share_pct']:.2f}%)"
    )
    add("  Positive cell-days vs total grid-days by local year:")
    by_year = cell_day["by_year"].copy()
    by_year.index.name = "year"
    add(by_year.to_string())
    add(
        f"  TOTAL: {fmt_int(cell_day['positive_cell_days'])} positive cell-days / "
        f"{fmt_int(cell_day['total_grid_days'])} grid-days = {cell_day['positive_rate_pct']:.3f}%"
    )
    if cell_day["covered_grid_days"] != cell_day["total_grid_days"]:
        add(
            "  Note: not all local years were ingested; covered window = "
            f"{cell_day['covered_local_days']:,} local days / "
            f"{fmt_int(cell_day['covered_grid_days'])} grid-days, positive rate = "
            f"{cell_day['covered_positive_rate_pct']:.3f}% "
            f"({fmt_int(cell_day['covered_positive_cell_days'])} positive cell-days)"
        )
    add(
        f"  n_detections per positive cell-day: sum={fmt_int(cell_day['n_detections_sum'])}, "
        f"max={fmt_int(cell_day['n_detections_max'])}, mean={cell_day['n_detections_mean']}, "
        f"median={cell_day['n_detections_median']}"
    )
    add(
        f"  FRP: sum over valid detections={cell_day['frp_sum_total']:,.1f} MW, max={cell_day['frp_max']:.1f} MW; "
        f"cell-days with FRP: full={fmt_int(cell_day['cell_days_full_frp'])}, "
        f"partial={fmt_int(cell_day['cell_days_partial_frp'])}, "
        f"none={fmt_int(cell_day['cell_days_without_frp'])}"
    )
    add(
        "  FRP semantics: frp_sum/frp_max/frp_mean use only valid-FRP detections; when "
        "n_frp_valid=0, frp_sum=0.0 while frp_max and frp_mean are NaN (see n_frp_valid)."
    )
    add(
        f"  n_satellites per cell-day: min={cell_day['n_satellites_min']}, "
        f"max={cell_day['n_satellites_max']}, mean={cell_day['n_satellites_mean']}"
    )

    add("")
    add("-- Reconciliation checks --")
    for name, ok in report["checks"].items():
        add(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    if report.get("check_failures"):
        add(f"  FAILED CHECKS: {report['check_failures']}")
    for warning in report.get("warnings", []):
        add(f"  WARNING: {warning}")

    outputs = report.get("outputs") or {}
    if outputs:
        add("")
        add("-- Output files --")
        for key, info in outputs.items():
            add(
                f"  {key}: {info['path']}  rows={fmt_int(info['rows'])}  "
                f"bytes={fmt_int(info['bytes'])}  sha256={info['sha256'][:16]}..."
            )
    else:
        add("")
        add("-- No output files written (dry run) --")

    if inputs["missing_years"]:
        add("")
        add("!! WARNING: missing source years, results cover only " + str(inputs["years_ingested"]))
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def _load_grid(cfg: dict[str, Any]) -> pd.DataFrame:
    path = grid_path(cfg)
    if not path.exists():
        raise FileNotFoundError(
            f"Pilot H3 grid not found at {path}. Run scripts/00_build_h3_grid.py first."
        )
    grid = pd.read_parquet(path, columns=["h3_cell", "h3_res", "lat", "lon"])
    if grid["h3_cell"].isna().any() or grid["h3_cell"].duplicated().any():
        raise ValueError(f"Grid {path} contains missing or duplicated h3_cell values.")
    expected_res = int(cfg["h3"]["resolution"])
    found_res = sorted({int(v) for v in grid["h3_res"].dropna().unique()})
    if found_res != [expected_res]:
        raise ValueError(
            f"Grid {path} has H3 resolutions {found_res}, expected [{expected_res}]."
        )
    return grid


def run_ingest(
    cfg: dict[str, Any],
    years: Iterable[int] | None = None,
    refresh: bool = False,
    write: bool = True,
    chunksize: int = 500_000,
    allow_download: bool = True,
    session: requests.Session | None = None,
) -> FireIngestResult:
    """Run the full INPE fire ingestion and return the tables and report.

    Parameters
    ----------
    cfg:
        Configuration dictionary returned by :func:`h3wildfire.config.load_config`.
    years:
        Source years to ingest; defaults to ``cfg['labels']['years']``.
    refresh:
        Re-download cached annual archives instead of reusing them.
    write:
        Write the two parquet tables (otherwise a dry run).
    chunksize:
        Number of CSV rows read per streamed chunk.
    allow_download:
        When ``False``, only valid cached archives are used.
    session:
        Optional ``requests.Session`` (useful for tests).
    """
    years_requested = _resolve_years(cfg, years)
    resolution = int(cfg["h3"]["resolution"])
    bbox = [float(v) for v in cfg["aoi"]["bbox_wgs84"]]
    tz = str(cfg["time"].get("timezone", DEFAULT_LOCAL_TIMEZONE))
    window_start, window_end = _parse_local_window(cfg)
    if tz != DEFAULT_LOCAL_TIMEZONE:
        LOGGER.warning(
            "Config timezone is %r (expected %r); times are converted with the config value.",
            tz,
            DEFAULT_LOCAL_TIMEZONE,
        )

    grid = _load_grid(cfg)
    grid_cells = set(grid["h3_cell"].astype(str))
    LOGGER.info(
        "[fire] grid: %d H3 res-%d cells from %s", len(grid), resolution, grid_path(cfg)
    )

    raw_dir = Path(cfg["paths"]["raw_fire"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    for path in fire_output_paths(cfg).values():
        path.parent.mkdir(parents=True, exist_ok=True)

    entries, missing_years = download_archives(
        cfg,
        years_requested,
        refresh=refresh,
        allow_download=allow_download,
        session=session,
    )
    if not entries:
        raise RuntimeError(
            "No INPE archives available for the requested years "
            f"{years_requested}; missing={missing_years}. See {manifest_path(cfg)}."
        )

    points_parts: list[pd.DataFrame] = []
    year_stats: list[dict[str, Any]] = []
    archives: list[dict[str, Any]] = []
    for entry in sorted(entries, key=lambda item: int(item["year"])):
        year = int(entry["year"])
        zip_path = raw_dir / entry["filename"]
        raw, scan_stats = read_aoi_detections(zip_path, bbox, chunksize=chunksize)
        points_year, prep_stats = prepare_points(raw, year, cfg, grid_cells)
        del raw
        year_stats.append(
            {
                "year": year,
                "archive_bytes": int(entry["bytes"]),
                "archive_sha256": entry["sha256"],
                **scan_stats,
                **prep_stats,
            }
        )
        archives.append(entry)
        points_parts.append(points_year)
        LOGGER.info(
            "[fire] %d: scanned=%s AOI_bbox=%s exact_dups=%s in_grid=%s "
            "outside_window=%s retained=%s",
            year,
            f"{scan_stats['rows_scanned']:,}",
            f"{scan_stats['rows_in_bbox']:,}",
            f"{scan_stats['rows_duplicate_exact']:,}",
            f"{prep_stats['rows_not_in_grid']:,}",
            f"{prep_stats['rows_outside_local_window']:,}",
            f"{prep_stats['rows_retained']:,}",
        )

    points = pd.concat(points_parts, ignore_index=True) if points_parts else _empty_points_frame()
    del points_parts
    points = points[list(POINTS_COLUMNS)]
    points = points.sort_values(
        ["local_time", "h3_cell", "satellite", "lat", "lon"], kind="mergesort"
    ).reset_index(drop=True)

    cell_day = aggregate_cell_day(points, grid_cells)

    years_ingested = sorted(int(entry["year"]) for entry in archives)
    result = FireIngestResult(
        points=points,
        cell_day=cell_day,
        grid=grid,
        years_requested=years_requested,
        years_ingested=years_ingested,
        missing_years=sorted(int(year) for year in missing_years),
        archives=archives,
        year_stats=year_stats,
    )
    LOGGER.info(
        "[fire] built %s detections -> %s positive cell-days over %s grid-days "
        "(years: %s)",
        f"{len(points):,}",
        f"{len(cell_day):,}",
        f"{len(grid) * (window_end - window_start).days + len(grid):,}",
        years_ingested,
    )

    report = build_sanity_report(cfg, result)
    if report["check_failures"]:
        raise RuntimeError(
            "Sanity-check failures after ingestion: "
            + ", ".join(report["check_failures"])
        )

    if write:
        paths = write_fire_tables(points, cell_day, cfg)
        result.output_paths = {key: str(path) for key, path in paths.items()}
        report["outputs"] = _describe_outputs(paths, points, cell_day)
    result.report = report
    return result


__all__ = [
    "ArchiveInfo",
    "ArchiveUnavailable",
    "CELL_DAY_COLUMNS",
    "FireIngestResult",
    "INPE_LICENSE",
    "INPE_PROGRAM",
    "POINTS_COLUMNS",
    "aggregate_cell_day",
    "annual_zip_url",
    "build_sanity_report",
    "download_archives",
    "ensure_cached_archive",
    "fire_output_paths",
    "fire_zip_filename",
    "format_sanity_report",
    "grid_path",
    "list_available_archives",
    "load_manifest",
    "manifest_path",
    "prepare_points",
    "read_aoi_detections",
    "run_ingest",
    "satellite_family",
    "save_manifest",
    "sha256_file",
    "validate_archive",
    "write_fire_tables",
]
