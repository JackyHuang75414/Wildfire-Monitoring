# INPE BDQueimadas fire ingestion — notes and memo

**Task:** H3 Wildfire MVP, fire-data workstream (task-1)
**Date:** 2026-12-17 (data retrieved 2026-12-17T10:22:53Z–10:25:16Z)
**Scope:** all-satellite INPE active-fire detections 2019–2024, pilot AOI
`Pantanal_E` (`bbox = [-57.0, -18.0, -55.0, -16.0]`), H3 resolution 6, local day
in `America/Cuiaba`.

This memo documents the source, the processing decisions, the resulting tables,
the sanity checks, and the caveats. The all-satellite outputs are the ones
described here; the reference-satellite label variant is a separate table
(`fire_cell_day_ref.parquet`) owned by the lead and is not produced by this
workstream.

---

## 1. Source and licence

| Item | Value |
|---|---|
| Source | INPE Programa Queimadas / BDQueimadas |
| Product | `focos_br_todos-sats` (all satellites, Brazil, annual) |
| Base URL | <https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/Brasil_todos_sats/> |
| Files used | `focos_br_todos-sats_2019.zip` … `focos_br_todos-sats_2024.zip` (one UTF-8 CSV per ZIP) |
| Licence | **CC BY-SA 4.0** (INPE FAQ item 46: free/open; attribution to Programa Queimadas/INPE, indicate modifications, share adaptations under the same licence; no INPE endorsement) |
| Citation (INPE FAQ item 36) | INPE. **Banco de Dados de queimadas**. Disponível em: <http://www.inpe.br/queimadas/bdqueimadas>. Acesso em: 17 dez. 2026. |
| Reference pages | FAQ: <https://data.inpe.br/queimadas/portal/faq/> (items 36, 42–46); active-fire data curation/governance document: <https://dataserver-coids.inpe.br/queimadas/queimadas/focos/documentos/Curadoria-Governanca-Dados-FocosFogoAtivo.pdf> |

All six requested annual archives were available (the directory listing
contained 28 archives, 1998–2025; only 2019–2024 were ingested, per
`labels.years`). **No year was missing or skipped.** No credentials or secrets
were used.

### 1.1 Source fields

CSV header (identical in all six files):

```
latitude,longitude,data_pas,satelite,pais,estado,municipio,bioma,
numero_dias_sem_chuva,precipitacao,risco_fogo,id_area_industrial,frp
```

* `data_pas` — satellite overpass date/time **in UTC** (INPE FAQ 43; the
  governance PDF states "Data e Horário de aquisição dos dados (UTC)" for
  `data_pas`). Format `YYYY-MM-DD HH:MM:SS`.
* `satelite` — satellite/sensor label (e.g. `GOES-16`, `NOAA-20`, `NPP-375`,
  `NPP-375D`, `AQUA_M-T`, `TERRA_M-M`, `METOP-B`, `MSG-03`).
* `latitude`, `longitude` — pixel-centre coordinates, WGS84 decimal degrees.
* `frp` — Fire Radiative Power in MW (INPE FAQ 42); **blank** for some
  satellites/years (see §5.2).
* `pais`, `estado`, `municipio`, `bioma` — GADM/IBGE reference layers as
  documented by INPE. All AOI rows are `pais = Brasil`.
* `numero_dias_sem_chuva`, `precipitacao`, `risco_fogo` — INPE context
  attributes; `-999` is INPE's invalid sentinel (masked to NaN here). These
  are carried for reference only, not used as labels or model inputs.
* `id_area_industrial` — all 0 in the AOI; not carried to the outputs.

### 1.2 Cached archive snapshot (SHA-256 pinned in `data/raw/fire/manifest.json`)

| Year | ZIP bytes | Uncompressed CSV bytes | SHA-256 | Source Last-Modified | Retrieved (UTC) |
|---:|---:|---:|---|---|---|
| 2019 | 65,814,921 | 455,668,392 | `83f426e8d33f6f2f637f74b2442714dbe37ce9aa371c3da235371cb76b8b14d3` | 2023-10-10 16:10 | 2026-12-17T10:22:53Z |
| 2020 | 80,803,782 | 583,991,075 | `2f5380da002cabfe0aea9c483591c6e028ab9e60b4b0e00bf0c0f5e6f3b4127b` | 2023-10-10 15:59 | 2026-12-17T10:23:13Z |
| 2021 | 68,934,895 | 497,936,448 | `0ee8a76a0555a9d0457d21a85387260f21738a847b1747a05fb010a3c0c090a9` | 2023-10-10 15:48 | 2026-12-17T10:23:54Z |
| 2022 | 72,703,007 | 517,954,313 | `3afd0610248a92d77de7410e95700eb3fc8bf22cf287ccec3f6069f27d15da51` | 2023-10-10 15:40 | 2026-12-17T10:24:25Z |
| 2023 | 70,978,124 | 515,106,560 | `0bae914f20997b4eaaf8537257097d473d41d80d8eafd20130f6ce3427ea5858` | 2024-05-03 09:33 | 2026-12-17T10:24:49Z |
| 2024 | 117,030,540 | 904,522,776 | `5a742d9be4224e6affc080fb95fc71d0d03eede48b3ccb136650df2158c90bc5` | 2025-06-06 10:23 | 2026-12-17T10:25:16Z |

Total cached: 476,265,269 bytes (~454 MiB) compressed, ~3.48 GB uncompressed,
31,129,944 data rows scanned. Cached files are re-hashed on every run and
re-downloaded if a hash differs from the manifest.

---

## 2. Deliverables (exact paths)

| Artefact | Path (relative to `Efrei/h3_wildfire`) | Rows | Bytes | SHA-256 |
|---|---|---:|---:|---|
| Point table | `data/interim/fire_points.parquet` | **568,444** | 7,437,911 | `126af1286cdd673874bbeb98085355d0667e84bd302e3cee3ff46c9bced51d96` |
| Cell-day label table | `data/processed/fire_cell_day.parquet` | **30,784** | 645,565 | `fee3db3d28a9d0e7fe565edc46745c8f518221b72124d4e065ec5a7840afda3f` |
| Raw cache | `data/raw/fire/focos_br_todos-sats_2019.zip` … `_2024.zip` | — | 476,265,269 | see §1.2 |
| Provenance manifest | `data/raw/fire/manifest.json` | — | — | — |
| Ingestion module | `src/h3wildfire/fire_data.py` | — | — | — |
| CLI entry point | `scripts/01_download_fire.py` | — | — | — |
| This memo | `docs/fire_ingest_notes.md` | — | — | — |

Output SHA-256 values correspond to the final files after the last run;
`--refresh` re-runs are byte-deterministic (same hashes).

### 2.1 `fire_points.parquet` schema (one row per retained detection)

Parquet physical types verified with `pyarrow`; sorted by `local_time`,
`h3_cell`, `satellite`, `lat`, `lon`.

| Column | Parquet type | Meaning |
|---|---|---|
| `h3_cell` | `large_string` | H3 resolution-6 cell containing (`lat`, `lon`); always in the grid |
| `local_date` | `date32` | Calendar date of `local_time` in `America/Cuiaba` (the label day) |
| `local_time` | `timestamp[us, tz=America/Cuiaba]` | `data_pas` converted from UTC to local time (timezone-aware) |
| `utc_time` | `timestamp[us, tz=UTC]` | `data_pas` as published (timezone-aware UTC) |
| `lat`, `lon` | `double`, `double` | WGS84 detection coordinates (inside the AOI bbox) |
| `frp` | `double` | Fire Radiative Power in MW; NaN where the source is blank |
| `satellite` | `large_string` | Trimmed source `satelite` label (17 distinct values) |
| `state` | `large_string` | Source `estado` (`MATO GROSSO`, `MATO GROSSO DO SUL`) |
| `municipality` | `large_string` | Source `municipio` (10 values) |
| `biome` | `large_string` | Source `bioma` (`Pantanal`, `Cerrado`) |
| `days_without_rain` | `double` | Source `numero_dias_sem_chuva`; `-999` → NaN |
| `precipitation_mm` | `double` | Source `precipitacao`; `-999` → NaN |
| `fire_risk` | `double` | Source `risco_fogo` (INPE 0–1 index); `-999` → NaN |
| `source_year` | `int16` | Annual archive year (equals local and UTC year for all retained rows) |

### 2.2 `fire_cell_day.parquet` schema (positive cell-days only)

One row per `(h3_cell, local_date)` with ≥ 1 detection; sorted by `h3_cell`,
`local_date`. Zero/negative cell-days are not stored; the full panel is
`1,273 cells × 2,192 local days = 2,790,416 grid-days` (2019-01-01 … 2024-12-31).

| Column | Parquet type | Meaning |
|---|---|---|
| `h3_cell` | `large_string` | H3 resolution-6 cell |
| `local_date` | `date32` | Local calendar day (`America/Cuiaba`) |
| `n_detections` | `int64` | All detections in the cell-day (all satellites, after exact-duplicate removal) |
| `n_frp_valid` | `int64` | Detections with a non-null FRP |
| `frp_sum` | `double` | Sum of valid FRP values (MW); **0.0 when `n_frp_valid == 0`** |
| `frp_max` | `double` | Max valid FRP (MW); NaN when `n_frp_valid == 0` |
| `frp_mean` | `double` | Mean valid FRP (MW); NaN when `n_frp_valid == 0` |
| `n_satellites` | `int64` | Number of distinct satellites in the cell-day (1–13) |
| `satellites` | `large_string` | Sorted distinct satellite labels joined by `|` |
| `first_detection_local` | `timestamp[us, tz=America/Cuiaba]` | Earliest detection local time |
| `last_detection_local` | `timestamp[us, tz=America/Cuiaba]` | Latest detection local time |

---

## 3. Method and decisions

1. **Download/caching.** Archives are streamed to the cache with a
   `Content-Length` check, validated as ZIPs containing exactly the expected
   `focos_br_todos-sats_<year>.csv`, hashed, and committed atomically from a
   `.part` file. A cached archive is reused only when its SHA-256 matches the
   manifest; otherwise it is re-downloaded. The source directory listing is
   parsed for availability and source Last-Modified dates. A missing/unavailable
   year is reported, recorded under `unavailable` in the manifest, and skipped
   while available years are processed (never triggered here: all 6 available).
2. **Memory-efficient parsing.** Each CSV (0.46–0.90 GB uncompressed) is
   streamed from the ZIP in 500,000-row chunks, reading only the 13 required
   columns, and filtered to the AOI bbox chunk by chunk. Only AOI rows are
   held in memory; the retained subset is 568,444 rows (~0.15% of scanned rows).
3. **Filters, in order.**
   * AOI bbox `[-57, -18, -55, -16]` (inclusive).
   * Exact duplicate source rows removed and counted — **17 rows** in 2020
     (17 pairs; all `NPP-375D`, 2020-07-23); 0 in other years. This is the only
     row-content filter besides the spatial/time scope; no satellite, FRP or
     quality filter is applied.
   * `data_pas` parsed as UTC; invalid times dropped and counted (0).
   * `h3.latlng_to_cell(lat, lon, 6)` (h3 4.5.1); keep only cells in
     `data/grid/Pantanal_E_res6_cells.parquet` (1,273 cells).
   * Keep `local_date` in the configured label window
     `[time.history_start, time.test_end] = 2019-01-01 … 2024-12-31`
     (outside-window rows: 0).
4. **AOI count and grid geometry.** The AOI bbox contained **574,660** source
   detections (2019–2024); 17 exact duplicates and 6,199 non-grid rows (1.08%)
   were excluded, leaving **568,444**. The grid holds exactly the 1,273 res-6
   cells whose centres fall inside the bbox (verified equal to the bbox fill
   from `grid.py`; the Brazil-centroid filter removed none of them). A detection
   inside the bbox can still belong to a cell whose centre is outside the bbox
   (border-straddling cell); such detections are excluded by the grid filter —
   in 2020, 2,125 detections in 46 such cells, all within 0.034° (~3.7 km) of
   the bbox edge. Conversely, detections outside the bbox are not counted even
   if they fall in a grid cell (the bbox filter is applied first, as specified).
5. **Time conversion.** `data_pas` is UTC; it is converted with the IANA
   timezone database (`zoneinfo`, tzdata 2025.2) to the config timezone
   `America/Cuiaba`. Detections are attributed to the **local** calendar day.
   * `74,004` detections (13.02%) fall at 00:00–03:59 UTC and therefore belong
     to the previous local day; `local_date` differs from the UTC date for
     exactly these rows. Local year never differs from UTC year.
   * **Early-2019 DST:** IANA `America/Cuiaba` is UTC-3 from 2018-11-04 until
     2019-02-17 (Brazilian DST); `108` detections (local dates 2019-01-02 …
     2019-02-11) use a −3 h wall-clock offset; all other 568,336 use −4 h.
     This is correct per IANA and is why the report lists offsets `[-4.0, -3.0]`.
   * Boundary coverage: the source files are calendar years in UTC. The
     2019–2024 UTC files cover local dates 2019-01-02 … 2024-12-31. No AOI
     detection occurred at UTC 00:00–03:59 on 1 January in 2019–2024, so no
     local-2018 dates arise and the window filter removed 0 rows. A spot check
     of the 2025 archive found **0** AOI detections at UTC 2025-01-01
     00:00–03:59 (the only tail needed to complete local 2024-12-31), so
     2024-12-31 is not materially truncated; the 2025 archive was not ingested.
6. **Aggregation.** `fire_cell_day` aggregates all retained detections by
   `(h3_cell, local_date)`; `satellites` is the sorted unique list joined by
   `|`; first/last times are local. FRP aggregates use only valid-FRP
   detections: `frp_sum = 0.0`, `frp_max = frp_mean = NaN` when
   `n_frp_valid == 0` (7,304 positive cell-days; 23.7%). One further cell-day
   has `n_frp_valid > 0` but `frp_sum = 0.0` (all valid FRP values are 0 MW).
   `n_frp_valid` / `n_detections` expose the coverage.
7. **Determinism.** Rows are sorted, caching is hash-pinned, and no random
   components are used. A `--refresh` run reproduced byte-identical outputs;
   after the final `frp_sum` fill tweak a cached rerun reproduced the
   `fire_points` hash exactly.

---

## 4. Sanity-check results (printed by the script; all 17 reconciliation checks PASS)

### 4.1 Raw scan and filters by source year

| Year | Rows scanned | AOI bbox | Exact dups removed | Not in grid | Outside window | Invalid time | Retained |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2019 | 4,070,300 | 37,129 | 0 | 363 | 0 | 0 | 36,766 |
| 2020 | 5,212,990 | 270,675 | 17 | 2,125 | 0 | 0 | 268,533 |
| 2021 | 4,435,088 | 24,639 | 0 | 1,224 | 0 | 0 | 23,415 |
| 2022 | 4,590,402 | 5,453 | 0 | 141 | 0 | 0 | 5,312 |
| 2023 | 4,676,341 | 122,391 | 0 | 1,179 | 0 | 0 | 121,212 |
| 2024 | 8,144,823 | 114,373 | 0 | 1,167 | 0 | 0 | 113,206 |
| **Total** | **31,129,944** | **574,660** | **17** | **6,199** | **0** | **0** | **568,444** |

Source QA on AOI rows before grid/time filters: missing coordinates 0,
non-Brazil rows 0, `id_area_industrial != 0` rows 0, missing satellite 0;
`-999` sentinels masked to NaN: `days_without_rain` 19, `precipitation_mm` 0,
`fire_risk` 564.

### 4.2 Point table

* **Rows:** 568,444. **Unique cells:** 1,229 / 1,273 (96.54%); 44 grid cells
  had no detections in 2019–2024. **Satellites:** 17. **States:** 2
  (`MATO GROSSO` 467,698 / 82.28%; `MATO GROSSO DO SUL` 100,746 / 17.72%).
  **Municipalities:** 10. **Biomes:** `Pantanal` 554,082 (97.47%); `Cerrado`
  14,362 (2.53%).
* **Rows by source year:** 2019: 36,766 (6.47%); 2020: 268,533 (47.24%);
  2021: 23,415 (4.12%); 2022: 5,312 (0.93%); 2023: 121,212 (21.32%);
  2024: 113,206 (19.92%).
* **UTC range:** 2019-01-02 17:18:00Z … 2024-12-31 17:34:00Z.
  **Local range:** 2019-01-02 14:18:00-03:00 … 2024-12-31 13:34:00-04:00.
  **Local dates:** 2019-01-02 … 2024-12-31. **Lat range:** [-18.000000,
  -16.000000]; **lon range:** [-57.000000, -55.000000].
* **Duplicates:** 17 exact source rows removed; 0 exact duplicate rows and
  0 duplicate `(lat, lon, utc_time, satellite)` rows remain in the output.
* **Missing values:** `frp` 214,697 (37.77%); `fire_risk` 887 (0.16%);
  `days_without_rain` 345 (0.06%); `precipitation_mm` 326 (0.06%); zero
  missing for `h3_cell`, `local_date`, `local_time`, `utc_time`, `lat`, `lon`,
  `satellite`, `state`, `municipality`, `biome`, `source_year`.
* **FRP:** valid 353,747 (62.23%); min −1.5, max 3,722.5 MW (4 negative
  source values in 2024 kept as published; see §5.2).

### 4.3 Satellite mix (all detections kept)

| Satellite | Rows | Share | Family | FRP valid | FRP missing | Missing % | FRP mean (MW) | FRP max (MW) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| GOES-16 | 186,466 | 32.80% | GEO | 90,824 | 95,642 | 51.3% | 112.69 | 1,594.2 |
| NOAA-20 | 131,907 | 23.20% | VIIRS | 54,564 | 77,343 | 58.6% | 15.93 | 701.7 |
| NPP-375 | 91,190 | 16.04% | VIIRS | 91,190 | 0 | 0.0% | 22.65 | 1,207.0 |
| NPP-375D | 54,358 | 9.56% | VIIRS | 54,358 | 0 | 0.0% | 4.51 | 275.9 |
| NOAA-21 | 25,551 | 4.49% | VIIRS | 25,551 | 0 | 0.0% | 19.99 | 622.5 |
| AQUA_M-T | 16,798 | 2.96% | MODIS | 16,699 | 99 | 0.6% | 102.77 | 3,722.5 |
| METOP-B | 13,183 | 2.32% | AVHRR | 0 | 13,183 | 100.0% | — | — |
| NOAA-19 | 10,320 | 1.82% | AVHRR | 0 | 10,320 | 100.0% | — | — |
| TERRA_M-T | 9,009 | 1.58% | MODIS | 9,009 | 0 | 0.0% | 84.47 | 3,316.7 |
| METOP-C | 8,218 | 1.45% | AVHRR | 0 | 8,218 | 100.0% | — | — |
| TERRA_M-M | 7,514 | 1.32% | MODIS | 7,514 | 0 | 0.0% | 38.48 | 2,864.0 |
| NOAA-18D | 5,830 | 1.03% | AVHRR | 0 | 5,830 | 100.0% | — | — |
| AQUA_M-M | 4,098 | 0.72% | MODIS | 4,038 | 60 | 1.5% | 36.85 | 2,694.8 |
| MSG-03 | 2,168 | 0.38% | GEO | 0 | 2,168 | 100.0% | — | — |
| NOAA-19D | 1,427 | 0.25% | AVHRR | 0 | 1,427 | 100.0% | — | — |
| NOAA-18 | 391 | 0.07% | AVHRR | 0 | 391 | 100.0% | — | — |
| NOAA-15 | 16 | 0.00% | AVHRR | 0 | 16 | 100.0% | — | — |
| **Total** | **568,444** | **100%** | | **353,747** | **214,697** | **37.8%** | | |

Family totals: **VIIRS 303,006 (53.30%)**, **GEO 188,634 (33.18%)**,
**AVHRR 39,385 (6.93%)**, **MODIS 37,419 (6.58%)**.

Compact mix by source year (the script also prints the full 17 × 6 matrix):

| Year | GOES-16 | NOAA-20 | NPP-375 | NPP-375D | NOAA-21 | MODIS (all) | AVHRR (all) | MSG-03 | Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2019 | 6,150 | 12,403 | 10,099 | 2,515 | 0 | 3,267 | 2,291 | 41 | 36,766 |
| 2020 | 79,315 | 65,713 | 48,251 | 29,598 | 0 | 20,039 | 24,734 | 883 | 268,533 |
| 2021 | 9,758 | 5,628 | 3,959 | 1,702 | 0 | 1,679 | 654 | 35 | 23,415 |
| 2022 | 2,048 | 1,325 | 1,090 | 399 | 0 | 394 | 53 | 3 | 5,312 |
| 2023 | 66,640 | 20,101 | 13,424 | 8,990 | 0 | 5,647 | 5,761 | 649 | 121,212 |
| 2024 | 22,555 | 26,737 | 14,367 | 11,154 | 25,551 | 6,393 | 5,892 | 557 | 113,206 |

Fleet changes are visible: NOAA-21 enters in 2024 (25,551 detections); NOAA-19
is present 2019–2022 and absent from 2023; NOAA-18/NOAA-15 appear only in
2019–2022/2019; METOP-C starts at the end of 2019. GOES-16 dominates 2020 and
2023; NOAA-20/NOAA-21 dominate 2024. **Detection counts are therefore not a
consistent multi-year series** (INPE itself warns about this, FAQ 7 and 45).

### 4.4 FRP coverage (the main caveat)

FRP is present only for some satellites and years; it is **not comparable
across years** without accounting for coverage:

| Year | Detections | FRP valid | FRP missing | Missing % |
|---:|---:|---:|---:|---:|
| 2019 | 36,766 | 15,881 | 20,885 | 56.8% |
| 2020 | 268,533 | 98,502 | 170,031 | 63.3% |
| 2021 | 23,415 | 12,968 | 10,447 | 44.6% |
| 2022 | 5,312 | 4,837 | 475 | 8.9% |
| 2023 | 121,212 | 114,802 | 6,410 | 5.3% |
| 2024 | 113,206 | 106,757 | 6,449 | 5.7% |

FRP missing counts by satellite × source year (full matrix; 0 = complete):

| Satellite | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
|---|---:|---:|---:|---:|---:|---:|
| GOES-16 | 6,150 | 79,315 | 9,758 | 419 | 0 | 0 |
| NOAA-20 | 12,403 | 64,940 | 0 | 0 | 0 | 0 |
| NPP-375 | 0 | 0 | 0 | 0 | 0 | 0 |
| NPP-375D | 0 | 0 | 0 | 0 | 0 | 0 |
| NOAA-21 | 0 | 0 | 0 | 0 | 0 | 0 |
| AQUA_M-T | 0 | 99 | 0 | 0 | 0 | 0 |
| METOP-B | 532 | 6,472 | 149 | 1 | 2,868 | 3,161 |
| NOAA-19 | 1,096 | 8,797 | 408 | 19 | 0 | 0 |
| TERRA_M-T | 0 | 0 | 0 | 0 | 0 | 0 |
| METOP-C | 2 | 2,580 | 21 | 3 | 2,881 | 2,731 |
| TERRA_M-M | 0 | 0 | 0 | 0 | 0 | 0 |
| NOAA-18D | 523 | 5,241 | 49 | 14 | 3 | 0 |
| AQUA_M-M | 0 | 60 | 0 | 0 | 0 | 0 |
| MSG-03 | 41 | 883 | 35 | 3 | 649 | 557 |
| NOAA-19D | 122 | 1,265 | 17 | 14 | 9 | 0 |
| NOAA-18 | 0 | 379 | 10 | 2 | 0 | 0 |
| NOAA-15 | 16 | 0 | 0 | 0 | 0 | 0 |

Key patterns: all AVHRR satellites and MSG-03 never carry FRP; GOES-16 has no
FRP in 2019–2021 and only partial FRP in 2022 (419/2,048 missing), complete
from 2023; NOAA-20 has no FRP in 2019 and only 773/65,713 valid in 2020,
complete from 2021. Consequently the 2019–2021 FRP sums are dominated by
MODIS/VIIRS-NPP detections, while 2023–2024 include GOES-16 and NOAA-20/21;
`frp_sum` in 2020 (63.3% missing) understates FRP relative to 2023–2024.

### 4.5 Positive cell-days vs total grid-days

The positive label is “at least one detection in the H3 cell during the local
day”. Full panel = 1,273 cells × 2,192 local days = **2,790,416 grid-days**.

| Local year | Local days | Grid-days | Active cells | Positive cell-days | Positive rate |
|---:|---:|---:|---:|---:|---:|
| 2019 | 365 | 464,645 | 744 | 4,154 | 0.894% |
| 2020 | 366 | 465,918 | 1,054 | 13,503 | 2.898% |
| 2021 | 365 | 464,645 | 511 | 2,044 | 0.440% |
| 2022 | 365 | 464,645 | 344 | 907 | 0.195% |
| 2023 | 365 | 464,645 | 791 | 6,176 | 1.329% |
| 2024 | 366 | 465,918 | 688 | 4,000 | 0.859% |
| **Total** | **2,192** | **2,790,416** | **1,229** | **30,784** | **1.103%** |

* **30,784 positive cell-days** out of 2,790,416 grid-days = **1.103%**;
  1,229/1,273 cells (96.54%) have at least one positive day.
* `n_detections` per positive cell-day: sum 568,444; mean 18.47; median 4;
  max 709 (2024-10-01, cell `86a858a67ffffff`, 12 satellites, 680 FRP-valid,
  `frp_sum` 21,165.1 MW).
* Cell-day FRP coverage: full 13,629 (44.3%), partial 9,851 (32.0%), none
  7,304 (23.7%). FRP sum over valid detections: 16,841,137.0 MW; max 3,722.5
  MW (AQUA_M-T).
* `n_satellites` per positive cell-day: min 1, max 13, mean 2.47.
* All 17 reconciliation checks pass, including: points rows = Σ
  `n_detections`; valid FRP points = Σ `n_frp_valid`; all points/cells in
  grid; points in bbox and label window; unique cell-day keys; local-time
  UTC roundtrip; local date = date(`local_time`); `frp_sum` zero when
  `n_frp_valid == 0`; retained counts sum to points.

---

## 5. Caveats and limitations

1. **Active-fire detections ≠ fire events or burned area.** A “detection” is a
   hot pixel (375 m–2 km nominal, geostationary 2 km+). Several satellites can
   detect the same fire on the same day, and one large fire can produce many
   pixel detections. All detections are kept (no per-fire clustering); the
   label is therefore “at least one detection”, not “fire occurred”. Multiple
   satellites and duplicate pixel detections inflate `n_detections` and FRP
   sums relative to fire counts. INPE FAQ 10/11/45 note detection bias (cloud,
   overpass timing, small fires, night-time VIIRS sensitivity).
2. **FRP availability and comparability.** 37.8% of detections have no FRP
   (all AVHRR/MSG-03; GOES-16 2019–2021; NOAA-20 2019–2020), and coverage
   jumps to ~94–95% in 2023–2024 (§4.4). `frp_sum`/`frp_max`/`frp_mean` are
   computed only from valid FRP; `frp_sum` is 0.0 when `n_frp_valid == 0`
   (dense numeric pipelines stay finite; `frp_max`/`frp_mean` stay NaN). 23.7%
   of positive cell-days have no FRP at all. Do not compare FRP totals across
   years, or use FRP history naively for 2019–2021, without accounting for
   coverage; use `n_frp_valid`/`n_detections` alongside the FRP features.
   Four 2024 source detections have small negative FRP values (−1.5, −0.6,
   −0.3, −0.6 MW; NPP-375, NOAA-20, NOAA-21) and are kept as published
   (physically implausible; negligible effect; documented rather than clipped).
3. **Satellite fleet changes.** NOAA-20 starts 2019, NOAA-21 starts 2024,
   NOAA-19 ends after 2022, NOAA-18/NOAA-15 are sparse/early. Seventh-order
   changes in detection counts by year (2020 = 47% of detections; 2022 =
   0.9%) partly reflect fleet/coverage, not only fire activity. INPE's
   “reference satellite” is AQUA_M-T; the lead is building a reference-like
   label table separately. These all-satellite tables intentionally retain
   every satellite.
4. **2020 exact duplicates.** The 2020 AOI extract contains 17 exact duplicate
   pairs (34 rows; all NPP-375D, 2020-07-23); 17 rows were removed before H3
   assignment. Other years had none. No near-duplicates were removed (same
   event detected by different satellites/pixels is kept).
5. **DST in early 2019.** IANA `America/Cuiaba` is UTC-3 until 2019-02-17;
   108 detections (local dates 2019-01-02 … 2019-02-11) were converted with
   −3 h, all others with −4 h. Anyone re-deriving local time with a fixed
   UTC-4 offset would shift those 108 rows by one hour (and their local date if
   before 03:00 UTC). 2020–2024 has no DST (−4 h throughout).
6. **Boundary semantics.** The AOI is the bbox: detections must be inside the
   bbox **and** in the 1,273-cell grid. 6,199 AOI detections (1.08%) belong to
   cells whose centres are outside the bbox (border-straddling cells not in the
   grid) and are excluded; detections outside the bbox are excluded even if
   they map into a border grid cell. The 2019–2024 UTC annual files fully cover
   the local label window (no local-2018 rows; 0 rows dropped by the window
   filter; 2024-12-31 late-evening tail checked against the 2025 archive and
   found empty for the AOI). The 2025 archive is otherwise not ingested.
7. **Missing source context.** `days_without_rain` 345, `precipitation_mm` 326,
   `fire_risk` 887 missing rows (blank or `-999` in source, masked); they are
   optional context, not labels/features. `fire_risk` is an INPE model output
   (0–1; −999 = invalid) — do not use it naively as a predictor. INPE-derived
   context fields are carried for reference only.
8. **Incomplete cell-day panel in `fire_cell_day`.** Only positive cell-days
   are stored (as requested); downstream must derive negatives by filling the
   full cells × local-days panel (the lead's feature builder does a left join
   and `fillna(0)` on the label). An absent cell-day means "no detection", not
   proof of no fire.
9. **Data snapshot.** INPE may reprocess annual archives (source Last-Modified
   ranges 2023-10-10 … 2025-06-06 for the six files). The manifest pins the
   exact SHA-256/byte sizes/retrieval times so a changed source is detectable;
   re-run with `--refresh` to refresh the snapshot and update the memo if the
   numbers change.
10. **`fire_points` FRP/context fields are raw source attributes.** No
    quality flags, no industrial-area flag (all 0 in the AOI), no country
    filter beyond the fact that every AOI row is `Brasil`. The AOI covers two
    states and two biomes; the 2°×2° box and res-6 cell (~36 km²) are coarse
    for local fire management.

---

## 6. Reproduce and validate

### Commands

From anywhere (paths resolve relative to the project root via
`h3wildfire.config.load_config`):

```bash
# default: 2019-2024, reuse cache when valid, rebuild both tables + checks
python h3_wildfire/scripts/01_download_fire.py

# other useful forms
python h3_wildfire/scripts/01_download_fire.py --years 2019 2020
python h3_wildfire/scripts/01_download_fire.py --refresh      # re-download + rebuild
python h3_wildfire/scripts/01_download_fire.py --offline      # cached archives only
python h3_wildfire/scripts/01_download_fire.py --dry-run      # checks without writing parquet
python h3_wildfire/scripts/01_download_fire.py --config path/to/config.yaml
```

Dependencies used: `h3` 4.5.1, `pandas` 3.0.2, `pyarrow` 24.0.0,
`requests` 2.32.3, `pyyaml` 6.0.3, Python 3.13.2, IANA tzdata 2025.2 (via
`zoneinfo`). Programmatic entry point: `h3wildfire.fire_data.run_ingest(cfg)`
(returns `FireIngestResult` with tables, per-year stats and the report) and
`format_sanity_report(result.report)`.

### Validation performed

* **Script checks:** 17 reconciliation checks PASS; the only warning is the
  4 negative-FRP source rows. The script re-hashes every cached archive against
  the manifest and fails on reconciliation errors.
* **Independent verification:** outputs were re-read from disk and independently
  re-derived — 20/20 checks pass: exact column sets, row counts, H3 cell
  re-derivation from coordinates for all 568,444 points, grid membership, bbox
  membership, UTC→Cuiaba roundtrip, local-date consistency, source/local year
  equality, no duplicates, full cell-day re-aggregation equality
  (`n_detections`, `n_frp_valid`, `frp_sum`, `frp_max`, `frp_mean`,
  `n_satellites`, `satellites`, first/last times), totals, sorting, and all six
  manifest archive hashes.
* **Downstream compatibility:** a read-only check with the lead's
  `src/h3wildfire/features.py::_build_fire_matrices` built the dense
  count/FRP matrices from these files: counts sum 568,444; FRP matrix has
  **0 NaNs** (sum 16,841,136 MW in float32; `frp_sum` fill convention keeps
  NaN out of cumulative FRP features).
* **Determinism:** `--refresh` reproduced byte-identical `fire_points` and
  `fire_cell_day` hashes prior to the FRP fill tweak; after the tweak, a cached
  rerun reproduced the `fire_points` hash exactly and passed all checks.

---

## 7. Handoff notes for downstream (feature store / labels)

* Use `fire_cell_day.parquet` for labels and fire-history counts:
  `h3_cell`, `local_date` (date), `n_detections`, `frp_sum`, plus
  `n_frp_valid`, `frp_max`, `frp_mean`, `n_satellites`, `satellites`,
  `first/last_detection_local`. Positive cell-days only; fill the full
  cells × local-days panel for negatives.
* `local_date` is the local `America/Cuiaba` day; `2019-01-01` has no AOI
  detections and the first detection is 2019-01-02. 2019 is the history
  warm-up year.
* FRP history: `frp_sum` is finite (0.0 when no FRP-bearing detection);
  carry `n_frp_valid` (or a coverage flag) so FRP-based features can be
  interpreted/ablated. `frp_max`/`frp_mean` are NaN when `n_frp_valid == 0`.
* Fire-history windows must exclude the target day (strictly before); the
  lead's `features.py` does this with dense count/FRP matrices.
* `fire_points.parquet` retains every detection for point-level analysis,
  satellite-mix ablations, and independent re-aggregation; it was not
  deduplicated across satellites/pixels (only exact duplicate source rows).
* No files outside this workstream's scope were modified: `configs/`,
  `src/h3wildfire/config.py`, `src/h3wildfire/grid.py`, `README.md`,
  `docs/architecture.md` and other teammates' files are untouched. The
  reference-label table `fire_cell_day_ref.parquet` and reference-satellite
  analysis belong to the lead.
