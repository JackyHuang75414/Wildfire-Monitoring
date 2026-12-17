# Reference-like label validation (AQUA_M-T vs INPE Brasil_sat_ref)

## What was compared

- **Primary labels:** `data/processed/fire_cell_day_ref.parquet`, derived by
  filtering the all-satellite INPE table to `satelite == AQUA_M-T`
  (`src/h3wildfire/fire_reference.py`).
- **Reference product:** INPE BDQueimadas annual reference-satellite archives
  `Brasil_sat_ref/focos_br_ref_YYYY.zip` for 2019–2024 (downloaded on
  2026-12-17 from
  <https://dataserver-coids.inpe.br/queimadas/queimadas/focos/csv/anual/Brasil_sat_ref/>).
  Raw reference ZIPs were cached in a temporary local validation folder and are
  not committed to the repository.
- Both sides were filtered to the pilot AOI, converted from `data_pas` UTC to
  `America/Cuiaba`, assigned to H3 res-6 cells, and aggregated to positive
  **cell-days** (`h3_cell`, local date). Comparison is on cell-day sets, not on
  individual detection rows.

## Result

| Year | Reference cell-days | AQUA_M-T cell-days | Common | Only reference | Only AQUA_M-T |
|---:|---:|---:|---:|---:|---:|
| 2019 | 850 | 849 | 849 | 1 | 0 |
| 2020 | 3,043 | 3,013 | 3,013 | 30 | 0 |
| 2021 | 361 | 355 | 355 | 6 | 0 |
| 2022 | 120 | 119 | 119 | 1 | 0 |
| 2023 | 735 | 730 | 730 | 5 | 0 |
| 2024 | 906 | 903 | 903 | 3 | 0 |
| **Total** | **6,015** | **5,969** | **5,969** | **46** | **0** |

- AQUA_M-T cell-days are a **strict subset** of the reference cell-days.
- The primary labels cover **5,969 / 6,015 = 99.24%** of reference cell-days;
  **46 reference positive cell-days (0.76%) are not included**. The label is
  therefore **reference-like**, not identical to the official reference
  product.
- AQUA_M-T was chosen because it retains FRP (the reference archive has no FRP
  column), so fire-history FRP features can be computed from the same primary
  sensor subset. The all-satellite table is retained for context and a possible
  sensitivity run.
- Minor: `n_frp_valid` in `fire_cell_day_ref` counts FRP values `> 0`; 19 AQUA
  rows have FRP `== 0` and are counted invalid (16,680 vs 16,699 non-null in
  the all-satellite AQUA subset). `frp_sum`/`frp_max` are unaffected by this
  convention.

## Verification notes

- The comparison used rounded cell-day keys after local-date conversion; the
  AQUA_M-T rows in the all-satellite table are the same source detections as the
  reference rows, with a small number of reference rows absent from the
  all-satellite table.
- The validation script was run interactively as part of lead data work; the
  raw reference ZIPs and the working file are not part of the committed
  pipeline. The committed path is the AQUA_M-T subset, with this caveat noted
  in `README.md`, `docs/architecture.md`, `docs/review_notes.md` and the audit
  memo.
- If exact `Brasil_sat_ref` labels are required, point
  `labels.primary_table` at a reference-derived cell-day table and adjust the
  FRP history source; this is a deliberate sensitivity choice for a later run.
