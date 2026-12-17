# Brand mark and visual identity

<img src="../demo/static/assets/logo.png" alt="Pantanal FireBridge logo: a tuiuiú and fire above a bridge over Pantanal wetland water" width="160">

The demo uses the **user-supplied circular emblem**: a tuiuiú (jabiru stork) with
a black head and long bill, a stylized ember-orange fire, a bridge over teal
Pantanal water, a deep forest-green field and a gold/orange outer ring. It
combines Pantanal wildlife (the tuiuiú), fire and the "FireBridge" bridge/water
motif in a Brazilian palette of deep green, golden yellow, ember orange, teal
and black.

## Files and integration

- **`demo/static/assets/logo.png`** — 512×512 RGBA PNG, derived from the user's
  square source image. The excess dark-green margin was trimmed to the badge
  bounds (with a small margin) and the corners masked to a circle with
  transparent alpha so the emblem reads clearly at header size; the artwork
  itself was not redrawn. The header `<img>` applies `border-radius: 50%` (and
  `object-fit: cover`); the favicon and README use the already circular PNG.
- **Header:** 40 px desktop / 34 px mobile `<img src="assets/logo.png">` inside
  `.brand-mark` (`border-radius: 50%`, `overflow: hidden`).
- **Favicon:** `<link rel="icon" type="image/png" href="assets/logo.png">`.
- **README:** the same `logo.png` is embedded at 120 px.
- The earlier generated concept marks (SVG alternatives and the comparison
  sheet) have been removed from the repo at the user's request; `logo.png` is
  now the only brand mark under `demo/static/assets/`.

## Compact topbar

The `#topbar` was reduced to reclaim map area:

| Metric | Before | Now |
|---|---:|---:|
| Header height, 1600 px desktop | ~77 px | **54 px** |
| Header height, 390 px mobile | ~106 px | **86 px** |
| Brand logo, desktop / mobile | 50 px / 42 px | **40 px / 34 px** |

The compact layout removes the separate brand kicker line and makes the date and
ignition-hour labels inline with their controls; it also uses tighter padding
and gaps. The amber model-disclosure HUD, the map, and all controls remain
below/within the header unchanged in meaning. The brand logo is still large
enough for the tuiuiú/fire/bridge motif to read, without dominating the screen.

## Visual system

The "Field Observatory" shell from the Kimi-assisted refresh remains: deep
Pantanal green and river blue chrome, cream paper cards, gold section rules,
ember actions, refined HUD chips, map overlays, weight bars, preset cards,
evidence/method tables and a mobile layer tray. Model logic, API routes,
defaults, disclosure numbers and the Playwright behaviour contract were not
changed by the brand/topbar update.

## Map-layer opacity

The **Detection likelihood** H3 layer is drawn at **40% fill opacity** in the
normal view so the OSM basemap remains visible underneath; it drops to 13%
while the spread overlay is active. The layer panel and risk legend label the
40% fill. This is a map-layer setting, independent of the logo.

See [`demo_notes.md`](demo_notes.md) for the demo API/verification and
[`model_dataflow.md`](model_dataflow.md) for the model-connection and data-flow
diagrams.
