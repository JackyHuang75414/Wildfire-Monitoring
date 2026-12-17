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

## Topbar background strip

The header background is a tiled **Pantanal wildlife collage** made from three
2720×508 illustration strips (jaguar, giant anteater, giant otters, hyacinth
macaw, tapir, deer; fox, monkey, armadillo, cranes, sun; fish, caiman, birds,
river). They were stitched horizontally in the order a → b → c and the web copy
is saved as `demo/static/assets/topbar_pantanal.jpg` (4080×254; source composite
8160×508). Order is not important; the strip is intentionally busy and tiled.

On `#topbar` (`demo/static/style.css`):

```css
background-color: var(--forest-deep);
/* 50% deep-green veil = the wildlife strip is 50% transparent over the header */
background-image:
  linear-gradient(rgba(7, 43, 34, .5), rgba(7, 43, 34, .5)),
  url("assets/topbar_pantanal.jpg");
background-repeat: repeat, repeat;
background-size: auto 100%, auto 100%;   /* proportional, fills by height */
background-position: center, center;
```

- The image is scaled proportionally to **auto 100%** height, fills the topbar
  height, and **repeats** horizontally (and vertically; the tile height equals
  the bar, so only one row is visible). At 1600 px the 54 px bar shows a
  867 px-wide tile repeated across the header.
- The 50% deep-green overlay is equivalent to opacity-0.5 image over the
  deep-green header, i.e. **transparent 50%**; change the `rgba(..., .5)` alpha
  to tune it. The old green/blue gradient and wave pattern were removed so the
  strip is the background.
- Title/tagline and control labels use text shadows, and the mode pill,
  date group and hour select use darker translucent (`rgba(7,43,34,.48–.5)`)
  backdrops with a small blur so they remain legible over the art.
- The topbar stays compact at 54 px desktop / 86 px mobile.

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
