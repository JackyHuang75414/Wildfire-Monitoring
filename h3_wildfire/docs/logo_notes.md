# Brand mark and visual identity (Phase 2 refresh)

![Gemini logo concepts — A Onça & flame, B Tuiuiú bridge (selected), C Guardian duo](diagrams/logo_options.png)

The demo uses a new **Gemini-generated** circular emblem. Three vector concepts
were generated; **B, the Tuiuiú bridge, was selected** and is integrated in the
header and as the favicon.

## Selected mark

- **Files:** `demo/static/assets/logo.svg` (primary, 256×256 viewBox),
  `demo/static/assets/logo.png` (512 px transparent preview), and
  `demo/static/assets/logo_b.svg` (same concept, original candidate name).
- **Motifs:** a tuiuiú (jabiru stork, white body, black neck, red head)
  standing on a white bridge over blue Pantanal water, with a golden sun,
  deep-green field and a golden ring. This combines a Pantanal icon with the
  "FireBridge" idea (a bridge over wetland water) in a simple badge that reads
  at favicon size.
- **Brazilian palette:** deep forest green `#0c3b2e` / `#14532d`, golden yellow
  `#f7d117`, river/royal blue `#1d4ed8` / `#0b3d91`, ember orange
  `#f97316` / `#e25822`, cream `#fff8e7`.
- **Integration:** the header uses a 50 px `<img src="assets/logo.svg">` with
  accessible alt text; the favicon link points to `assets/logo.svg`; the README
  uses the 512 px `logo.png`.

## Alternatives kept in the repo

- `demo/static/assets/logo_a.svg` — **A · Onça & flame**: golden jaguar head
  with black rosettes, flame crest, bridge and water.
- `demo/static/assets/logo_c.svg` — **C · Guardian duo**: jaguar face with
  white tuiuiú-wing forms, central ember, bridge and water.

The comparison image is `docs/diagrams/logo_options.png`. Swapping the primary
mark only requires replacing `demo/static/assets/logo.svg` (and `logo.png` for
the README preview); the header and favicon pick it up automatically.

## How it was generated

The three SVGs were generated with **Gemini** (Google's `gemini-3.8-flash` via
the DSH Google provider) as self-contained vector files, with a design brief
covering Pantanal culture/wildlife, Brazilian colours, a circular badge, no
text and readability at 32 px. The separate Google image-generation models
(Nano Banana family) returned a free-tier quota error (`limit: 0`) at the time
of this handoff, so the logo was produced as vector SVG rather than a raster
image; the SVG is also the better asset for a small header mark and favicon.
The generation was a local design step and is not part of the demo runtime.

## Frontend shell

Kimi (Kimi K3.1 Pro) redesigned `demo/static/index.html`, `style.css` and the
small UI hooks in `app.js` into a "Field Observatory" visual system:
deep-green/river-blue shell, cream paper cards, gold section rules, refined
HUD, map overlays, weight bars, preset cards, evidence/method tables and a
mobile layer tray. Model logic, API routes, defaults, disclosure numbers and
the 62-check behaviour contract were left unchanged.

The **Detection likelihood** H3 layer is drawn at **40% fill opacity** in the
normal view so the OSM basemap remains visible underneath; it is dimmed to
13% while the spread overlay is active. The layer panel and risk legend both
label the 40% fill. This is a map-layer setting, independent of the logo.

See [`demo_notes.md`](demo_notes.md) for the demo API/verification and
[`model_dataflow.md`](model_dataflow.md) for the model-connection and
data-flow diagrams.
