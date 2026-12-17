/* Pantanal FireBridge demo front-end.
 *
 * Two clearly separated layers:
 *   1) BridgeNet 2024 daily AQUA_M-T active-fire detection likelihood (res 6);
 *   2) local res-8 ignition-to-spread heuristic (unvalidated, archived weather).
 *
 * Everything shown comes from the local demo server (/api/*); no external JS or
 * map data except optional OpenStreetMap basemap tiles.
 */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const state = {
    meta: null,
    dates: null,
    date: null,
    hour: 12,
    horizon: 24,
    riskMode: "bridge",
    risk: null,
    cellsByH3: new Map(),
    selectedH3: null,
    cell: null,
    ignition: null,
    show: { risk: true, observed: true, burn: true, holdout: false, basemap: true },
    spread: null,
    spreadHorizon: 24,
    playhead: 0,
    playing: false,
    playTimer: null,
    loadingSpread: false,
    whatif: null,
    whatifPreset: null,
    whatifError: null,
    booted: false,
  };
  window.DEMO = { state };

  let META = null;
  let DATES = null;
  let map = null;
  let renderers = null;
  let groups = null;
  let baseTiles = null;
  let attribution = null;
  let riskLayers = [];
  let riskLayerByH3 = new Map();
  let spreadItems = [];
  let fitted = false;
  let toastTimer = null;
  let tileErrors = 0;
  let tileLoaded = 0;

  const EXPERT_ORDER = ["weather", "wind", "fire_history", "road", "terrain", "settlement", "fuel"];
  // Keep the geography readable: risk is a translucent analytical overlay, not a basemap replacement.
  const RISK_FILL_OPACITY = 0.40;
  const RISK_FILL_OPACITY_SPREAD = 0.13;
  const RISK_MODE_SHORT = {
    bridge: ["BridgeNet", "active-fire detection"],
    fixed: ["Fixed meta", "baseline stack"],
    new_ignition: ["New-ignition", "burn-scar heuristic"],
  };
  const EXAMPLE_SHORT = {
    "86a8594f7ffffff": "Clean unburned",
    "86a85baf7ffffff": "Burn scar (top)",
    "86a859397ffffff": "Near city",
    "86a859767ffffff": "Near city + burn",
    "86a85b547ffffff": "Clean near road",
  };
  const FIELD_FRIENDLY = {
    dist_nearest_builtup_m: "built-up distance",
    dist_nearest_place_m: "place distance",
    dist_nearest_road_m: "road distance",
    lc_builtup_frac: "built-up fraction",
    road_density_km_per_km2: "road density",
    wx_rain_7d_sum: "7-day rain",
    wx_rain_30d_sum: "30-day rain",
    wx_rain_90d_sum: "90-day rain",
    wx_rh_mean: "RH",
    wx_dry_spell_days: "dry spell",
    wx_wind_speed_mean: "wind speed",
    wx_wind_gust_max: "wind gust",
    fh_days_since_fire: "days since fire",
    fh_cell_fire_30d: "prior 30-day fire count",
    fh_neighbor_fire_30d: "neighbour 30-day fire count",
    burned_recent: "recent-burn flag",
    burn_scar_30d: "burn-scar flag",
  };

  // ------------------------------------------------------------------ utils
  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, (ch) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]
    ));
  }
  function isNum(v) { return typeof v === "number" && isFinite(v); }
  function fmtP(p) {
    if (!isNum(p)) return "—";
    if (p >= 0.01) return p.toFixed(3);
    if (p >= 0.001) return p.toFixed(4);
    return p.toExponential(2);
  }
  function fmtPFull(p) {
    if (!isNum(p)) return "—";
    if (p >= 0.01) return p.toFixed(4);
    if (p >= 0.001) return p.toFixed(5);
    return p.toExponential(2);
  }
  function fmtNum(v, digits, suffix) {
    if (!isNum(v)) return "—";
    return v.toFixed(digits) + (suffix || "");
  }
  function fmtPct(v, digits) {
    if (!isNum(v)) return "—";
    return (v * 100).toFixed(digits == null ? 1 : digits) + "%";
  }
  function fmtInt(v) { return isNum(v) ? Math.round(v).toLocaleString() : "—"; }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function compass(deg) {
    if (!isNum(deg)) return "n/a";
    const names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"];
    return names[Math.floor((((deg % 360) + 360) % 360 + 11.25) / 22.5) % 16];
  }
  function hexToRgb(hex) {
    const h = hex.replace("#", "");
    const n = parseInt(h.length === 3 ? h.split("").map((c) => c + c).join("") : h, 16);
    return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  }
  function mixColor(a, b, t) {
    const ca = hexToRgb(a), cb = hexToRgb(b);
    const c = ca.map((v, i) => Math.round(v + (cb[i] - v) * t));
    return "#" + c.map((v) => v.toString(16).padStart(2, "0")).join("");
  }
  function arrivalColor(arrival, horizon) {
    const stops = (META && META.spread && META.spread.arrival_stops) || [
      { t: 0, color: "#67e8f9" }, { t: 0.25, color: "#22d3ee" }, { t: 0.5, color: "#38bdf8" },
      { t: 0.75, color: "#6366f1" }, { t: 1, color: "#4c1d95" },
    ];
    const f = clamp((arrival || 0) / Math.max(horizon || 24, 0.01), 0, 1);
    for (let i = 0; i < stops.length - 1; i += 1) {
      if (f <= stops[i + 1].t) {
        const span = Math.max(stops[i + 1].t - stops[i].t, 1e-9);
        return mixColor(stops[i].color, stops[i + 1].color, (f - stops[i].t) / span);
      }
    }
    return stops[stops.length - 1].color;
  }
  function haversineKm(lat1, lon1, lat2, lon2) {
    const R = 6371.0088, rad = Math.PI / 180;
    const p1 = lat1 * rad, p2 = lat2 * rad;
    const dp = (lat2 - lat1) * rad, dl = (lon2 - lon1) * rad;
    const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
    return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
  }
  function destPoint(lat, lon, bearingDeg, km) {
    const R = 6371.0088, rad = Math.PI / 180;
    const br = bearingDeg * rad, d = km / R;
    const p1 = lat * rad, l1 = lon * rad;
    const p2 = Math.asin(Math.sin(p1) * Math.cos(d) + Math.cos(p1) * Math.sin(d) * Math.cos(br));
    const l2 = l1 + Math.atan2(Math.sin(br) * Math.sin(d) * Math.cos(p1), Math.cos(d) - Math.sin(p1) * Math.sin(p2));
    return [p2 / rad, l2 / rad];
  }
  function inAoi(lat, lon) {
    if (!META) return false;
    const b = META.aoi_bbox_lonlat; // [minLon, minLat, maxLon, maxLat]
    return lon >= b[0] && lon <= b[2] && lat >= b[1] && lat <= b[3];
  }
  function nearestCell(lat, lon) {
    if (!state.risk) return null;
    let best = null, bestD = Infinity;
    for (const c of state.risk.cells) {
      const d = haversineKm(lat, lon, c.lat, c.lon);
      if (d < bestD) { bestD = d; best = c; }
    }
    return best;
  }
  function modeValue(cell, mode) {
    if (!cell) return null;
    if (mode === "fixed") return cell.p_fixed;
    if (mode === "new_ignition") return cell.p_new != null ? cell.p_new : cell.p_bridge;
    return cell.p_bridge;
  }
  function riskColor(p) {
    const bins = META.risk_bins;
    if (!isNum(p)) return bins.missing_color;
    let idx = 0;
    for (const t of bins.thresholds) { if (p >= t) idx += 1; else break; }
    return bins.colors[Math.min(idx, bins.colors.length - 1)];
  }
  function modeLabel(mode) {
    if (mode === "fixed") return "Fixed meta (detection likelihood)";
    if (mode === "new_ignition") return "New-ignition heuristic (burn-scar suppressed)";
    return "AQUA_M-T detection likelihood (BridgeNet)";
  }
  function topKeyForMode() { return state.riskMode === "new_ignition" ? "new_ignition" : state.riskMode; }
  function topItems() {
    if (!state.risk) return [];
    const key = topKeyForMode();
    return (state.risk.top && state.risk.top[key]) || (state.risk.top && state.risk.top.bridge) || [];
  }
  function expertMeta(key) {
    const e = (META.experts || []).find((x) => x.key === key) || (META.gate.names || []).find((x) => x.key === key);
    return e || { key: key, label: key, color: "#64748b" };
  }
  function weightMap(list) {
    const out = {};
    (list || []).forEach((w) => { if (w && w.key != null) out[w.key] = w; });
    return out;
  }
  function showToast(message, kind) {
    const el = $("toast");
    el.textContent = message;
    el.className = "toast show" + (kind === "error" ? " error" : "");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.className = "toast"; }, 4200);
  }
  async function api(path, options) {
    const opts = Object.assign({ headers: { Accept: "application/json" } }, options || {});
    if (opts.body && typeof opts.body !== "string") {
      opts.headers = Object.assign({}, opts.headers, { "Content-Type": "application/json" });
      opts.body = JSON.stringify(opts.body);
    }
    let res;
    try { res = await fetch(path, opts); } catch (e) { throw new Error("Network error: " + e.message); }
    let data = null;
    try { data = await res.json(); } catch (e) { data = null; }
    if (!res.ok) {
      const msg = data && data.error ? data.error.message : "Request failed (HTTP " + res.status + ")";
      const err = new Error(msg);
      err.status = res.status;
      err.code = data && data.error ? data.error.code : null;
      throw err;
    }
    return data;
  }
  function setLoadingText(text) { const el = $("loadingText"); if (el) el.textContent = text; }
  function hideLoading() { $("loading").hidden = true; }
  function showFatal(err) {
    $("loading").hidden = true;
    $("fatal").hidden = false;
    $("fatalText").textContent = (err && err.message) ? err.message : String(err);
  }

  // ------------------------------------------------------------------- boot
  async function boot() {
    window.DEMO_READY = false;
    bindOnce();
    try {
      setLoadingText("Loading disclosure, dates & BridgeNet metadata…");
      const [meta, dates] = await Promise.all([api("/api/meta"), api("/api/dates")]);
      META = meta; DATES = dates;
      window.DEMO.meta = META;
      window.DEMO.dates = DATES;
      state.meta = META;
      const q = new URLSearchParams(window.location.search);
      state.hour = clampInt(q.get("hour"), 0, 23, META.default_hour);
      const hq = Number(q.get("horizon"));
      state.horizon = META.horizons.includes(hq) ? hq : META.default_horizon;
      if (q.get("risk") && META.risk_modes.some((m) => m.id === q.get("risk") && m.available)) state.riskMode = q.get("risk");
      initMap();
      buildStaticUI();
      const initDate = DATES.dates.includes(q.get("date")) ? q.get("date") : DATES.default;
      const rawIlat = q.get("ilat"), rawIlon = q.get("ilon");
      const hasIgn = rawIlat !== null && rawIlon !== null && rawIlat !== "" && rawIlon !== "";
      const ilat = hasIgn ? Number(rawIlat) : NaN, ilon = hasIgn ? Number(rawIlon) : NaN;
      const ignition = (isFinite(ilat) && isFinite(ilon)) ? { lat: ilat, lon: ilon } : null;
      setLoadingText("Loading 2024 risk cells…");
      await loadDate(initDate, { initialH3: q.get("h3"), ignition, initial: true, skipQuery: true });
      const wf = q.get("whatif");
      if (wf && META.whatif.available && state.riskMode !== "fixed") {
        await applyWhatif(wf, { silent: true });
      }
      if (q.get("ignite") === "1") {
        const t = Number(q.get("t"));
        await runSpread({ initialT: isFinite(t) ? t : null });
      }
      hideLoading();
      state.booted = true;
      window.DEMO_READY = true;
      updateQuery();
    } catch (err) {
      console.error("boot failed", err);
      showFatal(err);
    }
  }
  function clampInt(raw, lo, hi, fallback) {
    const n = Number(raw);
    if (!isFinite(n) || raw === null || raw === "") return fallback;
    return clamp(Math.round(n), lo, hi);
  }

  // -------------------------------------------------------------------- map
  function initMap() {
    map = L.map("map", {
      preferCanvas: true,
      zoomControl: true,
      attributionControl: false,
      minZoom: 6.5,
      maxZoom: 13,
      zoomSnap: 0.25,
      maxBounds: [[-18.8, -57.9], [-15.2, -54.1]],
      maxBoundsViscosity: 0.55,
    });
    map.setView([-17.0, -56.0], 8);
    L.control.scale({ imperial: false, position: "bottomright" }).addTo(map);
    attribution = L.control.attribution({ prefix: false, position: "bottomright" })
      .addAttribution("&copy; OpenStreetMap contributors (optional basemap) &middot; H3 overlays: feasibility prototype")
      .addTo(map);
    const panes = {
      paneHoldout: 405, paneRisk: 410, paneSpread: 420, paneBurn: 430,
      paneObserved: 440, paneWind: 450, paneIgnition: 460,
    };
    Object.entries(panes).forEach(([name, z]) => {
      const pane = map.createPane(name);
      pane.style.zIndex = String(z);
      pane.style.pointerEvents = "none";
    });
    renderers = {
      holdout: L.canvas({ pane: "paneHoldout", padding: 0.6 }),
      risk: L.canvas({ pane: "paneRisk", padding: 0.6 }),
      spread: L.canvas({ pane: "paneSpread", padding: 0.6 }),
      burn: L.canvas({ pane: "paneBurn", padding: 0.6 }),
      observed: L.canvas({ pane: "paneObserved", padding: 0.6 }),
      wind: L.svg({ pane: "paneWind" }),
      selection: L.canvas({ pane: "paneIgnition", padding: 0.6 }),
    };
    groups = {
      holdout: L.layerGroup(),
      risk: L.layerGroup(),
      spread: L.layerGroup(),
      burn: L.layerGroup(),
      observed: L.layerGroup(),
      wind: L.layerGroup(),
      selection: L.layerGroup(),
      ignite: L.layerGroup(),
    };
    Object.values(groups).forEach((g) => g.addTo(map));
    map.on("click", onMapClick);
    window.addEventListener("resize", () => { if (map) map.invalidateSize(); });
    setBasemap(true);
  }
  function fitBoundsOnce() {
    if (fitted || !state.risk || !map) return;
    fitToAoi();
    fitted = true;
    setTimeout(() => { if (map) map.invalidateSize(); }, 120);
  }
  function fitToAoi() {
    if (!state.risk || !map) return;
    const rings = [];
    state.risk.cells.forEach((c) => { c.ring.forEach((pt) => rings.push(pt)); });
    if (rings.length) map.fitBounds(L.latLngBounds(rings), { padding: [18, 18] });
  }
  function fitSpreadBounds() {
    if (!map) return;
    const pts = [];
    spreadItems.forEach((it) => it.cell.ring.forEach((pt) => pts.push(pt)));
    if (state.ignition) pts.push([state.ignition.lat, state.ignition.lon]);
    if (!pts.length) return;
    map.fitBounds(L.latLngBounds(pts), {
      paddingTopLeft: [42, 74], paddingBottomRight: [42, 92],
      maxZoom: 11.25, animate: true, duration: 0.45,
    });
  }
  function setBasemap(on) {
    if (!map) return;
    tileErrors = 0; tileLoaded = 0;
    $("basemapNote").hidden = true;
    if (on) {
      if (!baseTiles) {
        baseTiles = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
          maxZoom: 19, opacity: 0.55, attribution: "", crossOrigin: false,
        });
        baseTiles.on("tileerror", () => {
          tileErrors += 1;
          if (tileErrors >= 6) $("basemapNote").hidden = false;
        });
        baseTiles.on("tileload", () => { tileLoaded += 1; });
        baseTiles.addTo(map);
        baseTiles.bringToBack();
      }
    } else if (baseTiles) {
      map.removeLayer(baseTiles);
      baseTiles = null;
    }
    state.show.basemap = !!on;
    const cb = $("layerBasemap");
    if (cb) cb.checked = !!on;
  }
  function addOrRemove(group, on) {
    if (!map || !group) return;
    if (on && !map.hasLayer(group)) group.addTo(map);
    if (!on && map.hasLayer(group)) map.removeLayer(group);
  }
  function applyLayerVisibility() {
    addOrRemove(groups.risk, state.show.risk);
    addOrRemove(groups.observed, state.show.observed);
    addOrRemove(groups.burn, state.show.burn);
    addOrRemove(groups.holdout, state.show.holdout);
  }

  // ------------------------------------------------------------- risk layer
  function buildRiskLayers() {
    if (!state.risk || riskLayers.length) return;
    groups.risk.clearLayers();
    riskLayers = [];
    riskLayerByH3 = new Map();
    for (const cell of state.risk.cells) {
      const layer = L.polygon(cell.ring, {
        pane: "paneRisk", renderer: renderers.risk, interactive: false,
        fillColor: META.risk_bins.missing_color, fillOpacity: RISK_FILL_OPACITY,
        color: "#625c50", weight: 0.45, opacity: 0.62,
      });
      groups.risk.addLayer(layer);
      riskLayers.push(layer);
      riskLayerByH3.set(cell.h3, layer);
    }
  }
  function renderRisk() {
    if (!state.risk) return;
    const spreadActive = !!state.spread;
    state.risk.cells.forEach((cell, i) => {
      const layer = riskLayers[i];
      if (!layer) return;
      const val = modeValue(cell, state.riskMode);
      layer.setStyle({
        fillColor: riskColor(val),
        fillOpacity: state.show.risk ? (spreadActive ? RISK_FILL_OPACITY_SPREAD : RISK_FILL_OPACITY) : 0,
        color: "#625c50",
        weight: 0.45,
        opacity: spreadActive ? 0.26 : 0.62,
      });
    });
    applyLayerVisibility();
  }
  function renderOverlays() {
    if (!state.risk) return;
    groups.observed.clearLayers();
    groups.burn.clearLayers();
    groups.holdout.clearLayers();
    for (const cell of state.risk.cells) {
      if (cell.observed) {
        groups.observed.addLayer(L.polygon(cell.ring, {
          pane: "paneObserved", renderer: renderers.observed, interactive: false,
          fill: false, color: "#111111", weight: 2.0, opacity: 0.95, dashArray: "5 3",
        }));
        groups.observed.addLayer(L.circleMarker([cell.lat, cell.lon], {
          pane: "paneObserved", renderer: renderers.observed, interactive: false,
          radius: 5, color: "#ffffff", weight: 2, fillColor: "#111111", fillOpacity: 1,
        }));
      }
      if (cell.burned_recent) {
        groups.burn.addLayer(L.polygon(cell.ring, {
          pane: "paneBurn", renderer: renderers.burn, interactive: false,
          fill: false, color: "#9a3412", weight: 1.35, opacity: 0.85, dashArray: "4 2",
        }));
      }
    }
    (state.risk.holdout_indices || []).forEach((idx) => {
      const cell = state.risk.cells[idx];
      if (!cell) return;
      groups.holdout.addLayer(L.polygon(cell.ring, {
        pane: "paneHoldout", renderer: renderers.holdout, interactive: false,
        fill: false, color: "#475569", weight: 1.1, opacity: 0.8, dashArray: "1 3",
      }));
    });
    applyLayerVisibility();
  }
  function highlightSelection(cell) {
    groups.selection.clearLayers();
    if (!cell) return;
    groups.selection.addLayer(L.polygon(cell.ring, {
      pane: "paneIgnition", renderer: renderers.selection, interactive: false,
      fill: false, color: "#ffffff", weight: 5.2, opacity: 0.95,
    }));
    groups.selection.addLayer(L.polygon(cell.ring, {
      pane: "paneIgnition", renderer: renderers.selection, interactive: false,
      fill: false, color: "#111111", weight: 2.8, opacity: 1, dashArray: "3 3",
    }));
  }
  function renderIgnitionMarker() {
    groups.ignite.clearLayers();
    if (!state.ignition) return;
    const icon = L.divIcon({
      className: "ignition-icon",
      html: '<div class="ignition-pin"></div>',
      iconSize: [30, 30], iconAnchor: [15, 15],
    });
    groups.ignite.addLayer(L.marker([state.ignition.lat, state.ignition.lon], {
      icon, pane: "paneIgnition", interactive: false, keyboard: false, zIndexOffset: 1000,
    }));
  }

  // -------------------------------------------------------------- static UI
  function buildStaticUI() {
    $("dateInput").min = DATES.date_min;
    $("dateInput").max = DATES.date_max;
    $("hourSelect").innerHTML = Array.from({ length: 24 }, (_, h) =>
      `<option value="${h}"${h === state.hour ? " selected" : ""}>${String(h).padStart(2, "0")}:00</option>`).join("");
    buildHud();
    buildModePill();
    buildRiskModes();
    buildRiskLegend();
    buildExamples();
    buildHorizonChips();
    buildPresets();
    buildEvidence();
    buildMethod();
    buildFooter();
  }
  function buildModePill() {
    const m = META.mode;
    const el = $("modePill");
    const isMock = !!m.mock_fallback;
    el.className = "pill " + (isMock ? "mock" : "real");
    el.textContent = isMock ? "mock fallback" : "live bridge + spread";
    el.title = `bridge=${m.bridge} · spread=${m.spread} · what-if=${m.whatif} · new-ignition=${m.new_ignition_available} · hourly weather=${m.hourly_weather}`;
  }
  function buildHud() {
    const d = META.disclosure || {};
    const f3 = (x) => (isNum(x) ? Number(x).toFixed(3) : "n/a");
    const chips = [];
    chips.push(`<span class="hud-chip">Temporal 2024 PR-AUC <b>${f3(d.temporal_pr_auc_fixed_meta)}</b> fixed meta &middot; <b>${f3(d.temporal_pr_auc_bridge_full)}</b> BridgeNet &middot; <b>${f3(d.temporal_pr_auc_single_model)}</b> single-model &middot; base rate <b>${isNum(d.base_rate_pct) ? d.base_rate_pct.toFixed(3) : "n/a"}%</b></span>`);
    chips.push(`<span class="hud-chip">Phase-1 spatial-block holdout PR-AUC <b>${f3(d.spatial_holdout_pr_auc_fixed_meta)}</b> fixed meta &middot; <b>${f3(d.spatial_holdout_pr_auc_single_model)}</b> single-model &middot; BridgeNet holdout <b>not evaluated</b> (base experts saw block)</span>`);
    chips.push(`<span class="hud-chip">Spread <b>unvalidated kinematic heuristic</b> &middot; archived hindsight weather</span>`);
    if (d.temporal_pr_auc_new_ignition_heuristic != null) {
      chips.push(`<span class="hud-chip">New-ignition heuristic PR-AUC <b>${f3(d.temporal_pr_auc_new_ignition_heuristic)}</b> vs detection labels (target mismatch; illustrative)</span>`);
    }
    $("hud").innerHTML =
      `<span class="hud-strong">Model score, not a forecast</span>` +
      `<span class="hud-note">AQUA_M-T detection likelihood &mdash; includes persistence/ongoing fire on recently burned cells; <b>not a new-ignition probability</b>.` +
      `<span class="hud-sep"> | </span></span>` + chips.join("");
  }
  function updateBanners() {
    const rb = $("riskBanner");
    if (!rb) return;
    rb.className = "map-banner";
    if (state.riskMode === "new_ignition") {
      rb.classList.add("newign");
      rb.innerHTML = '<span class="b-dot"></span>NEW-IGNITION HEURISTIC (burn-scar suppressed) &middot; p_bridge &times; (1 &minus; 0.9&middot;burn_scar) &middot; illustrative, not validated';
    } else if (state.riskMode === "fixed") {
      rb.innerHTML = '<span class="b-dot"></span>FIXED-META DETECTION LIKELIHOOD &middot; baseline stack (no dynamic gate) &middot; includes persistence on recently burned cells';
    } else {
      rb.innerHTML = '<span class="b-dot"></span>ACTIVE-FIRE DETECTION LIKELIHOOD &middot; persistence included on recently burned cells &middot; not new-ignition probability';
    }
    const mb = $("mockBanner");
    if (mb) {
      const mock = !!(META.mode && META.mode.mock_fallback);
      mb.hidden = !mock;
      if (mock) {
        mb.textContent = "Mock fallback: real bridge/spread artifacts are not fully loaded (" +
          "bridge=" + (META.mode.bridge || "?") + ", spread=" + (META.mode.spread || "?") +
          "). Numbers are placeholders for UI development.";
      }
    }
    const el = $("modePill");
    if (el) {
      const isMock = !!(META.mode && META.mode.mock_fallback);
      el.className = "pill " + (isMock ? "mock" : "real");
      el.textContent = isMock ? "mock fallback" : "live bridge + spread";
    }
  }
  function buildRiskModes() {
    const wrap = $("riskModeButtons");
    wrap.innerHTML = "";
    META.risk_modes.forEach((mode) => {
      if (!mode.available) return;
      const short = RISK_MODE_SHORT[mode.id] || [mode.short || mode.label, ""];
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.mode = mode.id;
      btn.title = mode.description + (mode.burn_scar_suppressed ? " Caveat: " + (META.new_ignition.note || "") : "");
      btn.innerHTML = `<span>${esc(short[0])}</span><small>${esc(short[1])}</small>`;
      btn.addEventListener("click", () => setRiskMode(mode.id));
      wrap.appendChild(btn);
    });
    updateRiskModeButtons();
  }
  function updateRiskModeButtons() {
    document.querySelectorAll("#riskModeButtons button").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === state.riskMode);
    });
  }
  function buildRiskLegend() {
    const bins = META.risk_bins;
    let html = '<div class="lg-legend-head"><span>Score bins (fixed 2024 breaks)</span><span class="legend-opacity">40% map fill</span></div><div class="legend-bin-grid">';
    bins.labels.forEach((lab, i) => {
      html += `<div class="lg-item"><span class="lg-sw" style="background:${bins.colors[i]}"></span><span>${esc(lab)}</span></div>`;
    });
    html += '</div><div class="lg-legend-head">Overlays</div><div class="legend-overlay-grid">';
    html += '<div class="lg-item"><span class="lg-line"></span>Observed AQUA_M-T + centroid</div>';
    html += '<div class="lg-item"><span class="lg-line burn"></span>Recent burn (prior 30 d)</div>';
    html += '<div class="lg-item"><span class="lg-line holdout"></span>Spatial holdout cell</div>';
    html += '<div class="lg-item"><span class="lg-dot"></span>Ignition / selected cell</div>';
    html += '</div>';
    $("riskLegend").innerHTML = html;
  }
  function buildExamples() {
    const wrap = $("exampleChips");
    wrap.innerHTML = '<span class="ex-label">Demo cells</span>';
    (META.examples || []).forEach((ex) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "ex-chip" + (ex.h3 === state.selectedH3 ? " active" : "");
      btn.dataset.h3 = ex.h3;
      btn.title = ex.label + " — " + ex.note;
      const burn = ex.burned_recent ? '<span class="ex-burn" title="Prior 30-day fire">&#9679;</span>' : "";
      btn.innerHTML = `${esc(EXAMPLE_SHORT[ex.h3] || ex.label)}${burn}`;
      btn.addEventListener("click", () => onExampleClick(ex.h3));
      wrap.appendChild(btn);
    });
  }
  function buildHorizonChips() {
    const chips = META.horizons.map((h) =>
      `<button type="button" class="chip" data-h="${h}">${h} h</button>`).join("");
    $("horizonChips").innerHTML = chips;
    $("barHorizon").innerHTML = META.horizons.map((h) =>
      `<button type="button" class="chip small" data-h="${h}">${h}h</button>`).join("");
    document.querySelectorAll("#horizonChips .chip, #barHorizon .chip").forEach((b) => {
      b.addEventListener("click", () => onHorizonClick(Number(b.dataset.h)));
    });
    updateHorizonUI();
  }
  function updateHorizonUI() {
    document.querySelectorAll("#horizonChips .chip, #barHorizon .chip").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.h) === state.horizon);
    });
    $("timeSlider").max = String(state.spread ? state.spreadHorizon : state.horizon);
    $("timeMax").textContent = (state.spread ? state.spreadHorizon : state.horizon) + " h";
  }
  function buildPresets() {
    const wrap = $("whatifPresets");
    wrap.innerHTML = "";
    META.whatif.presets.forEach((p) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset";
      btn.dataset.preset = p.id;
      btn.title = p.description;
      btn.innerHTML = `<span>${esc(p.label)}</span><small>${esc(p.tag || "coupled preset")}</small>`;
      btn.addEventListener("click", () => applyWhatif(p.id));
      wrap.appendChild(btn);
    });
    renderWhatif();
  }
  function buildFooter() {
    $("sideFooter").innerHTML =
      `Local feasibility demo &middot; <code>python demo/server.py --port 8765</code> &middot; BridgeNet 2024 + res-8 spread &middot; ` +
      `API: <code>/api/health</code>, <code>/api/meta</code>, <code>/api/risk</code>, <code>/api/cell</code>, <code>/api/spread</code>, <code>/api/whatif</code><br>` +
      `Not operational; not a forecast. OSM basemap tiles &copy; OpenStreetMap contributors.`;
  }
  function buildMethod() {
    const g = META.gate || {};
    const d = META.disclosure || {};
    const variation = g.variation && g.variation.ranges ? g.variation.ranges : {};
    const rangeText = Object.keys(variation).length
      ? Object.entries(variation).map(([k, v]) => `${k} ${v[0].toFixed(3)}–${v[1].toFixed(3)}`).join(", ")
      : "n/a";
    const posBurned = isNum(d.positives_on_burned_recent) && isNum(d.positives_total)
      ? `${fmtInt(d.positives_on_burned_recent)} of ${fmtInt(d.positives_total)} 2024 positives (${fmtPct(d.share_positives_on_burned_recent, 1)}) are on cells with prior-30-day fire`
      : "most high-score cells on the demo day have prior-30-day fire";
    const abl = (META.bridge_ablations || []);
    const pooledRow = abl.find((r) => /pooled/.test(r.model || ""));
    const pooledTxt = pooledRow && isNum(pooledRow.pr_auc) ? Number(pooledRow.pr_auc).toFixed(3) : "0.233";
    const overall = (g.variation && g.variation.overall) || {};
    const ovPct = (k) => (isNum(overall[k]) ? Math.round(overall[k] * 100) + "%" : "—");
    const ablationRows = abl.length
      ? `<table class="mini-table"><tr><th>2024 ablation</th><th>PR-AUC</th><th>vs fixed</th></tr>` +
        abl.map((r) => `<tr><td>${esc(r.model)}</td><td>${isNum(r.pr_auc) ? r.pr_auc.toFixed(4) : "—"}</td><td>${isNum(r.delta_pr_auc_vs_fixed) ? (r.delta_pr_auc_vs_fixed >= 0 ? "+" : "") + r.delta_pr_auc_vs_fixed.toFixed(4) : "—"}</td></tr>`).join("") +
        `</table>`
      : "";
    $("methodBody").innerHTML = `
      <h3>What the score is</h3>
      <p><b>Primary target:</b> AQUA_M-T active-fire <em>detection</em> likelihood (model score), not ignition and not burned area. A high score on a recently burned cell usually means <b>ongoing / persistent fire</b>. The target-day label includes continuation; ${esc(posBurned)}. ${esc((META.new_ignition.note || ""))}</p>
      <h3>BridgeNet</h3>
      <p>Seven frozen specialist models (weather, wind, fire_history, road, terrain, settlement, fuel) feed a non-negative fixed meta stack (<code>p_fixed</code>). BridgeNet adds a per-cell-day softmax gate over the 7 experts plus a pooled 4-term cross-domain residual.</p>
      <div class="eq">L_k  = logit(clip(p_k, 1e-7, 1-1e-7))          # frozen expert logits
g    = softmax(a + Z B^T)                     # 5 context drivers
p_gate = sigmoid(b_g + s_g * sum_k g_k L_k)   # gate-only ablation
p_full = sigmoid(b + s * sum_k g_k L_k + sum_j v_j I_j)</div>
      <p><b>Gate drivers (5):</b> city proximity (built-up distance), heavy rain (30-day rain), road density, wind, recently burned (days since fire). <b>Cross terms (4):</b> road&times;wind, built-up&times;rain, slope&times;wind, burned&times;neighbour fire. Fit on 2023 calibration only; 2024 untouched. Expert logits are never refit.</p>
      <p><b>How dynamic are the weights?</b> The gate is context-dependent per cell-day. Across 2024 context-slice means the movement is modest (${esc(rangeText)}; mean L1 distance from the fixed prior ~${esc(isNum(g.variation && g.variation.mean_l1_distance_from_prior) ? g.variation.mean_l1_distance_from_prior.toFixed(3) : "0.069")}; entropy ~1.11 vs max ln 7 = 1.95), but individual near-city cells shift more — select the <b>Near city</b> demo cell (86a859397ffffff) and compare its weight bars with the 2024 overall means (weather ${esc(ovPct("weather"))}, fire_history ${esc(ovPct("fire_history"))}, terrain ${esc(ovPct("terrain"))}). <b>fire_history remains the argmax expert in ~99.9% of rows</b>; what changes is continuous re-weighting among fire_history, weather and terrain, not regime switching. Road/settlement weights stay near 0, and the heavy-rain slice has only ~6 positives in 2024, so treat that slice cautiously. What-if presets move those weights through coupled context drivers; the weight card shows baseline (ghost) vs scenario bars.</p>
      <p><b>Does the dynamic gate improve accuracy?</b> Only marginally on temporal PR-AUC: BridgeNet full <b>${esc(d3(d.temporal_pr_auc_bridge_full))}</b> vs fixed meta <b>${esc(d3(d.temporal_pr_auc_fixed_meta))}</b> (gate-only ${esc(d3(d.temporal_pr_auc_bridge_gate))}). A true spatial-block holdout for BridgeNet is <b>not evaluated</b>: its frozen base experts were trained on 2020–2022 including the phase-1 eastern holdout cells, so a holdout-cell score would not be unseen-block evidence. The valid phase-1 block reference is fixed meta <b>${esc(d3(d.spatial_holdout_pr_auc_fixed_meta))}</b> and single all-feature <b>${esc(d3(d.spatial_holdout_pr_auc_single_model))}</b>. The pooled-logistic comparator is the strongest variant on temporal PR-AUC (~${esc(pooledTxt)}), but it has no dynamic gate or what-if; it is reported for honesty, not shown on the map. So the dynamic gate buys interpretability and coupled scenario exploration, not a large temporal accuracy gain — an honest, mixed result.</p>
      ${ablationRows}
      <p class="fine">${esc(META.bridge_metrics && META.bridge_metrics.notes ? META.bridge_metrics.notes : "")} Model version: ${esc(META.bridge_model_version || "bridge_model.json")}.</p>
      <h3>New-ignition heuristic</h3>
      <p><code>p_new_ignition = p_bridge_full * (1 - 0.9 * burn_scar_30d)</code>, where <code>burn_scar_30d = 1</code> if days since prior fire &le; 30. This is a <b>clearly-labelled heuristic</b>, not a trained or validated new-ignition model; the detection labels include persistence, so its PR-AUC against detection labels (~0.078) is not a like-for-like validation. It exists to separate &ldquo;ongoing fire likelihood&rdquo; from &ldquo;unburned-cell ignition context&rdquo; in the demo.</p>
      <h3>What-if presets</h3>
      <p>Four curated, coupled context levers (Dry &amp; windy, Post-rain, Near city, Recently burned) modify related gate/cross inputs together; <b>expert logits are frozen</b> and <code>p_fixed</code> is unchanged. No arbitrary independent sliders are offered. Scenario outputs are sensitivity illustrations, not forecasts or causal claims. Because the gate is close to its fixed prior, score deltas are small; the largest visible scenario effect is the burn-scar suppression under &ldquo;Recently burned&rdquo; in the new-ignition view.</p>
      <h3>Local spread (res 8)</h3>
      <p><code>simulate_spread(lat, lon, local_date, start_hour, horizon_hours, radius_km)</code> builds a res-8 mesh within 25 km (AOI parents only), runs earliest-arrival (Dijkstra-style) spread using hourly archived weather (wind, RH, rain, temperature), parent-res-6 fuel/terrain/road context, and a burn mask: parents with prior 30-day fire carry low residual fuel (ROS &times;0.12) and are still traversable; water/built-up/low-fuel hard masks are impassable. <b>Burnable = not hard-masked and not recently burned</b>; a recently burned cell reached at residual fuel is flagged <code>burned_recent</code> and shown dashed brown. <b>Head-fire bearing</b> is the distance-weighted mean bearing of the leading reached cells (&ge;80% of max distance), not a single farthest cell; the farthest cell is shown separately (and its bearing is noisy).</p>
      <p><b>Unvalidated kinematic heuristic &mdash; not a forecast.</b> Weather is archived 2024 reanalysis (hindsight, not forecast); fuel/moisture/wind/road/burn factors are illustrative and uncalibrated; no spotting, suppression, vortices or calibrated fuel moisture; parent-res-6 covariates are sampled to res 8. Expected winds on 2024-09-12 12:00 are from N/SSE, so the clean unburned example spreads south/SSE. Igniting a recently burned parent runs at residual fuel and is flagged (small footprint); water/built-up/low-fuel parents block ignition. 1&ndash;6 h are the most defensible horizons; 12 h is low confidence and 24 h speculative.</p>
      <h3>Data sources</h3>
      <ul>
        <li>Labels: INPE BDQueimadas AQUA_M-T reference-like active-fire detections (${esc((META.sources || {}).labels || "")}).</li>
        <li>Weather: Open-Meteo ERA5 archive (hindsight); hourly 2024 table for spread.</li>
        <li>Static context: ESA WorldCover 2021, Copernicus DEM GLO-30, OpenStreetMap (2026 snapshot), INPE fire history.</li>
        <li>Bridge/spread artifacts: <code>artifacts/bridge_predictions.parquet</code>, <code>artifacts/bridge/bridge_model.json</code>, <code>src/h3wildfire/spread.py</code>.</li>
      </ul>
      <h3>Limitations</h3>
      <ul>${(META.limitations || []).map((x) => `<li>${esc(x)}</li>`).join("")}</ul>
    `;
  }

  // ----------------------------------------------------------------- dates
  async function loadDate(date, opts) {
    opts = opts || {};
    if (!DATES.dates.includes(date)) { showToast("Date " + date + " is not available", "error"); return false; }
    stopPlayback();
    clearSpread({ silent: true });
    clearWhatif({ silent: true });
    state.date = date;
    $("dateInput").value = date;
    updateDateNav();
    let payload;
    try {
      payload = await api("/api/risk?date=" + encodeURIComponent(date));
    } catch (err) {
      showToast("Could not load risk for " + date + ": " + err.message, "error");
      throw err;
    }
    state.risk = payload;
    state.cellsByH3 = new Map(payload.cells.map((c) => [c.h3, c]));
    buildRiskLayers();
    renderRisk();
    renderOverlays();
    fitBoundsOnce();
    const target = (opts.initialH3 && state.cellsByH3.has(opts.initialH3))
      ? opts.initialH3
      : payload.suggested_ignition.h3;
    await selectCellH3(target, {
      setIgnition: true,
      ignition: opts.ignition || null,
      fly: false,
      skipRenderWhatif: true,
    });
    updateExampleChips();
    renderTopList();
    updateBanners();
    document.title = date + " - Pantanal FireBridge (feasibility demo)";
    if (!opts.skipQuery) updateQuery();
    return true;
  }
  function updateDateNav() {
    const i = DATES.dates.indexOf(state.date);
    $("datePrev").disabled = i <= 0;
    $("dateNext").disabled = i < 0 || i >= DATES.dates.length - 1;
    $("dateInput").value = state.date || DATES.default;
  }
  async function setDate(date) {
    if (!date || date === state.date) return;
    await loadDate(date, {});
  }
  function stepDate(delta) {
    const i = DATES.dates.indexOf(state.date);
    const j = clamp(i + delta, 0, DATES.dates.length - 1);
    if (j !== i) setDate(DATES.dates[j]);
  }

  // ---------------------------------------------------------- selection etc.
  async function selectCellH3(h3, opts) {
    opts = opts || {};
    const cell = state.cellsByH3.get(h3);
    if (!cell) return;
    state.selectedH3 = h3;
    if (opts.setIgnition) {
      const p = opts.ignition || { lat: cell.lat, lon: cell.lon };
      setIgnitionPoint(p.lat, p.lon, h3, { silent: true });
    }
    highlightSelection(cell);
    let payload = null;
    try {
      payload = await api("/api/cell?date=" + encodeURIComponent(state.date) + "&h3=" + encodeURIComponent(h3));
    } catch (err) {
      showToast("Could not load cell: " + err.message, "error");
    }
    state.cell = payload;
    renderSelected();
    renderWeights();
    renderContext();
    renderWhatif();
    updateExampleChips();
    renderTopList();
    updateIgnitionMeta();
    if (opts.fly) {
      map.setView([cell.lat, cell.lon], Math.max(map.getZoom(), 10.5), { animate: true, duration: 0.4 });
    }
    if (!opts.skipQuery) updateQuery();
  }
  function setIgnitionPoint(lat, lon, h3, opts) {
    opts = opts || {};
    state.ignition = { lat: Number(lat), lon: Number(lon), h3: h3 };
    $("latInput").value = Number(lat).toFixed(4);
    $("lonInput").value = Number(lon).toFixed(4);
    renderIgnitionMarker();
    updateIgnitionMeta();
    updateMapHint();
    if (opts.silent !== true) updateQuery();
  }
  async function pickCell(h3, opts) {
    opts = opts || {};
    const cell = state.cellsByH3 && state.cellsByH3.get(h3);
    if (!cell) return;
    clearSpread({ silent: true });
    clearWhatif({ silent: true });
    const lat = opts.lat != null ? opts.lat : cell.lat;
    const lon = opts.lon != null ? opts.lon : cell.lon;
    setIgnitionPoint(lat, lon, h3, { silent: true });
    await selectCellH3(h3, { setIgnition: false, fly: !!opts.fly });
    updateQuery();
  }
  function onMapClick(e) {
    const lat = e.latlng.lat, lon = e.latlng.lng;
    if (!inAoi(lat, lon)) {
      showToast("Ignition must be inside the AOI bbox (lon -57..-55, lat -18..-16).", "error");
      return;
    }
    const cell = nearestCell(lat, lon);
    if (!cell) return;
    pickCell(cell.h3, { lat, lon, fly: false });
  }
  async function onSetPointClick() {
    const lat = Number($("latInput").value), lon = Number($("lonInput").value);
    if (!isFinite(lat) || !isFinite(lon)) { showToast("Enter numeric latitude and longitude.", "error"); return; }
    if (!inAoi(lat, lon)) { showToast("Point must be inside the AOI bbox (lon -57..-55, lat -18..-16).", "error"); return; }
    const cell = nearestCell(lat, lon);
    if (!cell) return;
    await pickCell(cell.h3, { lat, lon, fly: true });
  }
  async function onExampleClick(h3) {
    if (!state.cellsByH3) return;
    if (state.date !== META.default_date) {
      await loadDate(META.default_date, { initialH3: h3, skipQuery: false });
      return;
    }
    await pickCell(h3, { fly: true });
  }
  function updateExampleChips() {
    document.querySelectorAll("#exampleChips .ex-chip").forEach((b) => {
      b.classList.toggle("active", b.dataset.h3 === state.selectedH3);
    });
  }
  function setRiskMode(mode) {
    if (!META.risk_modes.some((m) => m.id === mode && m.available)) return;
    if (state.riskMode === mode) return;
    state.riskMode = mode;
    clearWhatif({ silent: true });
    updateRiskModeButtons();
    renderRisk();
    renderSelected();
    renderWeights();
    renderTopList();
    updateBanners();
    updateQuery();
  }

  // ------------------------------------------------------------ selected etc.
  function renderSelected() {
    const c = state.cell;
    if (!c) return;
    const mode = state.riskMode;
    const val = mode === "fixed" ? c.risk.p_fixed : mode === "new_ignition" ? c.risk.p_new_ignition : c.risk.p_bridge_full;
    $("cellH3").textContent = c.h3;
    $("cellCoords").textContent = c.lat.toFixed(4) + ", " + c.lon.toFixed(4);
    const badges = [];
    if (c.burn.burned_recent) badges.push('<span class="badge burn">prior 30 d fire</span>');
    else badges.push('<span class="badge clean">no prior 30 d fire</span>');
    if (c.observed) badges.push('<span class="badge obs">observed</span>');
    if (c.is_holdout) badges.push('<span class="badge holdout">spatial holdout</span>');
    if (mode === "new_ignition") badges.push('<span class="badge newign">heuristic</span>');
    $("cellBadges").innerHTML = badges.join("");

    $("scoreLabel").textContent = mode === "fixed"
      ? "AQUA_M-T detection likelihood · fixed meta"
      : mode === "new_ignition"
        ? "New-ignition heuristic · burn-scar suppressed"
        : "AQUA_M-T detection likelihood · BridgeNet";
    $("scoreValue").textContent = fmtP(val);
    $("scoreValue").className = "score-value" + (mode === "new_ignition" ? " heuristic" : "");
    // rank within the current score view
    let rankTxt = "";
    if (state.risk) {
      const vals = state.risk.cells.map((x) => modeValue(x, mode)).filter(isNum);
      const above = vals.filter((x) => x > (val == null ? Infinity : val)).length;
      const rank = above + 1;
      rankTxt = "rank #" + rank + " of " + vals.length + " · top " + ((rank / vals.length) * 100).toFixed(1) + "%";
    }
    const burnedPhrase = c.burn.burned_recent
      ? "prior 30 d fire → detection score includes persistence"
      : "no prior 30 d fire (unburned context)";
    $("scoreSub").textContent = rankTxt + " · " + burnedPhrase;

    const r = c.risk;
    const cmp = [];
    cmp.push(["Fixed meta", r.p_fixed, mode === "fixed"]);
    cmp.push(["Bridge gate", r.p_bridge_gate, false]);
    cmp.push(["Bridge full", r.p_bridge_full, mode === "bridge"]);
    if (r.p_new_ignition != null) cmp.push(["New-ignition heur.", r.p_new_ignition, mode === "new_ignition"]);
    let cmpHtml = cmp.map(([label, v, active]) =>
      `<div class="cmp-row"${active ? ' style="font-weight:700"' : ""}><span>${esc(label)}</span><b>${fmtP(v)}</b></div>`).join("");
    if (isNum(r.delta_bridge_vs_fixed)) {
      const up = r.delta_bridge_vs_fixed >= 0;
      cmpHtml += `<div class="cmp-row delta"><span>Bridge − fixed</span><b class="${up ? "up" : "down"}">${up ? "+" : ""}${r.delta_bridge_vs_fixed.toFixed(4)}</b></div>`;
    }
    $("scoreCompare").innerHTML = cmpHtml;

    const notice = $("burnNotice");
    if (c.burn.burned_recent) {
      notice.className = "notice";
      notice.hidden = false;
      notice.innerHTML = `<strong>Recently burned / active (prior 30 d).</strong> ${esc(c.burn.warning || "")}`;
    } else if (c.observed) {
      notice.className = "notice ok";
      notice.hidden = false;
      notice.innerHTML = `<strong>Observed AQUA_M-T positive on this date (label=1), no prior 30 d fire in the cell.</strong> Clean unburned context; useful as an illustrative ignition location. Detection score still refers to detection likelihood, not ignition probability.`;
    } else {
      notice.className = "notice ok";
      notice.hidden = false;
      notice.innerHTML = `<strong>No prior 30-day AQUA_M-T detection in this cell (unburned context).</strong> The default ignition example is chosen from unburned cells; top detection-likelihood cells are often recently burned.`;
    }
    const ni = $("newIgnNotice");
    if (mode === "new_ignition") {
      ni.hidden = false;
      ni.innerHTML = `<strong>New-ignition heuristic view:</strong> ${esc(META.new_ignition.formula)}. This is an illustrative burn-scar suppression heuristic, not a trained or validated new-ignition model. It deliberately demotes recently burned cells; the detection score on those cells remains high (persistence).`;
    } else {
      ni.hidden = true;
      ni.innerHTML = "";
    }
  }
  function renderWeights() {
    const c = state.cell;
    const wrap = $("weightBars");
    if (!c) { wrap.innerHTML = ""; return; }
    let baseList = null, scenList = null, tag = "dynamic gate", note = "";
    const fixedWeights = (META.gate && META.gate.fixed_weights) || [];
    const fixedMap = weightMap(fixedWeights);
    const whatifActive = state.whatif && state.riskMode !== "fixed";
    if (state.riskMode === "fixed") {
      baseList = fixedWeights;
      tag = "fixed meta";
      note = "Fixed 2023 meta weights (from artifacts/meta.json). The dynamic gate is not used in this view.";
    } else if (whatifActive && state.whatif.base && state.whatif.scenario) {
      baseList = (state.whatif.base.weights || [])
        .map((w) => Object.assign({}, w, { color: expertMeta(w.key).color, label: expertMeta(w.key).label }));
      scenList = state.whatif.scenario.weights || [];
      tag = "scenario · baseline ghost";
      note = "Scenario bars (solid) vs baseline (ghost, thin marker). Expert logits are frozen; gate weights move with the coupled context, while detection-score deltas stay modest because the frozen expert logits dominate. Not a forecast; deltas in percentage points (pp).";
    } else if (META.gate.dynamic && c.weights && c.weights.length) {
      baseList = c.weights;
      tag = "dynamic gate";
      const ov = (META.gate && META.gate.variation && META.gate.variation.overall) || {};
      const cm = weightMap(baseList);
      const wOf = (k) => (cm[k] ? (cm[k].weight * 100).toFixed(1) + "%" : "—");
      const ovOf = (k) => (isNum(ov[k]) ? (ov[k] * 100).toFixed(1) + "%" : "—");
      note = "Gate = softmax(a + ZBᵀ) over 5 context drivers (city proximity, heavy rain, road density, wind, recent burn) with 7 frozen experts. Weights are dynamic: overall 2024 means fire_history " + ovOf("fire_history") + ", weather " + ovOf("weather") + ", terrain " + ovOf("terrain") + "; this cell (baseline) fire_history " + wOf("fire_history") + ", weather " + wOf("weather") + ", terrain " + wOf("terrain") + ". fire_history remains the argmax expert in ~99.9% of rows — continuous re-weighting among fire_history/weather/terrain, not regime switching; road/settlement stay near 0. What-if moves weights with coupled context. Temporal PR-AUC " + d3(META.disclosure && META.disclosure.temporal_pr_auc_bridge_full) + " vs fixed meta " + d3(META.disclosure && META.disclosure.temporal_pr_auc_fixed_meta) + " → dynamic weighting is an interpretability/feasibility feature, not a material temporal accuracy win; treat scenarios as sensitivities, not forecasts.";
    } else {
      baseList = fixedWeights;
      tag = "fixed meta (mock)";
      note = (META.gate && META.gate.source) || "Fixed meta weights.";
    }
    const scenMap = weightMap(scenList);
    const keys = [];
    (baseList || []).forEach((w) => { if (w && w.key != null && !keys.includes(w.key)) keys.push(w.key); });
    (scenList || []).forEach((w) => { if (w && w.key != null && !keys.includes(w.key)) keys.push(w.key); });
    const rows = keys.map((key) => {
      const em = expertMeta(key);
      const bw = baseList ? (baseList.find((w) => w.key === key) || {}).weight : null;
      const sw = scenList ? (scenMap[key] ? scenMap[key].weight : null) : null;
      const useW = sw != null ? sw : (bw != null ? bw : 0);
      const baseW = bw != null ? bw : useW;
      const color = em.color || "#64748b";
      const fillW = clamp(useW * 100, 0, 100);
      const baseWpct = clamp(baseW * 100, 0, 100);
      const delta = (scenList && sw != null && bw != null) ? (sw - bw) * 100 : null;
      const pVal = weightMap(c.weights || [])[key] && weightMap(c.weights || [])[key].p;
      const title = em.label + (pVal != null ? " · expert score p=" + fmtP(pVal) : "") + " · weight " + (useW * 100).toFixed(1) + "%";
      return `<div class="w-row" title="${esc(title)}">
        <div class="w-label"><span class="w-dot" style="background:${color}"></span>${esc(em.label)}</div>
        <div class="w-track">
          ${scenList ? `<div class="w-base" style="width:${baseWpct}%;background:${color}"></div><div class="w-marker" style="left:${baseWpct}%"></div>` : ""}
          <div class="w-fill" style="width:${fillW}%;background:${color}"></div>
        </div>
        <div class="w-val">${(useW * 100).toFixed(1)}%${delta != null ? `<span class="w-delta">${delta >= 0 ? "+" : ""}${delta.toFixed(2)} pp</span>` : ""}</div>
      </div>`;
    }).join("");
    wrap.innerHTML = rows;
    $("weightsMode").textContent = tag;
    $("weightsMode").className = "tag" + (tag === "scenario · baseline ghost" ? " warn" : " muted");
    $("weightNote").textContent = note;
  }
  function renderContext() {
    const c = state.cell;
    if (!c) return;
    const x = c.context;
    const d = state.date;
    $("contextDate").textContent = d;
    const cards = [];
    const rain = x.rain_30d_mm;
    cards.push({
      label: "30-day rain",
      value: fmtNum(rain, 1, " mm"),
      sub: `7 d ${fmtNum(x.rain_7d_mm, 1, " mm")} · RH ${fmtNum(x.rh_pct, 0, "%")} · dry spell ${fmtNum(x.dry_spell_days, 0, " d")}`,
      tone: isNum(rain) && rain < 1 ? "dry" : "ok",
      tag: isNum(rain) && rain < 1 ? "dry" : "wet",
    });
    cards.push({
      label: "Prior 30-day fire",
      value: x.prior_30d_detections > 0 ? fmtInt(x.prior_30d_detections) + " detections" : "none",
      sub: `days since fire ${x.days_since_fire == null ? "n/a" : fmtNum(x.days_since_fire, 0)} · neighbour 30 d ${fmtInt(x.neighbor_30d_detections)}`,
      tone: x.burned_recent ? "burn" : "ok",
      tag: x.burned_recent ? "burn scar" : "clean",
    });
    cards.push({
      label: "Wind (daily mean)",
      value: fmtNum(x.wind_speed_kmh, 1, " km/h"),
      sub: `from ${x.wind_from_compass || compass(x.wind_from_deg)} ${fmtNum(x.wind_from_deg, 0, "°")} → toward ${x.wind_toward_compass || compass(x.wind_toward_deg)} ${fmtNum(x.wind_toward_deg, 0, "°")} · gust ${fmtNum(x.wind_gust_kmh, 1, " km/h")} <span class="wind-arrow" style="transform:rotate(${isNum(x.wind_toward_deg) ? x.wind_toward_deg : 0}deg);display:inline-block">&#8593;</span>`,
      tone: "",
      tag: "",
    });
    cards.push({
      label: "City / built-up",
      value: fmtNum(x.dist_builtup_km, 2, " km"),
      sub: `built-up ${fmtPct(x.builtup_frac, 1)} · settlement ${fmtNum(x.dist_settlement_km, 1, " km")} · ${fmtInt(x.osm_place_count)} OSM places`,
      tone: isNum(x.dist_builtup_km) && x.dist_builtup_km < 1.5 ? "near" : "",
      tag: isNum(x.dist_builtup_km) && x.dist_builtup_km < 1.5 ? "near city" : "",
    });
    cards.push({
      label: "Roads & access",
      value: fmtNum(x.road_density_km_per_km2, 3, " km/km²"),
      sub: `nearest road ${fmtNum(x.dist_road_m, 0, " m")} · ${fmtInt(x.osm_place_count)} places`,
      tone: isNum(x.road_density_km_per_km2) && x.road_density_km_per_km2 > 0.5 ? "near" : "",
      tag: isNum(x.road_density_km_per_km2) && x.road_density_km_per_km2 > 0.5 ? "roaded" : "",
    });
    cards.push({
      label: "Season & terrain",
      value: x.season_phase === "dry" ? "Dry season" : "Wet season",
      sub: `elev ${fmtNum(x.elev_m, 1, " m")} · slope ${fmtNum(x.slope_deg, 1, "°")} · ${esc(x.season || "")}`,
      tone: x.season_phase === "dry" ? "dry" : "",
      tag: x.season_phase === "dry" ? "fire season" : "",
    });
    cards.push({
      label: "Fuel / land cover",
      value: `${esc(x.fuel_dominant || "mixed")} ${fmtPct(x.fuel_dominant_frac, 0)}`.trim(),
      sub: `burnable ${fmtPct(x.fuel_burnable_frac, 1)} · tree ${fmtPct(x.fuel_tree_frac, 1)} · grass ${fmtPct(x.fuel_grass_frac, 1)} · wetland ${fmtPct(x.fuel_wetland_frac, 1)} · water ${fmtPct(x.fuel_water_frac, 1)}`,
      tone: "ok",
      tag: "fuel proxy",
    });
    cards.push({
      label: "Label & split",
      value: x.observed ? "Observed positive" : "Not observed",
      sub: `AQUA_M-T label=1 means detection, not ignition; ${c.is_holdout ? "spatial holdout cell" : "seen cell"} · ${state.date}`,
      tone: x.observed ? "burn" : "",
      tag: c.is_holdout ? "holdout" : "seen",
    });
    $("contextGrid").innerHTML = cards.map((k) => `
      <div class="ctx ${k.tone || ""}">
        <div class="c-label">${esc(k.label)}${k.tag ? ` <span class="c-tag ${k.tone || ""}">${esc(k.tag)}</span>` : ""}</div>
        <div class="c-val">${k.value}</div>
        <div class="c-sub">${k.sub}</div>
      </div>`).join("");
  }

  // ----------------------------------------------------------------- whatif
  function renderWhatif() {
    const available = !!(META.whatif && META.whatif.available);
    const blockedByMode = state.riskMode === "fixed";
    const presets = document.querySelectorAll("#whatifPresets .preset");
    presets.forEach((b) => {
      b.disabled = !available || blockedByMode;
      b.classList.toggle("active", state.whatifPreset === b.dataset.preset);
    });
    const body = $("whatifBody");
    $("whatifReset").hidden = !state.whatif;
    if (!available) {
      body.innerHTML = `<p class="fine">What-if scenarios are unavailable: ${esc((META.whatif && META.whatif.reason) || "bridge inference not loaded")}</p>`;
      return;
    }
    if (blockedByMode) {
      body.innerHTML = `<p class="fine">Scenarios are BridgeNet-only (curated context levers with frozen expert logits). Switch to <b>BridgeNet</b> or <b>New-ignition</b> to apply a scenario.</p>`;
      return;
    }
    if (state.whatifError) {
      body.innerHTML = `<div class="notice error">${esc(state.whatifError)}</div>`;
      return;
    }
    if (!state.whatif) {
      body.innerHTML = `<p class="fine">Pick a coupled preset above. Presets move related context columns together (rain + wind + RH; built-up + roads; burn history) instead of arbitrary independent sliders; expert logits stay frozen and <code>p_fixed</code> is unchanged.</p>`;
      return;
    }
    const w = state.whatif;
    const base = w.base || {}, scen = w.scenario || {}, delta = w.delta || {};
    const changed = (w.changed_columns || []).map((c) => `<code title="${esc(c)}">${esc(FIELD_FRIENDLY[c] || c)}</code>`).join(" ");
    const dP = delta.p_bridge_full;
    const baseNew = base.p_new_ignition, scenNew = scen.p_new_ignition;
    const pNewAvailable = isNum(baseNew) && isNum(scenNew);
    body.innerHTML = `
      <p class="wi-desc"><b>${esc(w.preset_label || w.preset)}</b> — ${esc(w.preset_description || "")}</p>
      <div class="wi-grid">
        <div class="wi-box"><div class="wi-k">Baseline detection</div><div class="wi-v">${fmtP(base.p_bridge_full)}</div><div class="wi-d">Bridge full · fixed ${fmtP(base.p_fixed)}</div></div>
        <div class="wi-box scenario"><div class="wi-k">Scenario detection</div><div class="wi-v">${fmtP(scen.p_bridge_full)}</div><div class="wi-d">Δ ${isNum(dP) ? (dP >= 0 ? "+" : "") + dP.toFixed(4) : "—"} (p_fixed unchanged)</div></div>
        ${pNewAvailable ? `<div class="wi-box"><div class="wi-k">Baseline new-ignition heur.</div><div class="wi-v">${fmtP(baseNew)}</div><div class="wi-d">burn-scar suppressed heuristic</div></div>
        <div class="wi-box scenario"><div class="wi-k">Scenario new-ignition heur.</div><div class="wi-v">${fmtP(scenNew)}</div><div class="wi-d">Δ ${isNum(scenNew - baseNew) ? (scenNew - baseNew >= 0 ? "+" : "") + (scenNew - baseNew).toFixed(4) : "—"} · ${scen.burned_recent ? "burn-scar context" : "unburned context"}</div></div>` : ""}
      </div>
      <div class="wi-changed">${changed ? "Changed context: " + changed : "No numeric context column changed for this preset on this row."}</div>
      <div class="wi-note">Bridge-only scenario: curated coupled gate/cross inputs with expert logits frozen. Not a forecast, not causal, and not validated out-of-sample. Gate weights respond visibly to the coupled context, but detection-score deltas are modest because the frozen expert logits dominate; the largest visible effect is burn-scar suppression in the new-ignition heuristic.</div>
    `;
  }
  async function applyWhatif(preset, opts) {
    opts = opts || {};
    if (!META.whatif.available) return;
    if (state.riskMode === "fixed") { showToast("Switch to BridgeNet or New-ignition to run a scenario.", "error"); return; }
    if (!state.cell) return;
    state.whatifError = null;
    try {
      const body = { date: state.date, h3: state.selectedH3, preset };
      const res = await api("/api/whatif", { method: "POST", body });
      state.whatif = res;
      state.whatifPreset = preset;
      renderWeights();
      renderWhatif();
      updateQuery();
    } catch (err) {
      state.whatifError = err.message;
      state.whatif = null;
      state.whatifPreset = null;
      renderWeights();
      renderWhatif();
      if (!opts.silent) showToast("What-if failed: " + err.message, "error");
    }
  }
  function clearWhatif(opts) {
    opts = opts || {};
    const had = !!(state.whatif || state.whatifPreset || state.whatifError);
    state.whatif = null;
    state.whatifPreset = null;
    state.whatifError = null;
    renderWeights();
    renderWhatif();
    if (had && !opts.silent) updateQuery();
  }

  // ------------------------------------------------------------ spread layer
  function setPlayhead(t) {
    if (!state.spread) return;
    const horizon = state.spreadHorizon;
    const playhead = clamp(Number(t), 0, horizon);
    state.playhead = playhead;
    for (const item of spreadItems) {
      item.layer.setStyle(spreadStyle(item.cell, playhead));
    }
    $("timeSlider").value = String(playhead);
    $("timeNow").textContent = playhead.toFixed(1) + " h";
    updateCurrentSpreadStats(playhead);
    updateSpreadBands(playhead);
    updateBarSub(playhead);
    if (!state.playing) updateQuery();
  }
  function spreadStyle(cell, t) {
    const horizon = state.spreadHorizon || 24;
    const a = cell.arrival_h;
    const col = arrivalColor(a, horizon);
    const burned = a <= t + 1e-9;
    const front = burned && t > 0 && a > t - 0.75;
    if (burned) {
      if (cell.burned_recent) {
        return {
          fillColor: col, fillOpacity: 0.84,
          color: front ? "#ffffff" : "#9a3412", weight: front ? 2.2 : 1.35,
          opacity: 1, dashArray: front ? null : "3 2",
        };
      }
      return {
        fillColor: col, fillOpacity: 0.88,
        color: front ? "#ffffff" : "#083344", weight: front ? 2.3 : 0.7,
        opacity: front ? 1 : 0.9, dashArray: null,
      };
    }
    return {
      fillColor: col, fillOpacity: 0.07,
      color: cell.burned_recent ? "#9a3412" : "#0e7490", weight: 0.45, opacity: 0.55,
      dashArray: "2 3",
    };
  }
  function buildSpreadLayers(resp) {
    spreadItems = [];
    groups.spread.clearLayers();
    groups.wind.clearLayers();
    const reachable = (resp.cells || []).filter((c) => c.arrival_h !== null && c.arrival_h !== undefined && isNum(c.arrival_h));
    reachable.sort((a, b) => a.arrival_h - b.arrival_h);
    for (const cell of reachable) {
      const layer = L.polygon(cell.ring, {
        pane: "paneSpread", renderer: renderers.spread, interactive: false,
        fillColor: arrivalColor(cell.arrival_h, resp.horizon_hours),
        fillOpacity: 0.85, color: "#083344", weight: 0.7, opacity: 0.9,
      });
      groups.spread.addLayer(layer);
      spreadItems.push({ layer, cell });
    }
    drawWindArrow(resp);
    drawHeadArrow(resp);
  }
  function arrowhead(points, bearing, color) {
    // triangle at the last point, pointing along bearing
    const last = points[points.length - 1];
    const tip = destPoint(last[0], last[1], bearing, 0.55);
    const left = destPoint(last[0], last[1], bearing - 150, 0.55);
    const right = destPoint(last[0], last[1], bearing + 150, 0.55);
    return L.polygon([tip, left, right], {
      pane: "paneWind", renderer: renderers.wind, interactive: false,
      fillColor: color, fillOpacity: 0.95, color: color, weight: 0.6, opacity: 0.95,
    });
  }
  function arrowLabel(point, text, cls) {
    return L.marker(point, {
      pane: "paneIgnition", interactive: false, keyboard: false,
      icon: L.divIcon({
        className: "", iconSize: [0, 0], iconAnchor: [0, 0],
        html: `<div class="arrow-label ${cls}">${esc(text)}</div>`,
      }),
    });
  }
  function drawWindArrow(resp) {
    const w = resp.weather || {};
    if (!isNum(w.wind_toward_deg)) return;
    const dist = Math.max(2.4, Math.min(7.0, (resp.summary && resp.summary.max_distance_km ? resp.summary.max_distance_km : 4) * 0.7));
    const dest = destPoint(state.ignition.lat, state.ignition.lon, w.wind_toward_deg, dist);
    groups.wind.addLayer(L.polyline([[state.ignition.lat, state.ignition.lon], dest], {
      pane: "paneWind", renderer: renderers.wind, interactive: false,
      color: "#0284c7", weight: 3, opacity: 0.92,
    }));
    groups.wind.addLayer(arrowhead([[state.ignition.lat, state.ignition.lon], dest], w.wind_toward_deg, "#0284c7"));
    const mid = destPoint(state.ignition.lat, state.ignition.lon, w.wind_toward_deg, dist * 0.55);
    groups.wind.addLayer(arrowLabel(mid, `Wind → ${w.wind_toward_compass || compass(w.wind_toward_deg)} ${Math.round(w.wind_toward_deg)}°`, "wind"));
  }
  function drawHeadArrow(resp) {
    const s = resp.summary || {};
    if (!isNum(s.head_bearing_deg)) return;
    const hf = resp.head_fire || {};
    let dest;
    if (isNum(hf.lat) && isNum(hf.lon)) dest = [hf.lat, hf.lon];
    else {
      const dist = Math.max(1.2, s.max_distance_km || 0);
      dest = destPoint(state.ignition.lat, state.ignition.lon, s.head_bearing_deg, dist);
    }
    groups.wind.addLayer(L.polyline([[state.ignition.lat, state.ignition.lon], dest], {
      pane: "paneWind", renderer: renderers.wind, interactive: false,
      color: "#b45309", weight: 2.6, opacity: 0.95, dashArray: "6 4",
    }));
    groups.wind.addLayer(arrowhead([[state.ignition.lat, state.ignition.lon], dest], s.head_bearing_deg, "#b45309"));
    groups.wind.addLayer(arrowLabel(dest, `Head → ${s.head_compass || compass(s.head_bearing_deg)} ${Math.round(s.head_bearing_deg)}°`, "head"));
  }
  function setSpreadBusy(busy) {
    state.loadingSpread = busy;
    const btn = $("igniteBtn");
    if (btn) { btn.disabled = busy; btn.textContent = busy ? "Simulating…" : "Ignite & simulate"; }
  }
  function showSpreadError(message) {
    const el = $("spreadError");
    el.hidden = !message;
    el.textContent = message || "";
  }
  async function runSpread(opts) {
    opts = opts || {};
    if (state.loadingSpread) return;
    if (!state.ignition) { showToast("Choose an ignition point first (click the map or use lat/lon).", "error"); return; }
    if (!inAoi(state.ignition.lat, state.ignition.lon)) { showToast("Ignition must be inside the AOI bbox (lon -57..-55, lat -18..-16).", "error"); return; }
    stopPlayback();
    showSpreadError("");
    setSpreadBusy(true);
    const prevHorizon = state.horizon;
    const params = {
      lat: state.ignition.lat, lon: state.ignition.lon, date: state.date,
      hour: state.hour, horizon: state.horizon,
    };
    try {
      const resp = await api("/api/spread?" + new URLSearchParams(params).toString());
      state.spread = resp;
      state.spreadHorizon = Number(resp.horizon_hours || params.horizon);
      state.playhead = 0;
      buildSpreadLayers(resp);
      renderRisk();
      renderSpreadSummary(resp);
      renderSpreadLegend(resp);
      $("spreadWatermark").hidden = false;
      $("spreadSummary").hidden = false;
      $("spreadLegend").hidden = false;
      $("clearSpreadBtn").hidden = false;
      $("mapHint").hidden = true;
      const animatable = spreadItems.some((it) => it.cell.arrival_h > 0);
      $("spreadBar").hidden = !animatable;
      $("mapWrap").classList.toggle("spread-active", animatable);
      if (animatable) {
        $("timeSlider").max = String(state.spreadHorizon);
        $("timeMax").textContent = state.spreadHorizon + " h";
      }
      fitSpreadBounds();
      updateSpreadControls();
      setPlayhead(0);
      if (opts.initialT != null && isFinite(opts.initialT)) {
        setPlayhead(clamp(opts.initialT, 0, state.spreadHorizon));
      } else if (animatable) {
        startPlayback();
      }
      updateQuery();
    } catch (err) {
      showSpreadError(err.message);
      showToast("Spread failed: " + err.message, "error");
      if (!state.spread) state.horizon = prevHorizon;
      updateSpreadControls();
      updateHorizonUI();
    } finally {
      setSpreadBusy(false);
    }
  }
  function clearSpread(opts) {
    opts = opts || {};
    const hadSpread = !!state.spread;
    stopPlayback();
    if (!state.spread && !groups.spread) return;
    $("mapWrap").classList.remove("spread-active");
    groups.spread.clearLayers();
    groups.wind.clearLayers();
    spreadItems = [];
    state.spread = null;
    state.playhead = 0;
    $("spreadWatermark").hidden = true;
    $("spreadBar").hidden = true;
    $("spreadSummary").hidden = true;
    $("spreadLegend").hidden = true;
    $("clearSpreadBtn").hidden = true;
    $("spreadError").hidden = true;
    $("mapHint").hidden = false;
    const status = $("spreadStatus");
    if (status) { status.textContent = "not ignited"; status.className = "tag muted"; }
    if (state.risk) renderRisk();
    updateSpreadControls();
    updateHorizonUI();
    updateBarSub(0);
    updateMapHint();
    if (opts.refit && hadSpread) fitToAoi();
    if (!opts.silent) updateQuery();
  }
  function updateSpreadControls() {
    const has = !!state.spread;
    $("clearSpreadBtn").hidden = !has;
    $("igniteBtn").disabled = state.loadingSpread || !state.ignition;
    if (has && state.spread.summary) {
      const st = state.spread.summary.status || "";
      const el = $("spreadStatus");
      let txt = "simulated · unvalidated", cls = "tag ok";
      if (st === "spread_limited_recently_burned") { txt = "recently burned · low fuel"; cls = "tag burn"; }
      else if (st.startsWith("ignition_blocked")) { txt = "ignition blocked"; cls = "tag burn"; }
      else if (st !== "spread") { txt = st.replace(/_/g, " "); cls = "tag warn"; }
      el.textContent = txt; el.className = cls;
    } else {
      const el = $("spreadStatus");
      if (el && !has) { el.textContent = "not ignited"; el.className = "tag muted"; }
    }
  }
  function statusLabel(resp) {
    const st = (resp.summary && resp.summary.status) || "";
    const map = {
      spread: "Spread simulated (unvalidated)",
      spread_limited_recently_burned: "Recently burned ignition — low residual fuel",
      ignition_blocked_water: "Ignition blocked: water-dominant parent",
      ignition_blocked_builtup: "Ignition blocked: built-up parent",
      ignition_blocked_low_fuel: "Ignition blocked: low-fuel parent",
    };
    return map[st] || st || "spread";
  }
  function renderSpreadSummary(resp) {
    const s = resp.summary || {}, w = resp.weather || {}, ig = resp.ignition || {}, bm = resp.burn_mask || {};
    const blocked = (s.status || "").startsWith("ignition_blocked");
    const limited = s.status === "spread_limited_recently_burned";
    const headTxt = isNum(s.head_bearing_deg) ? `${Math.round(s.head_bearing_deg)}° ${s.head_compass || compass(s.head_bearing_deg)}` : "n/a";
    const blocks = [];
    blocks.push(`<div class="ss-head"><span class="tag ${blocked || limited ? "burn" : "ok"}">${esc(statusLabel(resp))}</span><span class="fine" style="margin:0">${esc(resp.engine === "real" ? "spread engine" : "mock spread")} · ${esc(resp.model_version || "")}</span></div>`);
    if (blocked) {
      blocks.push(`<div class="notice error"><strong>Ignition blocked (${esc(ig.blocked_reason || ig.ignition_status || "hard mask")}).</strong> Only the ignition cell is shown; no fire spread. Water-dominant, built-up or low-fuel parents are impassable in this heuristic.</div>`);
    } else if (limited) {
      blocks.push(`<div class="notice"><strong>Recently burned ignition (prior 30 d).</strong> The mesh uses low residual fuel (effective ROS ×0.12); the footprint is strongly reduced. This is a re-ignition/edge case, not a new-ignition forecast.</div>`);
    }
    blocks.push(`<div class="ss-grid">
      <div class="ss-box"><div class="ss-k">Head-fire direction</div><div class="ss-v">${esc(headTxt)}</div><div class="ss-s">leading-edge mean bearing${isNum(s.farthest_cell_bearing_deg) ? ` &middot; farthest cell ${Math.round(s.farthest_cell_bearing_deg)}&deg; ${esc(s.farthest_cell_compass || compass(s.farthest_cell_bearing_deg))} (noisy)` : ""}</div></div>
      <div class="ss-box"><div class="ss-k">Max distance</div><div class="ss-v">${fmtNum(s.max_distance_km, 2, " km")}</div><div class="ss-s">full ${fmtNum(resp.horizon_hours, 0, " h")} horizon</div></div>
      <div class="ss-box"><div class="ss-k">Burned area (full horizon)</div><div class="ss-v">${fmtNum(s.burned_area_km2, 1, " km²")}</div><div class="ss-s">${fmtInt(s.burned_cells)} reached cells (burnable)</div></div>
      <div class="ss-box"><div class="ss-k">Mesh / reached</div><div class="ss-v">${fmtInt(s.n_cells_in_mesh)} / ${fmtInt(s.n_cells_reached)}</div><div class="ss-s">res-8 cells in 25 km mesh; reached</div></div>
      <div class="ss-box"><div class="ss-k">Prior-30d burned parents</div><div class="ss-v">${fmtInt(bm.n_burned_parents)}</div><div class="ss-s">${fmtInt(bm.n_mesh_cells_burned_recent)} mesh cells low-fuel; ${fmtInt(bm.n_mesh_cells_hard_masked)} hard-masked</div></div>
      <div class="ss-box"><div class="ss-k">Mean arrival (reached)</div><div class="ss-v">${fmtNum(s.mean_arrival_h, 1, " h")}</div><div class="ss-s">wind → ${esc(s.wind_toward_compass || compass(s.wind_toward_deg))} ${fmtNum(s.wind_toward_deg, 0, "°")}</div></div>
    </div>`);
    blocks.push(`<div class="ss-weather"><b>Weather snapshot (archived hindsight):</b> ${esc(w.time_local || "")} · ${fmtNum(w.temp_c, 1, "°C")} · RH ${fmtNum(w.rh_pct, 0, "%")} · wind ${fmtNum(w.wind_speed_kmh, 1, " km/h")} (gust ${fmtNum(w.wind_gust_kmh, 1)}) from ${esc(w.wind_from_compass || compass(w.wind_from_deg))} ${fmtNum(w.wind_from_deg, 0, "°")} → toward ${esc(w.wind_toward_compass || compass(w.wind_toward_deg))} ${fmtNum(w.wind_toward_deg, 0, "°")} · rain ${fmtNum(w.rain_mm, 1, " mm")}. Not forecast weather.</div>`);
    blocks.push(`<div class="ss-current" id="spreadCurrent"></div>`);
    blocks.push(`<div id="spreadBands" class="ss-bands"></div>`);
    $("spreadSummary").innerHTML = blocks.join("");
  }
  function updateCurrentSpreadStats(t) {
    const el = $("spreadCurrent");
    if (!el || !state.spread) return;
    const burned = spreadItems.filter((it) => it.cell.arrival_h <= t + 1e-9);
    const area = burned.reduce((a, it) => a + (isNum(it.cell.area_km2) ? it.cell.area_km2 : 0.737), 0);
    const maxD = burned.reduce((a, it) => Math.max(a, isNum(it.cell.distance_km) ? it.cell.distance_km : 0), 0);
    const front = burned.filter((it) => t > 0 && it.cell.arrival_h > t - 0.75).length;
    el.innerHTML = `<div class="ss-current-row"><b>At t = ${t.toFixed(1)} h:</b> ${burned.length} cell${burned.length === 1 ? "" : "s"} burned · ${area.toFixed(1)} km² · max distance ${maxD.toFixed(2)} km · front (last 0.75 h) ${front} cells</div>`;
  }
  function updateSpreadBands(t) {
    const wrap = $("spreadBands");
    if (!wrap || !state.spread) return;
    const isos = (state.spread.summary && state.spread.summary.isochrones) || [];
    if (!isos.length) { wrap.innerHTML = ""; return; }
    let prev = 0;
    wrap.innerHTML = isos.map((iso) => {
      const h = Number(iso.hour);
      const active = t > prev && t <= h + 0.25;
      prev = h;
      return `<div class="ss-band${active ? " active" : ""}"><b>${h} h</b><span>${fmtInt(iso.cells)} cells · ${fmtNum(iso.area_km2, 1, " km²")} · max ${fmtNum(iso.max_distance_km, 1, " km")}</span></div>`;
    }).join("");
  }
  function renderSpreadLegend(resp) {
    const stops = (META.spread && META.spread.arrival_stops) || [];
    const grad = stops.map((s) => `${s.color} ${Math.round(s.t * 100)}%`).join(", ");
    const h = Number(resp.horizon_hours || state.spreadHorizon);
    const ticks = [0, 0.25, 0.5, 0.75, 1].map((f) => Math.round(f * h) + " h");
    $("spreadLegend").innerHTML = `
      <div class="sl-title">Res-8 spread arrival (illustrative)</div>
      <div class="sl-gradient" style="background:linear-gradient(90deg, ${grad})"></div>
      <div class="sl-ticks">${ticks.map((x) => `<span>${x}</span>`).join("")}</div>
      <div class="sl-items">
        <div class="sl-item"><span class="sl-sw burned"></span>Burned by t (full fill)</div>
        <div class="sl-item"><span class="sl-sw future"></span>Reachable, arrival &gt; t (faint)</div>
        <div class="sl-item"><span class="sl-sw front"></span>Front: arrived in last 0.75 h (white edge)</div>
        <div class="sl-item"><span class="sl-sw burnscar"></span>Low-fuel burn scar (dashed brown)</div>
        <div class="sl-item"><span class="sl-line"></span>Wind arrow (archived)</div>
        <div class="sl-item"><span class="sl-line head"></span>Head-fire heading</div>
        <div class="sl-item"><span class="sl-sw blocked"></span>Hard-masked / unreached cells not drawn</div>
        <div class="sl-item"><span class="sl-line ig"></span>Ignition point</div>
      </div>`;
  }
  function updateBarSub(t) {
    const el = $("barSub");
    if (!el) return;
    if (!state.spread) { el.textContent = ""; return; }
    const s = state.spread.summary || {};
    el.innerHTML = `<span><b>t = ${Number(t).toFixed(1)} h</b> of ${state.spreadHorizon} h</span>` +
      `<span>${esc(statusLabel(state.spread))}</span>` +
      `<span>head ${isNum(s.head_bearing_deg) ? Math.round(s.head_bearing_deg) + "° " + esc(s.head_compass || "") : "n/a"}</span>` +
      `<span>wind → ${esc(state.spread.weather && state.spread.weather.wind_toward_compass || "")}</span>` +
      `<span>archived weather · unvalidated heuristic</span>`;
  }
  function startPlayback() {
    if (!state.spread) return;
    if (state.playhead >= state.spreadHorizon - 1e-9) setPlayhead(0);
    stopPlaybackTimerOnly();
    state.playing = true;
    $("playBtn").innerHTML = "&#10074;&#10074;";
    $("playBtn").setAttribute("aria-label", "Pause spread animation");
    state.playTimer = setInterval(() => {
      if (!state.spread) { stopPlayback(); return; }
      const next = Math.min(state.spreadHorizon, state.playhead + 0.5);
      setPlayhead(next);
      if (next >= state.spreadHorizon - 1e-9) stopPlayback();
    }, 220);
  }
  function stopPlaybackTimerOnly() {
    if (state.playTimer) { clearInterval(state.playTimer); state.playTimer = null; }
  }
  function stopPlayback() {
    stopPlaybackTimerOnly();
    if (state.playing) {
      state.playing = false;
      $("playBtn").innerHTML = "&#9654;";
      $("playBtn").setAttribute("aria-label", "Play spread animation");
      updateQuery();
    }
  }
  function updateMapHint() {
    const el = $("mapHint");
    if (!el) return;
    if (state.spread) { el.hidden = true; return; }
    el.hidden = false;
    if (state.ignition) {
      el.innerHTML = `Ignition point <b>${Number(state.ignition.lat).toFixed(4)}, ${Number(state.ignition.lon).toFixed(4)}</b> · click map to move · press <b>Ignite &amp; simulate</b>`;
    } else {
      el.textContent = "Click the map to place an ignition point · or pick a demo cell in the sidebar";
    }
  }
  function updateIgnitionMeta() {
    const el = $("ignitionMeta");
    if (!el || !state.ignition) { if (el) el.innerHTML = "No ignition point selected."; return; }
    const cell = state.cellsByH3.get(state.ignition.h3);
    if (!cell) { el.textContent = "No nearby cell."; return; }
    const aoiOk = inAoi(state.ignition.lat, state.ignition.lon);
    const burn = cell.burned_recent;
    const tag = burn
      ? '<span class="tag burn">recently burned</span>'
      : '<span class="tag ok">unburned prior 30 d</span>';
    const suggested = state.risk && state.risk.suggested_ignition && state.risk.suggested_ignition.h3 === cell.h3;
    el.innerHTML = `Point <b>${state.ignition.lat.toFixed(4)}, ${state.ignition.lon.toFixed(4)}</b> · nearest res-6 cell <b class="mono">${esc(cell.h3)}</b> ${tag} ` +
      (suggested ? '· <span class="muted">suggested unburned example</span>' : "") +
      (burn ? '<div class="fine">Recently burned / active parent: spread runs on low residual fuel; expect a strongly reduced footprint.</div>' : "") +
      (aoiOk ? "" : '<div class="notice error">Point is outside the AOI bbox; Ignite is disabled.</div>');
    if (!aoiOk) { $("igniteBtn").disabled = true; $("igniteBtn").title = "Outside AOI bbox"; }
    else { $("igniteBtn").disabled = state.loadingSpread; $("igniteBtn").title = ""; }
  }

  // ---------------------------------------------------------- top & evidence
  function renderTopList() {
    const items = topItems().slice(0, 6);
    const label = state.riskMode === "fixed" ? "Fixed meta detection" : state.riskMode === "new_ignition" ? "New-ignition heuristic" : "BridgeNet detection";
    $("topModeLabel").textContent = label;
    if (!items.length) { $("topList").innerHTML = '<li class="muted" style="cursor:default">No top cells available</li>'; return; }
    $("topList").innerHTML = items.map((row) => {
      const val = state.riskMode === "fixed" ? row.p_fixed : state.riskMode === "new_ignition" ? (row.p_new != null ? row.p_new : row.p_bridge) : row.p_bridge;
      const tags = [];
      if (row.observed) tags.push('<span class="t-tag obs">obs</span>');
      if (row.burned_recent) tags.push('<span class="t-tag burn">burn</span>');
      return `<li data-h3="${esc(row.h3)}" class="${row.h3 === state.selectedH3 ? "active" : ""}" title="Click to select this cell and set it as the ignition point">
        <span class="rank">${row.rank}</span>
        <span><span class="t-h3">${esc(row.h3)}</span><span class="t-meta">${tags.join("")}${row.burned_recent ? `<span class="muted" style="font-size:9px">${row.days_since_fire != null ? "days since fire " + fmtNum(row.days_since_fire, 0) : ""}</span>` : ""}</span></span>
        <span class="t-score">${fmtP(val)}</span>
      </li>`;
    }).join("");
    document.querySelectorAll("#topList li[data-h3]").forEach((li) => {
      li.addEventListener("click", () => pickCell(li.dataset.h3, { fly: true }));
    });
  }
  function buildEvidence() {
    const d = META.disclosure || {};
    const row = (label, temporal, holdout, cls) => `<div class="mt-row ${cls || ""}"><span>${esc(label)}</span><b>${temporal == null ? "—" : Number(temporal).toFixed(3)}</b><b>${holdout == null ? "—" : Number(holdout).toFixed(3)}</b></div>`;
    let html = `<div class="mt-row head"><span>Model</span><span>Temporal 2024</span><span>Spatial holdout</span></div>`;
    html += row("Fixed meta", d.temporal_pr_auc_fixed_meta, d.spatial_holdout_pr_auc_fixed_meta, "");
    html += row("BridgeNet full", d.temporal_pr_auc_bridge_full, null, "hl");
    if (d.temporal_pr_auc_bridge_gate != null) html += row("BridgeNet gate only", d.temporal_pr_auc_bridge_gate, null, "");
    html += row("Single all-feature", d.temporal_pr_auc_single_model, d.spatial_holdout_pr_auc_single_model, "");
    if (d.temporal_pr_auc_new_ignition_heuristic != null) html += row("New-ignition heuristic*", d.temporal_pr_auc_new_ignition_heuristic, null, "em");
    html += `</div><p class="mt-note">PR-AUC (average precision) on 2024 test rows (${fmtInt(d.n_rows)} rows / ${fmtInt(d.positives)} positives, base rate ${isNum(d.base_rate_pct) ? d.base_rate_pct.toFixed(3) : "n/a"}%). Holdout = phase-1 spatial-block models trained without the block (${fmtPct(d.holdout_fraction_of_cells, 1)} of cells). BridgeNet holdout is <b>not evaluated</b> under that protocol (base experts saw the block); see the method note. *Heuristic scored against detection labels (target mismatch; not a validated new-ignition model).</p>`;
    $("metricTable").innerHTML = html;
    renderFailureCase();
  }
  function renderFailureCase() {
    const f = META.failure_case || {};
    const peak = f.peak_day || {}, demo = f.demo_day || {}, hold = f.holdout_gap || {};
    const worst = demo.worst_observed;
    const main = `
      <div class="fc-block bad"><b>False-alarm peak day:</b> ${esc(peak.date || "—")} had the highest top-10 mean (${fmtP(peak.top10_mean)}) yet <b>${fmtInt(peak.observed_count)}</b> observed AQUA_M-T positives; ${fmtInt(peak.top10_burned_recent)}/10 top cells were recently burned.</div>
      <div class="fc-block warn"><b>Persistence confound on the demo day:</b> ${esc(demo.date || "—")} — ${fmtInt(demo.top10_burned_recent)}/10 top detection cells had prior 30-day fire; ${fmtInt(demo.top10_observed)}/10 were observed. High score there is ongoing/recent fire detection, <b>not new ignition</b>.</div>
      <div class="fc-block"><b>Misses on ${esc(demo.date || "—")}:</b> ${fmtInt(demo.observed_count)} observed positives; top 10 contained ${fmtInt(demo.observed_in_top10)}, top 50 ${fmtInt(demo.observed_in_top50)}, top 100 ${fmtInt(demo.observed_in_top100)}. ${worst ? `Worst observed cell <span class="mono">${esc(worst.h3)}</span> ranked <b>#${fmtInt(worst.rank)}</b> of 1,273 at p=${fmtP(worst.p_bridge)}.` : ""}</div>
      <div class="fc-block"><b>Spatial-holdout gap (phase-1 block models):</b> holdout PR-AUC ${Number(hold.fixed_meta || 0).toFixed(3)} fixed vs ${Number(hold.single_model || 0).toFixed(3)} single-model. BridgeNet holdout is <b>not evaluated</b> under a true unseen-block protocol (base experts saw the block). Toggle &ldquo;Spatial holdout&rdquo; to see the ${fmtPct(META.disclosure && META.disclosure.holdout_fraction_of_cells, 1)} block.</div>
      <div class="fc-actions">
        <button type="button" class="btn tiny" id="loadPeakBtn">Load peak day ${esc(peak.date || "")}</button>
        <button type="button" class="btn tiny" id="loadDemoBtn">Load demo day ${esc(demo.date || "")}</button>
      </div>
      <p class="fine">${esc(f.persistence_note || "")}</p>
    `;
    $("failureCase").innerHTML = main;
    const pb = $("loadPeakBtn"), db = $("loadDemoBtn");
    if (pb) pb.addEventListener("click", () => { if (peak.date) setDate(peak.date); });
    if (db) db.addEventListener("click", () => { if (demo.date) setDate(demo.date); });
  }
  function d3(v) { return isNum(v) ? Number(v).toFixed(3) : "—"; }

  // ------------------------------------------------------------ query string
  function updateQuery() {
    if (!state.booted) return;
    if (state.playing) return;
    const q = new URLSearchParams();
    if (state.date) q.set("date", state.date);
    if (state.selectedH3) q.set("h3", state.selectedH3);
    if (state.riskMode !== "bridge") q.set("risk", state.riskMode);
    if (state.hour !== META.default_hour) q.set("hour", state.hour);
    if (state.horizon !== META.default_horizon) q.set("horizon", state.horizon);
    if (state.ignition) { q.set("ilat", Number(state.ignition.lat).toFixed(4)); q.set("ilon", Number(state.ignition.lon).toFixed(4)); }
    if (state.whatifPreset) q.set("whatif", state.whatifPreset);
    if (state.spread) { q.set("ignite", "1"); q.set("t", Number(state.playhead).toFixed(1)); }
    const url = window.location.pathname + "?" + q.toString();
    try { window.history.replaceState(null, "", url); } catch (e) { /* file:// or sandbox */ }
  }

  // ------------------------------------------------------------------- events
  let eventsBound = false;
  function bindOnce() {
    if (eventsBound) return;
    eventsBound = true;
    $("datePrev").addEventListener("click", () => stepDate(-1));
    $("dateNext").addEventListener("click", () => stepDate(1));
    $("dateInput").addEventListener("change", (e) => { if (e.target.value) setDate(e.target.value); });
    $("hourSelect").addEventListener("change", onHourChange);
    $("layerRisk").addEventListener("change", (e) => { state.show.risk = e.target.checked; applyLayerVisibility(); renderRisk(); });
    $("layerObserved").addEventListener("change", (e) => { state.show.observed = e.target.checked; applyLayerVisibility(); });
    $("layerBurn").addEventListener("change", (e) => { state.show.burn = e.target.checked; applyLayerVisibility(); });
    $("layerHoldout").addEventListener("change", (e) => { state.show.holdout = e.target.checked; applyLayerVisibility(); });
    $("layerBasemap").addEventListener("change", (e) => setBasemap(e.target.checked));
    $("topRiskBtn").addEventListener("click", () => {
      const items = topItems();
      if (items && items.length) pickCell(items[0].h3, { fly: true });
    });
    $("whatifReset").addEventListener("click", () => clearWhatif({}));
    $("setPointBtn").addEventListener("click", onSetPointClick);
    $("igniteBtn").addEventListener("click", () => runSpread({}));
    $("clearSpreadBtn").addEventListener("click", () => clearSpread({ refit: true }));
    $("barClear").addEventListener("click", () => clearSpread({ refit: true }));
    $("playBtn").addEventListener("click", () => { if (state.playing) stopPlayback(); else startPlayback(); });
    $("timeSlider").addEventListener("input", (e) => { stopPlayback(); setPlayhead(Number(e.target.value)); });
    $("retryBtn").addEventListener("click", () => window.location.reload());
    $("latInput").addEventListener("keydown", (e) => { if (e.key === "Enter") onSetPointClick(); });
    $("lonInput").addEventListener("keydown", (e) => { if (e.key === "Enter") onSetPointClick(); });
  }
  async function onHourChange(e) {
    const h = clampInt(e.target.value, 0, 23, state.hour);
    if (h === state.hour) return;
    state.hour = h;
    if (state.spread) {
      await runSpread({});
    } else {
      updateQuery();
    }
  }
  async function onHorizonClick(h) {
    if (state.loadingSpread) return;
    if (!META.horizons.includes(h)) return;
    const changed = state.horizon !== h;
    state.horizon = h;
    updateHorizonUI();
    if (state.spread && changed) {
      await runSpread({});
    } else {
      updateQuery();
    }
  }

  // -------------------------------------------------------------------- start
  document.addEventListener("DOMContentLoaded", boot);
})();
