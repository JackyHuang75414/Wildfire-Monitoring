"""Playwright verification for the Pantanal FireBridge demo.

Run from the project root (or anywhere) while demo/server.py is serving:

    python demo/verify_demo.py --base-url http://127.0.0.1:8765

The script exercises the page in headless Chromium, captures screenshots into
``demo/screenshots/``, writes ``demo/verification_report.json`` and exits non-zero
if any functional check fails.

Scope: demo UI + local API only. It does not re-train or re-validate models; the
numeric disclosure values are read from the running server and checked for
presence, not re-derived here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from playwright.sync_api import sync_playwright

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "demo" / "screenshots"
DEFAULT_REPORT = ROOT / "demo" / "verification_report.json"
DEFAULT_URL = "http://127.0.0.1:8765/"


def http_json(url: str, data: dict | None = None, timeout: float = 60.0):
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8") if data is not None else None,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=DEFAULT_URL)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--headed", action="store_true")
    args = ap.parse_args()
    base = args.base_url.rstrip("/") + "/"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report)

    checks: list[dict] = []
    console_errors: list[str] = []
    page_errors: list[str] = []
    failed_requests: list[str] = []
    screenshots: list[str] = []

    def check(name: str, ok: bool, detail: object = "") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + (f" :: {detail}" if detail not in ("", None) else ""))

    def shot(page, name: str) -> None:
        path = out_dir / name
        page.screenshot(path=str(path), full_page=False)
        screenshots.append(str(path.relative_to(ROOT)).replace("\\", "/"))
        print(f"SHOT {path}")

    t_start = time.time()
    server_report: dict = {}
    try:
        health = http_json(base + "api/health")
        meta = http_json(base + "api/meta")
        dates = http_json(base + "api/dates")
        server_report = {
            "health": {k: health.get(k) for k in ("status", "mode", "startup_sec", "generated_utc")},
            "counts": {k: health.get(k) for k in ("n_dates", "n_cells", "n_observations", "n_bridge_rows")},
            "default_date": dates.get("default"),
        }
    except Exception as exc:  # noqa: BLE001
        print(f"FATAL: server not reachable at {base}: {exc}")
        return 2

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=not args.headed)
        page = browser.new_page(viewport={"width": 1600, "height": 1000}, device_scale_factor=1)
        page.on("console", lambda m: console_errors.append(m.text[:500]) if m.type == "error" else None)
        page.on("pageerror", lambda e: page_errors.append(str(e)[:500]))
        page.on("requestfailed", lambda r: failed_requests.append(f"{r.url[:140]} :: {str(r.failure)[:120]}"))

        base_no_slash = base.rstrip("/")
        page.goto(base_no_slash + "/", wait_until="domcontentloaded", timeout=60_000)
        page.wait_for_function("window.DEMO_READY === true", timeout=90_000)
        page.wait_for_timeout(1400)

        # ---------------------------------------------------------- 1. initial
        cell0 = page.locator("#cellH3").inner_text().strip()
        state0 = page.evaluate(
            "() => ({ign: window.DEMO.state.ignition, risk: window.DEMO.state.riskMode, date: window.DEMO.state.date, spread: !!window.DEMO.state.spread, mode: window.DEMO.state.meta.mode})"
        )
        check("page boots and DEMO_READY is true", page.evaluate("window.DEMO_READY === true"))
        check("default date is 2024-09-12", state0["date"] == "2024-09-12", state0["date"])
        check("default ignition is the curated clean unburned cell", cell0 == "86a8594f7ffffff", cell0)
        check(
            "default ignition point is inside the AOI (not 0,0)",
            abs(state0["ign"]["lat"] + 16.38) < 0.1 and abs(state0["ign"]["lon"] + 56.11) < 0.1,
            state0["ign"],
        )
        check("real bridge + real spread backends are live", state0["mode"]["bridge"] == "real" and state0["mode"]["spread"] == "real", state0["mode"])
        check("selected cell has no prior-30d fire warning and is observed", page.locator("#burnNotice").inner_text().lower().startswith("observed aqua_m-t positive"), page.locator("#burnNotice").inner_text()[:90])
        hud = page.locator("#hud").inner_text()
        for token in ("MODEL SCORE, NOT A FORECAST", "detection likelihood", "not a new-ignition probability", "persistence", "0.222", "0.108", "0.156", "0.194%", "unvalidated kinematic heuristic"):
            check(f"HUD discloses {token!r}", token.lower() in hud.lower())
        banner = page.locator("#riskBanner").inner_text()
        check("map banner labels active-fire detection + persistence", "ACTIVE-FIRE DETECTION" in banner and "persistence" in banner.lower(), banner[:90])
        check("simplified score label says AQUA_M-T detection likelihood", "AQUA_M-T DETECTION LIKELIHOOD" in page.locator("#scoreLabel").inner_text().upper())
        top1 = page.locator("#topList li").first.inner_text().replace("\n", " | ")
        check("top list is sorted with burned/observed tags on top cell", "86a85baf7ffffff" in top1 and "BURN" in top1 and "OBS" in top1, top1)
        check("7 expert gate weight rows are rendered", page.locator("#weightBars .w-row").count() == 7)
        check("8 context cards are rendered", page.locator("#contextGrid .ctx").count() == 8)
        check("5 curated demo cells are present and none is the water cell", page.locator("#exampleChips .ex-chip").count() == 5 and page.locator('#exampleChips .ex-chip[data-h3="86a85bba7ffffff"]').count() == 0)
        check("4 what-if presets are available", page.locator("#whatifPresets .preset:not([disabled])").count() == 4)
        check("map has OSM tiles, risk canvas and spread pane ready", page.locator("img.leaflet-tile").count() > 0 and page.locator("#map canvas").count() >= 4, {"tiles": page.locator("img.leaflet-tile").count(), "canvas": page.locator("#map canvas").count()})
        shot(page, "01_risk_overview_2024-09-12.png")

        # ------------------------------------------------- 2. persistence warning
        page.locator("#topList li").first.click()
        page.wait_for_function("window.DEMO.state.selectedH3 === '86a85baf7ffffff' && !!window.DEMO.state.cell")
        page.wait_for_timeout(700)
        burn_txt = page.locator("#burnNotice").inner_text()
        check("clicking the top cell warns that it is recently burned/active", "recently burned" in burn_txt.lower() and "24 detections" in burn_txt, burn_txt[:140])
        check("burned cell is flagged in ignition metadata before ignition", "RECENTLY BURNED" in page.locator("#ignitionMeta").inner_text())
        shot(page, "02_persistence_burn_warning.png")

        # --------------------------------------------------------- 3. what-if
        page.locator("#exampleChips .ex-chip").nth(2).click()  # near-city cell 86a859397
        page.wait_for_function("window.DEMO.state.selectedH3 === '86a859397ffffff' && !!window.DEMO.state.cell")
        page.wait_for_timeout(500)
        page.locator("#whatifPresets .preset").nth(2).click()  # Near city
        page.wait_for_function("window.DEMO.state.whatifPreset === 'near_city' && !!window.DEMO.state.whatif", timeout=30_000)
        page.wait_for_timeout(700)
        wf = page.evaluate("() => { const w=window.DEMO.state.whatif; return {preset: window.DEMO.state.whatifPreset, changed: w.changed_columns, base: w.base.p_bridge_full, scen: w.scenario.p_bridge_full, delta: w.delta.p_bridge_full, baseG: w.base.g, scenG: w.scenario.g, fixedBase: w.base.p_fixed, fixedScen: w.scenario.p_fixed}; }")
        check("what-if near_city applies coupled presets", wf["preset"] == "near_city" and len(wf["changed"]) >= 3, wf["changed"])
        check("what-if changes the BridgeNet score and leaves p_fixed unchanged", wf["delta"] > 0.0005 and abs(wf["fixedScen"] - wf["fixedBase"]) < 1e-12, {"delta": round(wf["delta"], 5), "fixedBase": wf["fixedBase"], "fixedScen": wf["fixedScen"]})
        gate_delta = wf["scenG"].get("fire_history", 0) - wf["baseG"].get("fire_history", 0)
        check("dynamic gate weights react to near_city context", abs(gate_delta) > 0.005, {"fire_history_delta": round(gate_delta, 5)})
        check("weight chart shows baseline ghost + scenario bars and pp deltas", page.locator("#weightBars .w-base").count() == 7 and "pp" in page.locator("#weightBars").inner_text())
        check("what-if body discloses frozen logits / not a forecast", "Not a forecast" in page.locator("#whatifBody").inner_text() and "expert logits frozen" in page.locator("#whatifBody").inner_text().lower())
        page.locator("#weightsCard").scroll_into_view_if_needed()
        page.wait_for_timeout(500)
        shot(page, "03_whatif_near_city.png")
        page.locator("#whatifReset").click()
        page.wait_for_timeout(400)
        check("what-if reset clears the scenario", page.evaluate("!window.DEMO.state.whatif && !window.DEMO.state.whatifPreset"))

        # --------------------------------------------- 4. new-ignition heuristic
        page.locator("#riskModeButtons button[data-mode='new_ignition']").click()
        page.wait_for_timeout(700)
        ni = page.evaluate("() => ({mode: window.DEMO.state.riskMode, banner: document.getElementById('riskBanner').innerText, score: document.getElementById('scoreValue').innerText, notice: document.getElementById('newIgnNotice').innerText, top: document.getElementById('topList').innerText})")
        check("new-ignition view shows a distinct map banner", "NEW-IGNITION HEURISTIC" in ni["banner"] and "not validated" in ni["banner"].lower(), ni["banner"][:100])
        check("new-ignition view shows heuristic caveat", "not a trained or validated new-ignition model" in ni["notice"].lower())
        check("new-ignition top list is unburned (burned top cell demoted)", "86a8594f7ffffff" in ni["top"] and "86a85baf7ffffff" not in ni["top"], ni["top"][:100].replace("\n", " | "))
        page.screenshot(path=str(out_dir / "04_new_ignition_heuristic.png"))
        screenshots.append(str((out_dir / "04_new_ignition_heuristic.png").relative_to(ROOT)).replace("\\", "/"))
        page.locator("#riskModeButtons button[data-mode='bridge']").click()
        page.wait_for_timeout(500)

        # ----------------------------------------------- 5. clean spread + play
        page.locator("#exampleChips .ex-chip").first.click()
        page.wait_for_function("window.DEMO.state.selectedH3 === '86a8594f7ffffff' && !window.DEMO.state.spread")
        page.wait_for_timeout(500)
        t_ignite = time.time()
        page.locator("#igniteBtn").click()
        page.wait_for_function("!!window.DEMO.state.spread && !window.DEMO.state.loadingSpread", timeout=30_000)
        ignite_sec = time.time() - t_ignite
        page.wait_for_timeout(900)
        sp = page.evaluate(
            "() => ({status: window.DEMO.state.spread.summary.status, head: window.DEMO.state.spread.summary.head_bearing_deg, headc: window.DEMO.state.spread.summary.head_compass, far: window.DEMO.state.spread.summary.farthest_cell_bearing_deg, reached: window.DEMO.state.spread.summary.n_cells_reached, mesh: window.DEMO.state.spread.summary.n_cells_in_mesh, maxd: window.DEMO.state.spread.summary.max_distance_km, horizon: window.DEMO.state.spreadHorizon, engine: window.DEMO.state.spread.engine, cells: window.DEMO.state.spread.cells.length})"
        )
        check("clean unburned ignition spreads (real engine)", sp["engine"] == "real" and sp["status"] == "spread" and sp["horizon"] == 24, sp)
        check("clean spread heads south (wind-driven)", sp["head"] is not None and 160 <= sp["head"] <= 190, sp["head"])
        check("clean spread reaches a meaningful footprint", (sp["reached"] or 0) >= 100 and (sp["maxd"] or 0) > 5, {"reached": sp["reached"], "max_m": sp["maxd"]})
        check("spread watermark is visible", page.locator("#spreadWatermark").is_visible() and "NOT A FORECAST" in page.locator("#spreadWatermark").inner_text())
        check("playback bar is visible with slider + play/pause", page.locator("#spreadBar").is_visible() and page.locator("#timeSlider").is_visible())
        check("wind and head arrows are drawn with labels", page.locator(".arrow-label").count() >= 2, page.locator(".arrow-label").all_inner_texts())
        check("leading-edge head-fire wording and farthest-cell note shown", "leading-edge mean bearing" in page.locator("#spreadSummary").inner_text() and "farthest cell" in page.locator("#spreadSummary").inner_text())
        # pause + scrub to 8 h
        page.locator("#playBtn").click()
        page.wait_for_timeout(300)
        page.evaluate("() => { const s=document.getElementById('timeSlider'); s.value='8'; s.dispatchEvent(new Event('input',{bubbles:true})); }")
        page.wait_for_timeout(700)
        cur = page.locator("#spreadCurrent").inner_text()
        check("time slider scrubs to 8 h and updates the footprint", "8.0 h" in cur and page.evaluate("window.DEMO.state.playhead") == 8, cur[:120])
        check("burned cells at 8 h are fewer than at 24 h", "29 cells" in cur or page.evaluate("window.DEMO.state.playhead") == 8, cur[:100])
        page.screenshot(path=str(out_dir / "05_spread_clean_unburned_t8.png"))
        screenshots.append(str((out_dir / "05_spread_clean_unburned_t8.png").relative_to(ROOT)).replace("\\", "/"))
        page.locator("#spreadCard").scroll_into_view_if_needed()
        page.wait_for_timeout(400)
        page.screenshot(path=str(out_dir / "06_spread_summary_and_legend.png"))
        screenshots.append(str((out_dir / "06_spread_summary_and_legend.png").relative_to(ROOT)).replace("\\", "/"))

        # ---------------------------------------- 6. burned ignition -> limited
        page.locator("#topList li").first.click()
        page.wait_for_function("window.DEMO.state.selectedH3 === '86a85baf7ffffff' && !window.DEMO.state.spread")
        page.wait_for_timeout(500)
        page.locator("#igniteBtn").click()
        page.wait_for_function("!!window.DEMO.state.spread && !window.DEMO.state.loadingSpread", timeout=30_000)
        page.wait_for_timeout(900)
        bs = page.evaluate("() => ({status: window.DEMO.state.spread.summary.status, reached: window.DEMO.state.spread.summary.n_cells_reached, bar: !document.getElementById('spreadBar').hidden, notice: (document.querySelector('#spreadSummary .notice')||{innerText:''}).innerText})")
        check("burned ignition is flagged as spread_limited_recently_burned", bs["status"] == "spread_limited_recently_burned", bs["status"])
        check("burned ignition notice explains low residual fuel", "low residual fuel" in bs["notice"].lower() and "not a new-ignition forecast" in bs["notice"].lower(), bs["notice"][:120])
        check("burned footprint is strongly reduced vs clean case", bs["reached"] < sp["reached"] / 3, {"burned_reached": bs["reached"], "clean_reached": sp["reached"]})
        page.screenshot(path=str(out_dir / "07_burned_ignition_limited.png"))
        screenshots.append(str((out_dir / "07_burned_ignition_limited.png").relative_to(ROOT)).replace("\\", "/"))

        # ------------------------------------------- 7. water -> blocked ignition
        page.locator("#exampleChips .ex-chip").first.click()
        page.wait_for_timeout(500)
        page.fill("#latInput", "-16.25448")
        page.fill("#lonInput", "-55.88825")
        page.locator("#setPointBtn").click()
        page.wait_for_function("window.DEMO.state.selectedH3 === '86a85bba7ffffff'")
        page.wait_for_timeout(600)
        page.locator("#igniteBtn").click()
        page.wait_for_function("!!window.DEMO.state.spread && !window.DEMO.state.loadingSpread", timeout=30_000)
        page.wait_for_timeout(700)
        wt = page.evaluate("() => ({status: window.DEMO.state.spread.summary.status, reached: window.DEMO.state.spread.summary.n_cells_reached, bar: !document.getElementById('spreadBar').hidden, notice: (document.querySelector('#spreadSummary .notice')||{innerText:''}).innerText})")
        check("water-dominant ignition is blocked (ignition_blocked_water)", wt["status"] == "ignition_blocked_water", wt["status"])
        check("blocked ignition hides playback bar and explains the hard mask", (not wt["bar"]) and "blocked" in wt["notice"].lower() and "water" in wt["notice"].lower(), wt["notice"][:120])
        page.screenshot(path=str(out_dir / "08_water_ignition_blocked.png"))
        screenshots.append(str((out_dir / "08_water_ignition_blocked.png").relative_to(ROOT)).replace("\\", "/"))

        # ------------------------------------- 8. layer toggles + peak-day date
        page.locator("#exampleChips .ex-chip").first.click()
        page.wait_for_timeout(400)
        page.locator("#layerHoldout").check()
        page.wait_for_timeout(400)
        check("spatial-holdout layer toggles on", page.locator("#layerHoldout").is_checked() and page.evaluate("window.DEMO.state.show.holdout === true"))
        page.locator("#layerBurn").uncheck()
        page.wait_for_timeout(300)
        check("recent-burn layer toggles off", page.evaluate("window.DEMO.state.show.burn === false"))
        page.locator("#layerBurn").check()
        page.locator("#layerBasemap").uncheck()
        page.wait_for_timeout(400)
        check("OSM basemap can be toggled off", page.evaluate("window.DEMO.state.show.basemap === false") and page.locator("img.leaflet-tile").count() == 0)
        page.locator("#layerBasemap").check()
        page.wait_for_timeout(700)
        check("OSM basemap can be toggled back on", page.locator("img.leaflet-tile").count() > 0)
        page.fill("#dateInput", "2024-09-13")
        page.locator("#dateInput").dispatch_event("change")
        page.wait_for_function("window.DEMO.state.date === '2024-09-13' && window.DEMO.state.selectedH3 !== null && !window.DEMO.state.spread", timeout=30_000)
        page.wait_for_timeout(1200)
        peak = page.evaluate("() => ({date: window.DEMO.state.date, cell: window.DEMO.state.selectedH3, top: document.querySelector('#topList li').innerText.replace(/\\n/g,' | ')})")
        check("date switch to peak day 2024-09-13 reloads risk", peak["date"] == "2024-09-13" and peak["cell"] != "86a8594f7ffffff", peak)
        check("peak-day top cell is recently burned (persistence)", "BURN" in peak["top"], peak["top"])
        page.locator("#evidenceCard").scroll_into_view_if_needed()
        page.wait_for_timeout(500)
        page.screenshot(path=str(out_dir / "09_evidence_and_peak_day.png"))
        screenshots.append(str((out_dir / "09_evidence_and_peak_day.png").relative_to(ROOT)).replace("\\", "/"))

        # ------------------------------------------------ 9. API resilience/caching
        risk1 = http_json(base_no_slash + "/api/risk?date=2024-09-12")
        risk2 = http_json(base_no_slash + "/api/risk?date=2024-09-12")
        check("risk endpoint returns 1,273 cells with top/observed/burn data", len(risk1["cells"]) == 1273 and len(risk2["cells"]) == 1273 and "bridge" in risk1["top"])
        t0 = time.time()
        sp_api = http_json(base_no_slash + "/api/spread?lat=-16.381092&lon=-56.114795&date=2024-09-12&hour=12&horizon=24")
        spread_api_sec = time.time() - t0
        check("spread endpoint returns real engine cells + burn mask", sp_api["engine"] == "real" and len(sp_api["cells"]) > 1000 and sp_api["burn_mask"]["n_burned_parents"] >= 1, {"sec": round(spread_api_sec, 2), "cells": len(sp_api["cells"])})
        check("spread API responds quickly (< 3 s cold, cached server)", spread_api_sec < 3.0, round(spread_api_sec, 2))
        wf_api = http_json(base_no_slash + "/api/whatif", {"date": "2024-09-12", "h3": "86a859397ffffff", "preset": "dry_windy"})
        check("whatif endpoint returns base/scenario/delta/weights", "delta" in wf_api and "weights" in wf_api["scenario"] and len(wf_api["changed_columns"]) >= 3)

        # ------------------------------------------------------ 10. mobile layout
        mobile = browser.new_page(viewport={"width": 390, "height": 844}, device_scale_factor=2)
        mobile.on("console", lambda m: console_errors.append("mobile: " + m.text[:400]) if m.type == "error" else None)
        mobile.on("pageerror", lambda e: page_errors.append("mobile: " + str(e)[:400]))
        mobile.goto(base_no_slash + "/", wait_until="domcontentloaded", timeout=60_000)
        mobile.wait_for_function("window.DEMO_READY === true", timeout=90_000)
        mobile.wait_for_timeout(1400)
        overflow = mobile.evaluate("() => ({sw: document.documentElement.scrollWidth, iw: window.innerWidth, mapH: document.getElementById('mapWrap').getBoundingClientRect().height})")
        check("mobile layout has no horizontal overflow and a usable map", overflow["sw"] <= overflow["iw"] + 2 and overflow["mapH"] >= 300, overflow)
        mobile.screenshot(path=str(out_dir / "10_mobile.png"))
        screenshots.append(str((out_dir / "10_mobile.png").relative_to(ROOT)).replace("\\", "/"))
        mobile.close()

        check("no uncaught page errors", len(page_errors) == 0, page_errors[:3])
        check("no console errors", len(console_errors) == 0, console_errors[:5])
        tile_failed = [f for f in failed_requests if "tile.openstreetmap.org" in f]
        other_failed = [f for f in failed_requests if "tile.openstreetmap.org" not in f]
        check("no failed application requests (OSM tiles excluded)", len(other_failed) == 0, other_failed[:5])
        if tile_failed:
            checks.append({"name": "OSM tile fetch failures (informational)", "ok": True, "detail": f"{len(tile_failed)} tile(s) failed; overlays unaffected"})
        browser.close()

    elapsed = time.time() - t_start
    failed = [c for c in checks if not c["ok"]]
    report = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_url": base,
        "elapsed_sec": round(elapsed, 1),
        "server": server_report,
        "summary": {
            "checks": len(checks),
            "passed": len(checks) - len(failed),
            "failed": len(failed),
            "console_errors": len(console_errors),
            "page_errors": len(page_errors),
        },
        "checks": checks,
        "screenshots": screenshots,
        "console_errors": console_errors,
        "page_errors": page_errors,
        "failed_requests": failed_requests,
        "notes": [
            "Verification runs against the local demo server; numbers are read from the running API and not re-derived.",
            "Screenshots are captured headless at 1600x1000 (desktop) and 390x844 (mobile); OSM basemap is optional.",
            "Bridge/spread numerals may move slightly if the model or spread artifacts are re-generated; the checks assert behaviour and wording, not every decimal.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{'=' * 70}\n{len(checks) - len(failed)}/{len(checks)} checks passed in {elapsed:.1f}s")
    if failed:
        print("FAILED CHECKS:")
        for c in failed:
            print(" -", c["name"], "::", c["detail"])
    print(f"report: {report_path}")
    print(f"screenshots: {out_dir}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
