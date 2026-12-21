"""Visual QA: screenshots of every route in both themes and axe-core accessibility checks.

Needs the app running (uvicorn fireline.api.app:app) and Chrome installed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
OUT = ROOT / "docs" / "screenshots"
OUT.mkdir(parents=True, exist_ok=True)
AXE = (ROOT / "web" / "node_modules" / "axe-core" / "axe.min.js").read_text(encoding="utf-8")
Q = "?seed=17&ws=10&wd=250&rh=12&ni=3"
ROUTES = ["data", "scenario", "forecast", "operate", "compare", "model"]


def run_axe(page) -> list[dict]:
    page.evaluate(AXE)
    res = page.evaluate("axe.run(document, {runOnly: {type: 'tag', values: ['wcag2a','wcag2aa','wcag21a','wcag21aa','wcag22aa']}})")
    return [{"id": v["id"], "impact": v["impact"], "help": v["help"], "nodes": len(v["nodes"]),
             "targets": [n["target"] for n in v["nodes"][:3]]} for v in res["violations"]]


def main() -> None:
    report: dict[str, list[dict]] = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        for theme in ("light", "dark"):
            ctx = browser.new_context(viewport={"width": 1440, "height": 1150}, color_scheme=theme)
            ctx.add_init_script(f"localStorage.setItem('theme', '{theme}')")
            page = ctx.new_page()
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
            for route in ROUTES:
                page.goto(f"{BASE}/{route}{Q}")
                page.wait_for_load_state("networkidle")
                if route == "operate":
                    page.get_by_role("button", name="Run simulation").click()
                    page.get_by_role("slider", name="Simulation time").wait_for(timeout=120000)
                    page.wait_for_timeout(500)
                    page.get_by_role("slider", name="Simulation time").focus()
                    page.keyboard.press("End")
                    page.wait_for_timeout(300)
                    page.get_by_role("slider", name="Simulation time").evaluate("e => { e.value = Math.round(e.max * 0.35); e.dispatchEvent(new Event('input', {bubbles: true})); }")
                    page.wait_for_timeout(300)
                    page.locator("canvas").nth(1).click(position={"x": 300, "y": 300})
                if route == "forecast":
                    page.wait_for_selector("text=Most vulnerable", timeout=120000)
                page.wait_for_timeout(300)
                page.screenshot(path=str(OUT / f"{route}-{theme}.png"), full_page=False)
                report[f"{route}-{theme}"] = run_axe(page)
            report[f"console-errors-{theme}"] = [{"id": "console", "impact": "n/a", "help": e, "nodes": 0, "targets": []} for e in errors]
            ctx.close()
        browser.close()
    (ROOT / "reports" / "axe.json").write_text(json.dumps(report, indent=1))
    for k, v in report.items():
        print(k, "violations:", len(v), [x["id"] for x in v])


if __name__ == "__main__":
    main()
