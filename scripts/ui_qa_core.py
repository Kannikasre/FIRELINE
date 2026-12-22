"""Drives the new 3D pages in a real browser (Edge via Playwright): play, ignite, order a unit, change wind, switch strategy, Blackout checkpoints.
Saves screenshots to reports/ui and fails on any console error or page error. Needs the app running on 127.0.0.1:8000."""
import asyncio
import sys

from playwright.async_api import async_playwright

BASE = "http://127.0.0.1:8000"


async def main() -> int:
    errors: list[str] = []
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="msedge", args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = await b.new_page(viewport={"width": 1440, "height": 900})
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errors.append(str(e)))
        await pg.goto(f"{BASE}/command?seed=11"); await pg.wait_for_timeout(2500)
        canvas = pg.locator("canvas").first
        box = await canvas.bounding_box()
        await pg.get_by_role("radio", name="Add ignition").click()
        await pg.mouse.click(box["x"] + box["width"] * 0.3, box["y"] + box["height"] * 0.7); await pg.wait_for_timeout(800)
        await pg.get_by_label("Wind direction").fill("120"); await pg.get_by_role("button", name="Apply wind from now").click()
        await pg.select_option("select >> nth=0", "S1"); await pg.wait_for_timeout(500)
        await pg.get_by_role("button", name="Step one interval").click(); await pg.wait_for_timeout(1500)
        await pg.get_by_role("radio", name="Order unit").click()
        await pg.get_by_role("button", name="crew 0").first.click()
        await pg.mouse.click(box["x"] + box["width"] * 0.5, box["y"] + box["height"] * 0.5); await pg.wait_for_timeout(500)
        await pg.get_by_role("button", name="Play").click(); await pg.wait_for_timeout(6000)
        await pg.get_by_role("button", name="Pause").click()
        body = await pg.inner_text("body")
        assert "ordered by you" in body or "YOU" in body, "manual order not visible"
        assert "ignition added" in body and "wind set to" in body, "log lacks what-if events"
        await pg.screenshot(path="reports/ui/command_interaction.png")
        await pg.goto(f"{BASE}/blackout"); await pg.wait_for_timeout(2500)
        await pg.get_by_role("radio", name="CAL01").click(); await pg.wait_for_timeout(1500)
        await pg.get_by_role("checkbox", name="Show CAL01 truth instead (comparison only)").check(); await pg.wait_for_timeout(800)
        await pg.screenshot(path="reports/ui/blackout_cal01_truth.png")
        await pg.get_by_role("radio", name="BLIND02").click(); await pg.get_by_role("button", name="54", exact=True).click(); await pg.wait_for_timeout(1500)
        assert await pg.get_by_role("checkbox", name="Show CAL01 truth instead (comparison only)").is_disabled()
        await b.close()
    print("console/page errors:", errors or "none")
    return 1 if errors else 0


sys.exit(asyncio.run(main()))
