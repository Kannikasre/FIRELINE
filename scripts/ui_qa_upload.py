"""Browser check of the upload flow: upload terrain -> clean -> simulate on it; upload thermal+weather packets -> Blackout estimate.
Usage: python scripts/ui_qa_upload.py <dir with my_terrain.csv, my_thermal.csv, my_weather.csv>   (app must be running on 127.0.0.1:8000)"""
import asyncio
import sys

from playwright.async_api import async_playwright

BASE, D = "http://127.0.0.1:8000", sys.argv[1]


async def main() -> int:
    errors: list[str] = []
    async with async_playwright() as p:
        b = await p.chromium.launch(channel="msedge", args=["--use-gl=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        pg = await b.new_page(viewport={"width": 1440, "height": 1000})
        pg.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        pg.on("pageerror", lambda e: errors.append(str(e)))
        await pg.goto(f"{BASE}/data"); await pg.wait_for_timeout(1500)
        for f in ("my_terrain.csv", "my_thermal.csv", "my_weather.csv"):
            await pg.set_input_files("input[type=file]", f"{D}/{f}"); await pg.wait_for_timeout(2500)
        await pg.screenshot(path="reports/ui/data_upload.png", full_page=True)
        # terrain
        await pg.get_by_role("button", name="my_terrain.csv", exact=True).last.click(); await pg.wait_for_timeout(1500)
        await pg.get_by_role("button", name="Clean this dataset").click()
        await pg.get_by_text("What was changed").wait_for(timeout=60000)
        await pg.screenshot(path="reports/ui/data_clean.png", full_page=True)
        await pg.get_by_role("link", name="Simulate fire on this terrain").click(); await pg.wait_for_timeout(3500)
        body = await pg.inner_text("body")
        await pg.screenshot(path="reports/ui/command_own_terrain.png")
        assert "YOUR TERRAIN" in body, body[:400]
        await pg.get_by_role("button", name="Play").click(); await pg.wait_for_timeout(9000)
        await pg.screenshot(path="reports/ui/command_own_terrain.png")
        # packets
        await pg.goto(f"{BASE}/data"); await pg.wait_for_timeout(1500)
        for name in ("my_thermal.csv", "my_weather.csv"):
            await pg.get_by_role("button", name=name, exact=True).last.click(); await pg.wait_for_timeout(1000)
            await pg.get_by_role("button", name="Clean this dataset").click(); await pg.get_by_text("What was changed").wait_for(timeout=60000)
        await pg.goto(f"{BASE}/blackout?custom=1"); await pg.wait_for_timeout(2500)
        await pg.get_by_role("button", name="Estimate the fire from my packets").click()
        await pg.get_by_text("Withheld as future").wait_for(timeout=180000); await pg.wait_for_timeout(1500)
        await pg.screenshot(path="reports/ui/blackout_own_packets.png")
        await b.close()
    print("console/page errors:", errors or "none")
    return 1 if errors else 0


sys.exit(asyncio.run(main()))
