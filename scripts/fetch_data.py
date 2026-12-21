"""One-time data collection for the Fireline-Ooty dataset.

This is the only part of the project that uses the network. Every download is
cached under data/raw/<source>/ and recorded with its SHA-256 in
data/MANIFEST.json, so reruns need no connection. Failures never abort the run:
they are appended to docs/DATA_ISSUES.md and the script moves on.

Usage:
    python scripts/fetch_data.py --list
    python scripts/fetch_data.py --sources dem worldcover weather
    FIRMS_MAP_KEY=... python scripts/fetch_data.py --sources firms
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import socket
import sys
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
MANIFEST = ROOT / "data" / "MANIFEST.json"
ISSUES = ROOT / "docs" / "DATA_ISSUES.md"

# Study-area bounding box (west, south, east, north); justified in docs/DATASET_CARD.md.
NILGIRIS_BBOX = (76.3, 11.1, 77.1, 11.8)
CENTRE = (11.4, 76.7)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def log_issue(source: str, problem: str) -> None:
    ISSUES.parent.mkdir(parents=True, exist_ok=True)
    with ISSUES.open("a", encoding="utf-8") as f:
        f.write(f"| {dt.date.today()} | {source} | {problem} | see docs/DATA_SOURCES.md |\n")
    print(f"[issue] {source}: {problem}", file=sys.stderr)


def record(source: str, path: Path, url: str, licence: str, citation: str) -> None:
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"files": []}
    manifest["files"] = [f for f in manifest["files"] if f["path"] != str(path.relative_to(ROOT))]
    manifest["files"].append(
        {
            "source": source,
            "path": str(path.relative_to(ROOT)).replace("\\", "/"),
            "url": url,
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
            "downloaded": dt.date.today().isoformat(),
            "licence": licence,
            "citation": citation,
        }
    )
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def host_resolves(url: str, timeout: float = 8.0) -> bool:
    """DNS check with a hard time limit (urlopen's timeout does not cover DNS on Windows)."""
    host = urllib.parse.urlparse(url).hostname or ""
    ok: list[bool] = []

    def probe() -> None:
        try:
            socket.getaddrinfo(host, 443)
            ok.append(True)
        except OSError:
            pass

    t = threading.Thread(target=probe, daemon=True)
    t.start()
    t.join(timeout)
    return bool(ok)


def download(source: str, url: str, name: str, licence: str, citation: str) -> Path | None:
    dest = RAW / source / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[cache] {dest.relative_to(ROOT)}")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    if not host_resolves(url):
        log_issue(source, f"host does not resolve (no network?): {urllib.parse.urlparse(url).hostname}")
        return None
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "fireline-data-fetch"})
        with urllib.request.urlopen(req, timeout=60) as r, tmp.open("wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        tmp.unlink(missing_ok=True)
        log_issue(source, f"download failed for {url}: {e}")
        return None
    record(source, dest, url, licence, citation)
    print(f"[ok] {dest.relative_to(ROOT)}")
    return dest


def fetch_dem() -> None:
    """Copernicus DEM GLO-30, one 1-degree COG per tile covering the bbox."""
    w, s, e, n = NILGIRIS_BBOX
    for lat in range(int(s), int(n) + 1):
        for lon in range(int(w), int(e) + 1):
            tile = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM"
            download(
                "dem",
                f"https://copernicus-dem-30m.s3.amazonaws.com/{tile}/{tile}.tif",
                f"{tile}.tif",
                "Copernicus DEM licence (free, attribution)",
                "ESA/Copernicus DEM GLO-30, https://registry.opendata.aws/copernicus-dem/",
            )


def fetch_worldcover() -> None:
    """ESA WorldCover 2021 v200; 3x3 degree tiles named by lower-left corner."""
    w, s, e, n = NILGIRIS_BBOX
    lats = sorted({(int(s) // 3) * 3, (int(n) // 3) * 3})
    lons = sorted({(int(w) // 3) * 3, (int(e) // 3) * 3})
    for lat in lats:
        for lon in lons:
            name = f"ESA_WorldCover_10m_2021_v200_N{lat:02d}E{lon:03d}_Map.tif"
            download(
                "worldcover",
                f"https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/{name}",
                name,
                "CC-BY-4.0",
                "Zanaga et al. 2022, ESA WorldCover 10 m 2021 v200",
            )


def fetch_weather(start: str, end: str) -> None:
    """Open-Meteo historical (ERA5-based) hourly weather at the area centre."""
    hourly = (
        "temperature_2m,relative_humidity_2m,precipitation,"
        "wind_speed_10m,wind_direction_10m,wind_gusts_10m"
    )
    q = urllib.parse.urlencode(
        {
            "latitude": CENTRE[0],
            "longitude": CENTRE[1],
            "start_date": start,
            "end_date": end,
            "hourly": hourly,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
    )
    download(
        "weather",
        f"https://archive-api.open-meteo.com/v1/archive?{q}",
        f"open_meteo_{start}_{end}.json",
        "CC-BY-4.0 (Open-Meteo; contains Copernicus ERA5 data)",
        "Hersbach et al. 2023 ERA5 via Open-Meteo, https://open-meteo.com/en/docs/historical-weather-api",
    )


def fetch_firms(start: str, end: str) -> None:
    """VIIRS SNPP standard-processing detections, 5-day windows (API limit)."""
    key = os.environ.get("FIRMS_MAP_KEY")
    if not key:
        log_issue("firms", "FIRMS_MAP_KEY not set; request a free key at https://firms.modaps.eosdis.nasa.gov/api/map_key/")
        return
    w, s, e, n = NILGIRIS_BBOX
    day = dt.date.fromisoformat(start)
    last = dt.date.fromisoformat(end)
    while day <= last:
        span = min(5, (last - day).days + 1)
        url = (
            f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/VIIRS_SNPP_SP/"
            f"{w},{s},{e},{n}/{span}/{day.isoformat()}"
        )
        download("firms", url, f"viirs_snpp_{day.isoformat()}_{span}d.csv",
                 "NASA open data, cite FIRMS", "NASA FIRMS, https://firms.modaps.eosdis.nasa.gov/")
        day += dt.timedelta(days=span)


def fetch_osm() -> None:
    download(
        "osm",
        "https://download.geofabrik.de/asia/india/southern-zone-latest.osm.pbf",
        "southern-zone-latest.osm.pbf",
        "ODbL",
        "OpenStreetMap contributors via Geofabrik",
    )


def fetch_uci() -> None:
    download(
        "uci",
        "https://archive.ics.uci.edu/static/public/162/forest+fires.zip",
        "forest_fires.zip",
        "CC-BY-4.0",
        "Cortez & Morais 2007, UCI Forest Fires",
    )


def manual_steps() -> None:
    print(
        "Manual steps (account or large files, not automated):\n"
        " - MODIS MCD64A1: Earthdata login, https://lpdaac.usgs.gov/products/mcd64a1v061/ ; save HDF to data/raw/mcd64a1/\n"
        " - Global Fire Atlas: https://www.globalfiredata.org/fireatlas.html ; save to data/raw/fire_atlas/\n"
        " - NDVI MOD13Q1: Earthdata login, https://lpdaac.usgs.gov/products/mod13q1v061/ ; save to data/raw/ndvi/\n"
        " - Next Day Wildfire Spread: https://huggingface.co/datasets/TheRootOf3/next-day-wildfire-spread ; save to data/raw/ndws/"
    )


SOURCES = {
    "dem": fetch_dem,
    "worldcover": fetch_worldcover,
    "osm": fetch_osm,
    "uci": fetch_uci,
}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true")
    p.add_argument("--sources", nargs="*", default=[])
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default="2024-12-31")
    a = p.parse_args()
    names = list(SOURCES) + ["weather", "firms"]
    if a.list or not a.sources:
        print("sources:", ", ".join(names))
        manual_steps()
        return 0
    for s in a.sources:
        if s == "weather":
            fetch_weather(a.start, a.end)
        elif s == "firms":
            fetch_firms(a.start, a.end)
        elif s in SOURCES:
            SOURCES[s]()
        else:
            print(f"unknown source {s}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
