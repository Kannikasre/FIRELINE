# Data collection issues

| Date | Source | Problem | Workaround |
|---|---|---|---|
| 2026-12-19 | All sources | The development machine had no internet in this session. DNS resolution failed for every host tested, including example.com. | None yet. `scripts/fetch_data.py` is to be run on a networked machine, or the session re-run with network access. |
| 2026-12-19 | weather | download failed for https://archive-api.open-meteo.com/v1/archive?latitude=11.4&longitude=76.7&start_date=2019-01-01&end_date=2024-12-31&hourly=temperature_2m%2Crelative_humidity_2m%2Cprecipitation%2Cwind_speed_10m%2Cwind_direction_10m%2Cwind_gusts_10m&wind_speed_unit=ms&timezone=UTC: The read operation timed out | see docs/DATA_SOURCES.md |
| 2026-12-19 | Network (session) | The first connectivity tests failed completely; a later retry worked partially. Reachable at the time: Open-Meteo, Hugging Face, Copernicus DEM bucket, globalfiredata.org. Not reachable: FIRMS, ESA WorldCover bucket, UCI. Throughput was about 1 MB per few minutes. | Downloads resume from a clean `.part` start only; retry later. |
| 2026-12-19 | osm | download failed for https://download.geofabrik.de/asia/india/southern-zone-latest.osm.pbf: The read operation timed out | see docs/DATA_SOURCES.md |
| 2026-12-19 | dem | download failed for https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N11_00_E076_00_DEM/Copernicus_DSM_COG_10_N11_00_E076_00_DEM.tif: The read operation timed out | see docs/DATA_SOURCES.md |
| 2026-12-19 | dem | download failed for https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N11_00_E077_00_DEM/Copernicus_DSM_COG_10_N11_00_E077_00_DEM.tif: <urlopen error _ssl.c:1063: The handshake operation timed out> | see docs/DATA_SOURCES.md |
| 2026-12-19 | worldcover | download failed for https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_N09E075_Map.tif: The read operation timed out | see docs/DATA_SOURCES.md |
