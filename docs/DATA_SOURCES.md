# Data sources and availability

Availability was tested on 2026-12-19. Status "unreachable" means DNS failed from the development session. It says nothing about the site itself. No link has been verified yet.

| Layer | Source | Account needed | Status |
|---|---|---|---|
| Fire detections | NASA FIRMS (area API) | Free MAP_KEY | unreachable, unverified |
| Burned area with burn date | MODIS MCD64A1 (LP DAAC) | Earthdata login | unreachable, unverified |
| Fire perimeters, daily progression | Global Fire Atlas | None | unreachable, unverified |
| Spread benchmark (US) | Next Day Wildfire Spread (Hugging Face) | None | unreachable, unverified |
| Tabular benchmark | UCI Forest Fires | None | unreachable, unverified |
| Elevation | Copernicus DEM GLO-30 (AWS Open Data) | None | unreachable, unverified |
| Land cover | ESA WorldCover 10 m (AWS) | None | unreachable, unverified |
| NDVI | MODIS MOD13Q1 / Sentinel-2 | Earthdata / Copernicus login | unreachable, unverified |
| Weather | Open-Meteo Historical API (ERA5-based) | None | unreachable, unverified |
| Roads, water, settlements | OpenStreetMap via Geofabrik | None | unreachable, unverified |

Manual steps the user must do: obtain a FIRMS MAP_KEY, an Earthdata login, and (for the ERA5 fallback) a Copernicus CDS token.

## Added 2026-12-20: files supplied by the team (`wildfire datasets/`)
FPA-FOD 1992 to 2015 SQLite (1,880,465 US fire records) and a train/valid/test wildfire / no-wildfire JPEG set (about 40,000 images). Provenance and licence not verified; not yet used. Details in `DATASET_CARD.md`.
