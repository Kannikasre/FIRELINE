# API

Interactive docs (OpenAPI): `/docs` when the server runs. Data page endpoints (all under `/api/data`):

| Method | Path | Purpose |
|---|---|---|
| GET | /datasets?q=&tag= | Library: built-in (REAL-SYNTHETIC-BENCHMARK) and uploaded datasets with role, rows, quality |
| PUT | /upload?filename=&delimiter= | Raw-body upload (CSV, TSV, JSON, GeoJSON, Excel, GeoTIFF, NetCDF, zipped shapefile, ZIP). Max 256 MB. Returns created datasets. 422 with a readable message for bad files, 413 for oversize |
| GET | /datasets/{id} | Detection (role, column suggestions with reasons and units), mapping, profile, preview, default pipeline |
| PATCH / DELETE | /datasets/{id} | Rename, tag, set role; delete (built-in datasets return 409) |
| POST | /datasets/{id}/duplicate | Editable copy |
| PUT | /datasets/{id}/mapping | Save column mapping and units (validated) |
| GET / POST | /templates | Reusable mapping templates |
| POST | /datasets/{id}/clean | Start a cleaning job `{steps?, checkpoint?:{scenario_id,cutoff_step}}` -> `{run_id}` |
| GET | /runs/{id} | Status, progress, stage, report (log, before/after profiles, changed-cell map, lineage) |
| WS | /ws/runs/{id} | Progress pushes until done |
| GET | /runs/{id}/table, /download, /layers | Cleaned table preview, gz download, 64x64 layers |
| POST | /environment | Merge cleaned terrain (+weather) into a 64x64 environment with derived features and lineage |
| GET | /datasets/{id}/packets?scenario_id=&cutoff= | Which packets are available at a checkpoint |

Phase 5 adds the simulation WebSocket and the remaining endpoints.
