# API

FastAPI app `fireline.api.app:app`. Interactive schema at `/docs` while running. Array fields (elevation, fuel, frames and so on) are base64-encoded typed arrays; the UI decodes them in `web/src/lib/decode.ts`.

| Method and path | Purpose |
|---|---|
| `GET /api/meta` | constants (64, 100 m, 10 min), strategies, fleet unit specs |
| `POST /api/scenario` | build and validate a scenario (seed, wind, humidity, ignitions, fleet, events); returns terrain layers and weather |
| `POST /api/run` | start a background run (202 with job id) |
| `GET /api/run/{job_id}` | poll a run; result holds per-frame states, units, series and KPIs |
| `POST /api/forecast?rollouts=` | ensemble burn probability and arrival quantiles (default 30, allowed 5 to 100) |
| `GET /api/results` | `reports/results.json` |
| `GET /api/episodes` | per-episode raw results |
| `GET /api/dataset` | manifest, lineage and parsed data issues |
| `GET /api/model` | reports that no model exists |
| `GET /api/files/{name}` | allow-listed report downloads |

Invalid ignitions (out of grid, on non-fuel) or fleets return 422 with a message. Runs use 2 worker threads.
