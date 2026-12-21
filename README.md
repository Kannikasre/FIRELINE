# Fireline: wildfire simulation and containment (Ooty Hacks 2026, Mission 01)

A 64 x 64 grid (100 m cells, 10-minute steps) wildfire simulator, a fleet of simulated firefighting units, four dispatch strategies, a paired evaluation and a web UI.

**Read this first.** The simulation and the optimiser results are on SYNTHETIC terrain with uncalibrated parameters. Separately, models were trained on the real FPA-FOD records (vulnerability AUC 0.78, ignition occurrence AUC 0.86 on held-out years); they are not connected to the simulator. A satellite-tile classifier was also trained and shown to be location-confounded. See `docs/SELF_REVIEW.md` and `docs/MODEL_CARD.md`.

## Run
```
make setup                       # python deps, npm deps (torch only for the tile model)
make data train                  # rebuild the real-data models (about 15 min tabular, 30+ min images)
cd web && npm run build && cd ..
PYTHONPATH=src python -m uvicorn fireline.api.app:app --port 8000
```
Open http://127.0.0.1:8000. Without `make` (Windows), run the commands in the `Makefile` directly. `make audit` runs tests, the offline check and the mechanical audit (`reports/audit.json`).

## Headline result (synthetic, 100 held-out scenarios)
S4 predictive planner with physics risk burns 58.1 ha on average versus 131.4 ha for greedy nearest (paired difference -73.3 ha, 95% CI [-111.1, -40.2], Holm p 1.8e-8). The simpler S3 dispatcher is statistically indistinguishable from S4. The result depends on an assumed helicopter unit. Full details and non-wins: `reports/EVALUATION.md`.

## Requirement to evidence
| Requirement | Where | Status |
|---|---|---|
| 1 Data preprocessing | `scripts/build_fpa_dataset.py`, `reports/data_quality.json`, `docs/DATASET_CARD.md` | Partly met |
| 2 Predictive models | `scripts/train_fpa_models.py`, `docs/MODEL_CARD.md`, Model page | Partly met |
| 3 Physics simulation | `src/fireline/sim`, `docs/METHODOLOGY.md` | Synthetic |
| 4 Multi-agent | `src/fireline/agents` | Done |
| 5 Optimisation | `src/fireline/optim` | Synthetic |
| 6 Visualisation | `web/`, `docs/USER_GUIDE.md`, `docs/DESIGN_SYSTEM.md` | Done with gaps |
| 7 Evaluation | `reports/EVALUATION.md` | Synthetic |

Full trace: `docs/REQUIREMENTS_TRACE.md`. Other docs: `METHODOLOGY`, `API`, `PROGRESS`, `DATA_SOURCES`, `DATA_ISSUES`.

## Layout
`config/` parameters (single source of constants) · `src/fireline/` sim, agents, optim, eval, api · `web/` React UI · `scripts/` data fetch, evaluation, report, QA, audit · `tests/` · `reports/` results and figures · `docs/`.
