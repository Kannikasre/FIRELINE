# Progress log

## Phase 0: setup and data plan (partial)
Done:
- Repo skeleton, `config/sim.yaml` (single source of the 64x64, 100 m, 10 min constants), loader, Makefile, pyproject, CI workflow.
- `tests/test_constants.py`: passes when called directly. pytest could not be installed offline.
- Source availability table in `docs/DATA_SOURCES.md`; failures logged in `docs/DATA_ISSUES.md`.

Open:
- No network, so no source link is verified and no data is collected. The gate "source availability table written" holds only with that caveat.
- The Makefile needs GNU make, which is absent on this Windows machine.
- The brief names Apple Silicon. This machine is Windows with Python 3.14, where numba and lightgbm wheels may be missing. The plan is to pin Python 3.12 via uv.
- Study region, tile index and `scripts/fetch_data.py` not yet written.

## Phase 0 update
- `scripts/fetch_data.py` written (DEM, WorldCover, weather, FIRMS, OSM, UCI; manual-step list for the rest). It has a DNS check with a time limit and logs failures instead of aborting.
- First real download: Open-Meteo weather for 2024-01-01 to 2024-01-03 (72 hourly rows, units m/s, degC, %, mm, UTC), recorded in data/MANIFEST.json. The 2019-2024 request, the DEM tile and the OSM file had not completed when this was written.
- Links are verified only where a download succeeded (Open-Meteo). The rest stay unverified.

## Phase 2 (started): simulator on synthetic terrain
- Built `fireline.sim` (spread, CA, Dijkstra reference, weather events, fuel table), `fireline.data.synthetic`, and `tests/test_sim_physics.py`.
- Gate so far: 20 tests pass (run through a small runner because pytest cannot be installed offline). A 24 h episode takes 0.17 s on this machine.
- All of it uses SYNTHETIC terrain. Fuel parameters are uncalibrated. Calibration against real fires has not started, because no fire data has been collected.
- CA-versus-Dijkstra agreement is not convergence; see docs/METHODOLOGY.md.

## Phase 4: agents and optimiser (synthetic)
Built the fleet executor, strategies S0 to S4 with explanations, the episode runner and `scripts/phase4_smoke.py`.
Gate: 31 tests pass (constraints on capacity, cooldown, speed, tank, refill at depot, buffer, water; target uniqueness; fairness incl. identical random stream). A test caught a bug where `eta_steps` held the Hungarian cost; fixed.

First comparison (reports/phase4_smoke.json): 12 SYNTHETIC scenarios, 3 ignitions, wind 7-12 m/s, RH 10-20 %, fleet 2 crew + 1 engine + 1 dozer + 1 helicopter, 96 steps. Burned area, mean over scenarios:

| Strategy | Burned ha | Diff vs S1, 95% CI | W/T/L vs S1 | Contained |
|---|---|---|---|---|
| S0 no response | 632.3 | +499.8 [+379.9, +618.2] | 0/0/12 | 0% |
| S1 greedy (baseline) | 132.6 | 0 | - | 75% |
| S2 static random | 484.6 | +352.0 [+232.1, +472.3] | 1/0/11 | not recorded here |
| S3 threat + Hungarian | 14.5 | -118.1 [-224.9, -25.9] | 11/0/1 | 100% |
| S3 + physics risk | 12.3 | -120.2 [-227.9, -26.7] | 12/0/0 | 100% |
| S4 predictive MPC | 18.2 | -114.3 [-220.5, -25.1] | 11/0/1 | 100% |

Honest reading:
- S1's mean is driven by four large fires (394, 228, 594 and 249 ha); in the other eight scenarios it burns 5 to 42 ha. The CIs are wide for that reason.
- S4 did not beat S3 here (18.2 vs 14.5 ha). In scenario 10, S4 burned 67 ha against 15 for S3. Lookahead has not shown a benefit yet.
- Physics risk helped S3 slightly (12.3 vs 14.5 ha), not tested for significance.
- S3 loses to S1 in one scenario (19 vs 17 ha in scenario 1).
- S4's slowest decision took 604 ms, within the 2 s budget; S3's 16 ms.
- Scenarios were not tuned and fuel parameters are uncalibrated, so these numbers say nothing about real fires.

## Phase 5: evaluation (synthetic)
- `scripts/run_evaluation.py` ran 2,000 episodes in 1,539 s (16 CPUs, 14 workers): 100 held-out scenarios (seeds 1000-1099) x 9 strategy variants, adaptability (20 scenarios x 6 conditions x 4 strategies) and sensitivity (20 scenarios x 13 settings).
- `scripts/make_eval_report.py` writes reports/EVALUATION.md, figures and summary.png from reports/results.json. Outputs: results.json, results.csv, episodes_raw.json.
- Headline: S4+risk minus S1 = -73.3 ha [-111.1, -40.2], Holm p 1.8e-8. S4 does not beat S3 (-4.6 ha, p 0.52). Adaptability is not demonstrated. Decision-time budget is not met for large fires (9 of 120 idle-machine decisions over 2 s).
- Gate: results.json and EVALUATION.md generated; non-wins reported (section 4 and 7 of EVALUATION.md). Tests not re-run after this phase added code to the strategies (breaks flag) and episode runner; see below.

## Phase 6: API and UI
- Backend `src/fireline/api/app.py` (FastAPI): meta, scenario, run jobs, forecast, results, episodes, dataset, model, allow-listed files, SPA serving. `tests/test_api.py` has 7 tests, all passing.
- Frontend `web/` (React 19, TypeScript strict, Vite): Data, Scenario, Forecast, Operate, Compare, Model. Production build in `web/dist`, fonts bundled, no external URLs.
- `scripts/ui_qa.py` (Playwright, Chrome channel): screenshots of every route in light and dark in `docs/screenshots/`, axe results in `reports/axe.json`: 0 violations on 12 route/theme combinations, 0 console errors.
- Visual review found and fixed: truncated KPI cells, wrapped header controls, markers too small, raw float in a label, similar grass and cropland colours, and a real bug on Operate. When one strategy contained the fire early, its series was shorter than the baseline's, so the KPI strip showed "--" and the map went blank near the end. Indices are now clamped per run.
- Not built (also in ASSUMPTIONS_AND_LIMITATIONS.md): map pan and zoom, brush-select, drag-to-reassign, planned-routes layer, missingness and before/after data panels, compact tablet layout, ROC/PR/SHAP on the Model page (no model exists), ESLint/Prettier, `make offline-check`.
- Model page and Data quality panel show honest empty states because Phases 1 and 3 are blocked on real data.

## Phase 7: docs and audit
- Added `README.md`, `DATASET_CARD.md`, `MODEL_CARD.md`, `API.md`, `USER_GUIDE.md`, `SELF_REVIEW.md`; rewrote `REQUIREMENTS_TRACE.md` with final statuses (several "Not met").
- Added `scripts/offline_check.py`, `scripts/audit.py` and Makefile targets (`offline-check`, `eval`, `report`, `ui-qa`, `audit`). pytest was installed this session; 36 tests pass (68.7 s).
- `python scripts/audit.py`: 12 of 12 mechanical checks pass (`reports/audit.json`). Passing the audit does not mean the requirements are met; see SELF_REVIEW.md.
- Found `wildfire datasets/` (FPA-FOD SQLite with 1,880,465 fires; about 40,000 wildfire/no-wildfire JPEGs) added by the team on 2026-12-20. Documented but not processed.
- Not done: Phase 1 (pipeline), Phase 2 (calibration), Phase 3 (models).

## Phases 1 and 3 on the team-supplied real data (2026-12-21)
- `src/fireline/data/fpa_fod.py`, `scripts/build_fpa_dataset.py`: FPA-FOD cleaned (1,880,465 to 1,880,461 rows), year splits 1992-2009 / 2010-2012 / 2013-2015, `reports/data_quality.json`.
- `scripts/train_fpa_models.py`: vulnerability (AUC 0.781 [0.775, 0.787] vs state-month baseline 0.706) and ignition occurrence (AUC 0.864 vs climatology 0.853) on held-out years.
- `scripts/prep_images.py`, `scripts/train_image_model.py`: 42,850 tiles; 2 truncated files logged. CNN test accuracy 97.8%, but a longitude/latitude-only model gets 99.95%, so the labels follow location and the CNN result is not reported as fire detection.
- A 96 px network took about 14 min per epoch on this machine, so tiles were resized to 64 px.
- API `/api/model` and `/api/dataset`, Model and Data pages now show these results; the top bar no longer shows the synthetic scenario on the Model page. Tests: `tests/test_models.py` (6).
- Not done: weather/terrain features for FPA-FOD locations (not collected), spread-model calibration, linking the risk model to the optimiser.
