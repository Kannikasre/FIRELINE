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

## 2026-12-21 Restart on the new brief (FIRELINE + THE BLACKOUT, dynamic 3D platform)
The earlier build (synthetic terrain, FPA-FOD models, 2D React UI) stays in the repo. The new brief makes the Blackout zip's `core_reference/` the core data, so the simulator, models and UI will be rebuilt on it. The old synthetic-terrain results in `reports/` are not carried forward as FIRELINE results.

### Phase 0: inventory and plan (done)
- `scripts/inventory_blackout.py` profiles every CSV; `docs/DATA.md` has the dictionary and counts; `reports/inventory/blackout.json` holds the raw numbers.
- Brief's data claims re-verified against the files. One difference: **206** rock cells, not 205 (terrain and truth agree).
- `config/sim.yaml` gained the `blackout` section; `fireline.core.config` gained cell-id helpers.
- `tests/test_blackout_data.py` (6 new tests) pins grid constants, the cell-id convention, scenario/checkpoint facts and the truth rules. Full suite: 47 passed.
- `tasks.py` mirrors the Makefile because GNU make is not installed on this Windows machine; `python tasks.py extract|inventory|test|lint`.
- Environment: Windows, Python 3.14.5, Node 24, no `make`, no ruff/mypy/hypothesis/numba/lightgbm installed. The brief assumes an Apple Silicon Mac, so the 60 fps and Mac timing budgets can only be checked here on this machine's hardware.

### Gate result
Inventory and constants tests pass. Not yet done in Phase 0: CI update for the new targets, trace skeleton rows beyond the table below.

### Phase 1: backend and data pipeline (done, 2026-12-21)
Built (`src/fireline/data/`): `schema` (canonical fields, ranges, sentinels), `ingest` (CSV/TSV/JSON/GeoJSON/Excel/GeoTIFF/NetCDF/shapefile-zip/ZIP, encoding and delimiter sniffing, safe archive handling), `detect` (role, column and unit suggestions with reasons), `profile` (stats, missingness heatmap, sentinels, impossible values, spatial coverage, quality score), `pipeline` (ordered, toggleable steps, per-step log, imputed flags), `availability` (the single no-leakage function), `features` (slope, aspect, curvature, ruggedness, IDW), `store` (SQLite + files), `jobs`, `service`; API in `fireline/api/data_routes.py` (see docs/API.md).
Gate: supplied dirty files and deliberately broken files both process; `reports/data_quality_blackout.{json,md}` generated. Full suite 76 passed; ruff clean on the new code.
Real findings from testing, fixed: (1) pandas `interpolate(limit=2)` fills the first two samples of a longer gap, which would invent values, so gaps are now filled only when the whole gap fits the limit; (2) the first default pipeline imputed thermal readings with a global median, which fabricates evidence, so thermal imputation is off by default; (3) temporal fills mixed scenarios, so all series are grouped by scenario; (4) linear interpolation of wind direction across 350/10 degrees was wrong, so it is circular; (5) the raw profile called valid percent thermal values impossible.
Not done in Phase 1: no frontend for the Data page yet (Phase 5/6); `make` targets for clean are not added; mypy not run; 'use it' (turn a cleaned run into a runnable scenario) waits for the simulator (Phase 2). Wind from/toward convention still unverified.

### Phase 2: simulator and models (done, 2026-12-21)
Built: `fireline/ml/ignition_models.py`, `train_core.py` (scenario-grouped CV, calibration, bootstrap CIs, importance, missing-input robustness, selection rule), `risk.py`; `fireline/sim/core_env.py` (cleaned 64x64 core terrain), `engine.py` (stochastic CA, ensemble, scripted events, suppression hooks, common random numbers), `arrival_ref.py` (Dijkstra), `wind_est.py` (causal wind schedule from available packets), `calibrate.py` (orientation test, k and burn-duration grid, leave-one-checkpoint-out, baselines). Commands: `python tasks.py train`, `python tasks.py calibrate`.
Gate: 97 tests pass (13 physics sanity incl. a property test; 6 model and calibration; plus the data-layer regressions). Real metrics saved in `reports/models/core_ignition_metrics.json`, `calibration_cal01.json`, `risk_validation.json`. Performance here: single 72-step run 16 ms, 100-member ensemble 3.2 s.
Headline (all held out): ignition model logistic AUC 0.832 [0.823, 0.840] by scenario-grouped CV; calibrated engine on CAL01 held-out checkpoints affected AUC 0.980 and Brier 0.043, expected area within 3% of truth.
Things that did not work or were weaker than hoped: gradient boosting did not beat logistic (it was 0.005 worse); the textbook elliptical physics engine failed (AUC 0.55) until its elongation was calibrated, and the data then chose gain 0.05 (almost no ellipse); static susceptibility is a weak predictor of where CAL01 burned (AUC 0.57); expected burning counts run up to 14% high; the AUC for affected cells is partly just distance (0.94 for distance alone).
Bugs found by tests or checks during this phase, all fixed: (1) per-row unit columns were not detected on pandas 3 string dtype, so the built-in tables were cleaned with whole-column unit guesses (wind all /3.6, thermal all /100, elevation left in feet) and the earlier Phase 1 report was wrong for them; fixed, regression test added, Phase 1 reports regenerated; (2) `elevation_unit` was being mapped to the `unit_id` field; (3) a race in `update_run` let a poller see status done before the report was written (flaky test, now atomic and tested); (4) test thresholds that were my own arithmetic mistakes (ft to m bound, saturated extents).
Not done: no learned neural net (data do not support one); Blackout wind-shift scenario handling is Phase 3; spatial wind field is Phase 3; `make simulate`/`evaluate` come with Phase 4.


### Phase 3: Blackout engine (done, 2026-12-21)
Built (`src/blackout/`): `wind` (online wind estimate with uncertainty, shift detector), `prior` (200-member ensemble from the Phase 2 engine), `obs` (sensor observation model per source, labels from allowed CAL01 checkpoints only), `reliability` (online bias offsets, conflicts, latency), `fusion` (localised ensemble reweighting; cells with no reading nearby keep the prior), `forecast` (marginals and constraint repair), `submission` (writer and validator), `evaluate`, `study` (leave-one-checkpoint-out, ablations, degradation), `shift_study`, `run`. Commands: `python tasks.py blackout-study`, `python tasks.py blackout`.
Gate: 120 tests pass. No-leakage is enforced by one function (`available_packets`) and tested three ways: a structural check, a per-cutoff check of every packet used, and a poisoning test in which every late packet is set to extreme values and the forecast stays bit-identical. All three submission files validate.
Held-out results (CAL01, leave-one-checkpoint-out, sum of the four Brier scores, lower is better): physics-only 0.1921; fused 0.1799; fused plus stacked gradient-boosting correction 0.1751; sensors only 0.3095; persistence 0.4920. Fused AUC: burning 0.942, affected 0.987, new in 3 steps 0.915, new in 6 steps 0.922.
What did not help (all measured): the reliability weighting, online bias correction, conflict and latency handling and quality hint each changed the sum by under 0.001, and dropping bias correction plus its penalty was marginally better (0.1791). The hazard-style wind-shift scenarios in the forecast were slightly worse than none (0.1781 vs 0.1799). A global likelihood term hurt. What did help clearly: online wind tracking (without it 0.2582). At checkpoint 18 fusion is no better than the prior (0.0601 vs 0.0597).
Failure mode: with added Gaussian noise of sd 0.4 on thermal readings, fusion is worse than ignoring the sensors (0.1972 vs 0.1921). Not tuned against. Dropping 75% of packets still beat the prior (0.1846 vs 0.1941); a region blackout gives 0.1802.
Wind shifts: the detector flags CAL01 shifts 3 and 2 steps after onset, BLIND01 1 and 1, BLIND02 1 and 1 (onsets are hindsight estimates; no true wind exists). `reports/blackout/wind_shift_study.json`.
Bugs found: a tuple-unpack count in `wind.py`; three tests of mine that were wrong (the label test forbade a legitimate burnt-out label implied by checkpoint 54, the blackout test never removed any sensors, the unburnable-cell case used a wrong cell id); the validator crashed instead of reporting on duplicate keys.
Caveats: the stacked correction is trained on five checkpoints of ONE scenario, so its evidence is thin; the primary file uses it, and an uncorrected file sits beside it. The shift timing prior comes from CAL01 (in-sample; 0.1773 with it, 0.1781 without). BLIND01 and BLIND02 were not used for any choice. Their accuracy is unknown; `blind_sanity.json` holds consistency checks only.
Not done: Blackout API endpoints for the UI (Phase 5); the assumed submission column layout needs checking against the real specification.


### Phase 4: agents, optimiser and evaluation (done, 2026-12-22)
Built: `agents/core_fleet.py` (adapter so the existing fleet executor runs on the 64x64 engine), `optim/core_planning.py` (S0 none, S1 greedy nearest, S3 threat + Hungarian, S4 predictive containment: candidate plans scored by rolling-horizon ensemble rollouts of the fleet and the fire with common random numbers, replanned every step, wind-shift hedge members), `eval/core_episode|core_suite|core_report` (FIRELINE evaluation), `eval/blackout_ops.py` (Blackout strategies). Commands: `python tasks.py simulate-eval`, `python tasks.py blackout-ops`.
Protocol: scenarios on the real core terrain with wind speed and shift size in the range the dataset shows; ignition, depot, asset-value map and fleet are synthetic assumptions. Evaluation seeds 100-219; nothing was tuned on them (four smoke-test scenarios, seeds 0-3, ran before). Default fleet 7 units. The fire is observed exactly in FIRELINE mode and the planner knows the current wind but not the future wind.
Results, 120 scenarios, mean burned cells (95% bootstrap CI): no response 2976 [2884, 3064]; greedy 1858 [1668, 2051]; threat + Hungarian 1273 [1073, 1484]; predictive 1020 [849, 1191]. Predictive vs greedy -838 [-984, -699], Holm p 1.6e-16, wins/ties/losses 98/17/5; predictive vs Hungarian -254 [-384, -124], p 7e-7, 75/24/21; Hungarian vs greedy -584, 77/16/27. Containment (fire out by step 72): 0, 22, 45, 51 of 120.
Non-wins and weak spots: (1) S3 loses 1.48 units per episode to fire against 0.13 for greedy and 0.17 for S4; (2) in 21 of 120 scenarios S4 is worse than S3 and in 5 worse than greedy; (3) the ablations of S4 (no wind-shift hedge, no firebreaks, no local search, 8 members instead of 20; 40 scenarios) are all within noise of full S4 (Holm p 0.84 to 1.0), so the data do not show that any one of these parts is needed; the gain over S3 comes from scoring whole plans on the ensemble; (4) with a 3-unit fleet S4 still beats greedy (-359) but contains only 3 of 40 fires; (5) the greedy baseline gains nothing from 14 units instead of 7 (identical results in all 40 scenarios) because every unit chases the same nearest cell: a property of the baseline, not a bug; (6) the wind-shift advantage of S4 over S3 shrinks with 2 shifts (-86 vs -303 with none); (7) S4 takes about 0.75 to 1.5 s per decision here, S3 about 35 ms, S1 about 30 ms.
Blackout decision study (CAL01, 5 checkpoints x 20 fleet draws = 100 decisions, one dispatch each, 12-step counterfactual on 50 futures from the true state, hindsight wind): new cells with no response 652.5; raw-sensor greedy -1.6%; estimate greedy -2.2%; predictive on thresholded estimate -2.4%; uncertainty-aware predictive -2.4%; oracle -3.1%. The estimate beats raw sensors (-4.3 cells, p 2e-6), the oracle beats the estimate-based planners (-4.5 vs B3, p 2e-8), and the uncertainty-aware planner is NOT significantly better than greedy-on-estimate (-1.3, p 0.23) or than thresholding (p 0.93). Absolute gains are tiny because one dispatch against a fire of hundreds of new cells per 12 steps changes little. Safety violations: B3 0.64, thresholded 1.61, greedy-on-estimate 1.05, oracle 0.81.
BLIND01/02: `reports/evaluation/blind_plans.json` holds dispatch plans per checkpoint with expected avoided cells under the estimator's own beliefs. These are model expectations, not outcomes.
Bugs found: forecast members sampled burning independently of affected (marginal burning 0.09 instead of 0.3 for p=0.3); caught by a test, fixed with a single-draw monotone coupling (FIRELINE results unaffected because probabilities there are 0 or 1; Blackout decision results were rerun). A first run used 14 workers with default BLAS threads and crawled; fixed with single-thread workers.
Not done: no mypy; reposition is only the move action; the 3D and UI views are Phases 5 and 6.


### Phase 5-6: realtime API and 3D platform (done, 2026-12-22)
Built: `fireline/ops/session.py` (steppable session on the core engine), `fireline/api/core_routes.py` (core meta, sessions, WebSocket `/ws/core/{id}` streaming a binary frame per step: JSON header with units/KPIs/wind plus 4096 state bytes; Blackout checkpoint view with only packets available by the cutoff, truth only for CAL01; evaluation results), web pages `Command` (3D map: play/pause/step/reset/speed, strategy switch, add ignition, set wind, order a unit or a firebreak, per-unit explanation, headless planner challenge, game score), `Blackout` (scenario and checkpoint scrub, probability layers, sensor points, wind estimate with detected shifts, dispatch plans), `Evaluate` (charts and tables read from the saved reports). three.js is bundled locally (no CDN). Commands: `make app` (build and serve), `python scripts/ui_qa_core.py` (browser run).
Gate: 141 tests include the WebSocket session, bad-request rejection, Blackout no-truth-for-blind check and the evaluation endpoint. A real Edge browser run (play, ignite, wind, strategy switch, manual order, CAL01 truth toggle, BLIND checkpoints) produced no console or page errors; screenshots in `reports/ui/`.
Bugs found by looking at the screenshots: terrain triangles had inverted winding so the terrain was invisible (only the base showed); a test that waited for frames that were never sent (hang); chart labels clipped.
Not done: sound effects; the Data page is still the Phase 1 2D page; the five older synthetic-terrain pages are kept under "Legacy"; accessibility was not audited with axe on the new pages; no mobile layout check; the mapping wizard UI; 60 fps was not measured (software-rendered WebGL in the test browser).

### Upload-driven workflow (done, 2026-12-22)
The Data page (`/data`) now does the whole path in the browser: upload (CSV, TSV, JSON, GeoJSON, Excel, zipped shapefile, GeoTIFF, NetCDF, ZIP; progress bar), check the detected role and edit the column mapping, clean with logged steps, then use the result: an uploaded **terrain** becomes the map of a Command session (`/command?terrain=<run>`, `src/fireline/ops/custom_env.py`), and uploaded **thermal + weather packets** feed the Blackout estimator (`/blackout?custom=1`, `src/blackout/custom.py`) with a user-supplied ignition cell and cutoff step.
Rules kept: packets with available_step after the cutoff are dropped before cleaning (tested by poisoning the late packets of an uploaded file: forecast unchanged); the same uploaded CAL01 packets reproduce the built-in forecast (correlation above 0.9); bad files are rejected with a reason (missing grid layers, no cell_id, ignition outside the grid).
Limits, stated in the UI: the spread model was fitted on the Blackout core data, so on an uploaded terrain it runs but is not validated; Blackout on uploaded packets still uses the core terrain and the observation model fitted on CAL01, so its accuracy on other data is unknown; the planner challenge (headless comparison) is disabled for uploaded terrain; uploaded grids are resampled to 64x64 at 100 m.
Tests: `tests/test_upload_flow.py` (4). Browser run: `python scripts/ui_qa_upload.py <dir>`; screenshots in `reports/ui/`.
