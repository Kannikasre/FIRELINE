# Requirements trace (final, Phase 7)

Status: **Done** = built and tested; **Synthetic** = built, but evidence is on synthetic data only; **Partly met** = built on real data with the gaps stated; **Not met** = not built.

| Requirement | Evidence | Status |
|---|---|---|
| C1 64x64, 100 m, 10 min | `config/sim.yaml`, `tests/test_constants.py`, `scripts/audit.py` | Done |
| C2 own collected dataset used | team-supplied FPA-FOD and satellite tiles are processed and used for the models; the simulator itself still uses no real terrain, fuel or weather (DEM, land cover, weather not collected) | Partly met |
| C3 offline operation | `scripts/offline_check.py` (episode and API with sockets blocked); web bundle has no external URLs; fonts self-hosted | Done |
| C5 identical initial conditions, baseline vs optimised | `tests/test_agents.py` fairness tests; common random numbers in `ca.py` | Done |
| 1 Data preprocessing and integration | `src/fireline/data/fpa_fod.py`, `scripts/build_fpa_dataset.py`, `scripts/prep_images.py`, `reports/data_quality.json`, `reports/image_quality.json`, `tests/test_models.py`. No integration of terrain, fuel and weather with fire records (not collected) | Partly met |
| 2 Predictive intelligence (ignition, spread, vulnerability models) | ignition-occurrence and vulnerability models on real FPA-FOD records, held-out years (`MODEL_CARD.md`, Model page); AUC 0.864 and 0.781, modest gains over baselines. No learned spread model. Not linked to the simulator. Tile classifier is not valid evidence (location confound) | Partly met |
| 3 Physics-based simulation | `src/fireline/sim`, `tests/test_sim_physics.py` (20 tests), `docs/METHODOLOGY.md` (CA vs Dijkstra measured, differences stated) | Synthetic, uncalibrated |
| 4 Multi-agent coordination | `src/fireline/agents`, `tests/test_agents.py` | Done (simulated units) |
| 5 Resource optimisation | `src/fireline/optim` (S1 to S4), `reports/EVALUATION.md` | Synthetic |
| 6 Interactive visualisation | `web/`, `docs/screenshots/`, `reports/axe.json` (0 violations), `docs/USER_GUIDE.md` | Done, minus items in `ASSUMPTIONS_AND_LIMITATIONS.md` |
| 7 Performance evaluation | `reports/results.json`, `EVALUATION.md`, `scripts/run_evaluation.py` | Synthetic |
| Eval: burned area, containment time, resource use, travel | EVALUATION.md section 1 | Synthetic |
| Eval: adaptability | EVALUATION.md section 5 | Not demonstrated |
| Eval: decision-time budget (2 s) | EVALUATION.md; 9 of 120 S4p decisions over 2 s on large fires | Not fully met |
| Real-fire validation / calibration of the simulator | FPA-FOD has no spread progression, so nothing to calibrate against | Not met |

## Blackout and dynamic-platform brief (2026-12-21 skeleton; "Done" only when proven)
| Requirement | Evidence | Status |
|---|---|---|
| Grid 64x64, 100 m, 10 min, asserted once | config/sim.yaml, tests/test_constants.py, tests/test_blackout_data.py | Done |
| Data inventory and dictionary | docs/DATA.md, scripts/inventory_blackout.py | Done |
| Preprocessing of core and packet data (4.1) | src/fireline/data/, reports/data_quality_blackout.md, tests/test_data_pipeline.py | Partly done: cleaning, units, sentinels, duplicates, imputation flags, grid layers and terrain features done; angle convention, dead-fuel moisture from weather, neighbourhood stats and time-zone alignment not done |
| Physics simulator on core data, calibration, sanity tests (4.2) | src/fireline/sim/{engine,core_env,arrival_ref,calibrate,wind_est}.py, tests/test_sim_core.py, reports/models/calibration_cal01.json | Done for the core simulator, with the limits in ASSUMPTIONS_AND_LIMITATIONS.md. Elliptical shape correction implemented but the data select almost no ellipse |
| Predictive models on core_reference (4.3) | src/fireline/ml/{ignition_models,train_core,risk}.py, docs/MODEL_CARD.md, docs/RISK_DEFINITION.md, reports/models/core_ignition_metrics.json | Partly done: ignition model validated; vulnerability map defined and validated (weak); no SHAP (permutation importance used); no neural net by design |
| Blackout state estimation, no-leakage function and test (4.4) | src/blackout/*, tests/test_blackout.py (availability structure, per-cutoff packet check, poisoning test), reports/blackout/loco_cal01.json, wind_shift_study.json, blind_sanity.json | Done, with limits: held-out evidence is leave-one-checkpoint-out on CAL01 only; the BLIND scenarios have no truth, so their accuracy is unknown |
| Agents and optimiser, 100-scenario comparison (4.5) | src/fireline/{agents/core_fleet,optim/core_planning,eval/core_episode,eval/core_suite,eval/core_report,eval/blackout_ops}.py, tests/test_ops.py, reports/evaluation/{fireline_core,blackout_ops}.json, blind_plans.json | Done: 120 FIRELINE scenarios, paired bootstrap, Wilcoxon (Holm), W/T/L, ablations, fleet sensitivity; Blackout strategies B0-B4 scored by model-based counterfactual on CAL01 (not measured outcomes); blind scenarios have plans and expectations only. Units U1-U6 are the 4 unit types of config/fleet.yaml (7 units by default); the wet-line/refill/hold actions are in the executor, 'reposition' is the move action
| FastAPI + WebSocket + SQLite backend (5) | earlier FastAPI app lacks WebSocket, upload, SQLite | Not started |
| Data page with upload and cleaning builder (6) | API only: upload, detect, mapping, profile, pipeline jobs, environment, checkpoint view (tests/test_data_pipeline.py) | Backend done, UI not started |
| 3D tactical diorama UI and game layer (7, 8) | earlier 2D UI only | Not started |
| Submission files and validator | submission/{calibration_predictions,blackout_predictions,blackout_predictions_uncorrected}.csv, src/blackout/submission.py, tests/test_blackout.py | Done against an ASSUMED column layout (the brief's exact format was not in the data); validator rejects 10 defect kinds |
