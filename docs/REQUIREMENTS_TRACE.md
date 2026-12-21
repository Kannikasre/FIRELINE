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
