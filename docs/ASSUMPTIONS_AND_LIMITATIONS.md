# Assumptions and limitations (running list)

- All results so far use SYNTHETIC terrain and scenarios. Fuel parameters and unit parameters are assumptions, not calibrated and not field-validated.
- The CA is an exponential-waiting-time model. Its front is faster than the deterministic travel time with no wind, and saturates at one cell per 10-minute step; see docs/METHODOLOGY.md.
- Weather in tests is constant or scripted. Real hourly weather exists only as a 3-day sample so far.
- Non-fuel cells are treated as water for ground movement. Real roads, bare ground and built-up areas are not separated.
- Firebreaks are lines of single suppressed cells chosen by smoothed hazard. They are not true chokepoint placements and an 8-connected diagonal line can leak.
- Suppression is permanent. No spotting, crown fire or smoke effects.
- Units are simulated. There is no validation against real dispatch operations.
- No learned (ML) risk model exists yet, so the ML-versus-physics ablation cannot be reported.
- Evaluation results (reports/EVALUATION.md) are synthetic, one stochastic replicate per scenario, and heavy-tailed: a handful of large fires dominate the means. Adaptability to changing weather is not demonstrated (n = 20 per condition, no paired tests).
- Results depend on the assumed helicopter performance; without it S3 and S4 burn about ten times more area.
- The S4 decision-time budget (2 s) is met for typical fires and exceeded for large ones.

## UI (Phase 6)
- Not built: map pan/zoom, brush-select of a region, drag-to-reassign a unit, planned-routes layer, data missingness heatmap and before/after panels, compact tablet layout, ESLint/Prettier, `make offline-check`.
- The Model page shows ROC/PR AUC, calibration and permutation importance for the real-data models. There is no SHAP and no ROC or PR curve plot, only the numbers and a reliability curve.
- Colour-vision-deficiency simulation was not run on the fire palette; only luminance and pattern redundancy were designed in.
- Two timing tests (`test_episode_time_budget`, `test_s4_decision_time_budget`) can fail when the machine is heavily loaded.
- All UI results are on SYNTHETIC data with uncalibrated parameters.

## Real-data models (Phase 1 and 3)
- FPA-FOD has no weather, terrain, fuel or spread progression; the models are close to climatology and are not linked to the simulator.
- Ignition occurrence is conditional on 1° cells with at least 5 training-period fires.
- Hyper-parameter search covered 3 settings; some runs hit the 400-iteration cap.
- Tile classifier: labels follow location (location-only model beats the CNN); tiles resized to 64 px for CPU time; image provenance and what positives show are unknown.
- FPA-FOD reporting practice varies by agency and year; not adjusted.


## Added in Phase 2 (core simulator and models)
- Everything is calibrated on ONE labelled scenario (CAL01, five checkpoints). Two parameters were fitted (k, burn duration); the orientation convention was selected by score. The held-out numbers are leave-one-checkpoint-out within CAL01, not performance on BLIND01 or BLIND02, which cannot be scored here. The blind scenarios have different wind histories, which CAL01 cannot test.
- AUC for "affected" is high partly because cells near the ignition are affected; a distance-only ranking already scores 0.94. The model's clearer gain is on "burning now" (0.92 vs 0.66) and at late checkpoints.
- The first-principles elliptical physics engine with the textbook shape does not fit this synthetic data (AUC 0.55: it grows a needle). Its fitted version selects an almost circular fire (gain 0.05), so the shape correction is effectively switched off by the data. The learned engine is the one in use.
- Burn duration (6 steps) is one value for all cells; the data only say burning ends within 12 steps. The component-form physics fit cannot separate head-wind speed from direction (the training data give only the along-edge component).
- Static susceptibility is a weak predictor of where CAL01 actually burned (AUC 0.57); see docs/RISK_DEFINITION.md.
- Wind is a single value per step for the whole grid in Phase 2 (no spatial field yet).
- Fuel type (grass, shrub, forest) does not change spread beyond fuel_density, because the transition data has no cover class. Rock is treated as unburnable.
- The distance-based and static-risk statements come from one scenario and may not hold elsewhere.


## Added in Phase 3 (Blackout engine)
- Held-out evidence is five checkpoints of one scenario (CAL01). Gains over the physics-only prior are small (sum of Brier 0.1921 to 0.1799, 0.1751 with the stacked correction). Differences below about 0.002 should not be read as real.
- Most of the gain over persistence and sensors-only comes from tracking the wind online, not from the sensors. Without wind tracking the sum of Brier is 0.2582.
- Sensors mostly detect active fire (burning about 0.77, burnt-out 0.29, unaffected 0.19). They say little about burnt-out versus unaffected cells.
- Reliability machinery (bias, conflict, latency) did not improve scores on CAL01. It is kept because it is measured, off-by-default toggles exist, and DRONE_B's bias is detected (+0.173 estimated vs about +0.15), but no benefit is claimed.
- Fusion is worse than the prior if thermal noise is much larger than in the data (sd 0.4).
- The wind-shift timing prior is read from CAL01 and is in-sample for CAL01; BLIND scenarios have shifts at different steps.
- The submission column layout is assumed (`scenario_id, cutoff_step, cell_id, p_burning_now, p_affected_now, p_new_affected_3, p_new_affected_6`).
- No truth exists for BLIND01 or BLIND02. Nothing in `blind_sanity.json` measures accuracy.


## Added in Phase 4 (agents, optimiser, evaluation)
- Ignition cells, depot, asset-value map (three Gaussian bumps), fleet composition, unit speeds, tank sizes and cooldowns are assumptions, not field data. The value map is stylised.
- Suppression model: a treated cell cannot ignite and a burning treated cell is put out. This is a simple stand-in for water drops and fire lines, not a validated fire-suppression model.
- FIRELINE evaluation assumes the fire state is observed exactly and instantly, and that the planner's forecast uses the true engine and parameters. The planner is not tested against model error here; the Blackout study is the only place information is imperfect.
- "Containment" means no burning cells before step 72. With the default 7-unit fleet most fires are not contained by any strategy.
- The Blackout decision study is a model-based counterfactual on one realised fire (CAL01): one dispatch per decision, 12 steps, hindsight wind, burning cells assumed ignited 2 steps ago and burnt-out cells 12 steps ago. It cannot show real-world benefit.
- Differences between the uncertainty-aware planner and the simpler estimate-based planners are not statistically distinguishable in that study.
- Common random numbers: every strategy faces the same random draws for the real fire; once strategies act differently the fires diverge, so pairing reduces but does not remove noise.
