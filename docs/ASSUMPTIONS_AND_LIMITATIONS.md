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
