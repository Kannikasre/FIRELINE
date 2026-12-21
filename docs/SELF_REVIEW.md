# Self-review

Written after running `make audit` (`reports/audit.json`). The audit is mechanical; this file is the judgement part.

## What is solid
- Constants, determinism (fixed seeds, common random numbers) and baseline/optimised fairness are tested.
- The evaluation is paired, uses 100 held-out scenarios, names its main method in advance and reports non-wins.
- The UI never shows unbuilt features as buttons; empty states say what is missing.
- Core simulation and UI run offline (checked with sockets blocked).

## What is weak or missing (read before relying on any number)
1. **The simulator side is still synthetic.** The simulator, optimiser, evaluation, Operate, Forecast and Compare pages use generated terrain and uncalibrated parameters. The real data (FPA-FOD, tiles) has no terrain, fuel, weather or spread progression, so it could not feed or calibrate them. The ML models are not connected to the simulator.
2. **The models are modest.** Vulnerability AUC 0.781 and ignition-occurrence AUC 0.864 on held-out years, only a little better than simple baselines, because no weather is available. The vulnerability model over-predicts in the top bins on the test years (a time shift).
2b. **The tile classifier proves nothing about fire.** A longitude/latitude-only model beats the CNN (99.95% vs 97.8% accuracy). The image labels follow location; the supplied splits are random over the same places. I report this on the Model page rather than the CNN's headline accuracy.
3. **Headline result is conditional on assumptions.** S4p vs S1 is -73.3 ha [-111.1, -40.2], but it depends on an assumed helicopter: without it S3p rises from 7.5 to 66.2 ha. Unit parameters are assumptions.
4. **The lookahead planner (S4) does not beat the simpler S3** (-4.6 ha, p 0.52). The extra complexity is unproven.
5. **Heavy tail.** The worst 5 scenarios make up about 75% of S3/S4 burned area; medians are 7 ha.
6. **Adaptability is not demonstrated.**
7. **The CA is not a converged solver of the Dijkstra model**; the measured differences are in METHODOLOGY.md. It caps spread at one cell per step.
8. **Decision-time budget** exceeded in 9 of 120 S4p decisions on large fires. Two timing tests are load-sensitive.
9. **UI gaps**: no pan/zoom, brush select, drag-to-reassign, tablet layout; colour-vision simulation not run; Compare and the dark themes were not visually re-reviewed twice as the spec asked. No ESLint/Prettier.
10. **Not a git repository**, so there is no commit lineage.
11. Machine is Windows 16 GB, not the Apple Silicon laptop in the brief; timings are not comparable.

## Recommended next steps
Collect DEM, land cover and weather (ERA5) for the FPA-FOD locations and add them as features; obtain tile negatives sampled from the same places and dates as the positives; calibrate fuel parameters against fires with progression data (FIRMS, MCD64A1); then feed the risk model to the optimiser and rerun the evaluation.
