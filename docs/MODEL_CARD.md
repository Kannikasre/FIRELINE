# Model card

## Core ignition model (Phase 2, the model the simulator uses)
- **Task**: per-neighbour ignition probability, P(target cell ignites in the next 10-minute step | one burning neighbour). The same probabilities drive the spread engine, the risk maps and the Blackout prior.
- **Data**: `core_reference/historical_transitions.csv`, 12,120 rows, 120 scenarios; cleaned to 12,000 rows (120 exact duplicates removed); 300 missing moisture values are kept as missing and imputed with the training-fold median inside each fold. Positive rate 19.7%.
- **Features**: fuel_density, moisture, slope_deg (positive = target uphill), wind_toward_target_ms (positive = tailwind), distance_m.
- **Models compared**: base rate; logistic regression; physics form (Rothermel-style rate, p = 1 - exp(-R dt / d), fitted by maximum likelihood); gradient boosting (depth 3, 200 iterations).
- **Validation**: 5-fold GroupKFold by scenario_id (no scenario in both train and test). Out-of-fold predictions pooled. 95% intervals from 300 bootstrap resamples of whole scenarios. F1 threshold chosen on training folds only. Numbers below are all held-out.

| Model | ROC AUC [95% CI] | PR AUC | Brier | Log loss | ECE | F1 | Precision at top 10% |
|---|---|---|---|---|---|---|---|
| Base rate | 0.497 [0.487, 0.509] | 0.196 | 0.158 | 0.496 | 0.000 | 0.329 | 0.192 |
| **Logistic (selected)** | **0.832 [0.823, 0.840]** | 0.576 | 0.116 | 0.371 | 0.007 | 0.560 | 0.675 |
| Physics form | 0.820 [0.810, 0.827] | 0.556 | 0.120 | 0.383 | 0.020 | 0.547 | 0.665 |
| Gradient boosting | 0.827 [0.817, 0.836] | 0.571 | 0.117 | 0.375 | 0.005 | 0.553 | 0.664 |

- **Selection rule** (fixed before looking): keep gradient boosting only if the lower bound of its paired AUC gain over logistic exceeds 0.01. Observed gain -0.005 [-0.008, -0.003], so logistic is kept; boosting is slightly *worse*. Logistic beats the physics form by 0.013 AUC [0.009, 0.016].
- **Coefficients per natural unit** (logit): fuel_density +3.12, moisture -5.17, slope_deg +0.046 per degree, wind_toward_target +0.123 per m/s, distance -0.0089 per m. All signs are physical.
- **Importance** (held-out AUC drop when a feature is shuffled): fuel 0.096, wind 0.095, slope 0.083, moisture 0.059, distance 0.004. Gradient boosting gives the same ordering, which supports the physics reading.
- **Robustness**: with one input replaced by its training median, logistic AUC falls to 0.78-0.79 (fuel, slope or wind missing), 0.80 (moisture) and 0.83 (distance). Moisture can be NaN natively.
- **Calibration**: ECE 0.007 for logistic (reliability bins in the metrics file). No post-hoc calibration was needed.
- **Limits**: AUC 0.83 means a lot of unexplained variation in single-cell ignition; the training data are synthetic; the model sees one burning neighbour at a time and combines neighbours by independence; it was trained on a wind-toward range of about -12 to 12 m/s, slopes to about 30 degrees, and inputs outside are clipped.
- Files: `models/core_logistic.json` (coefficients), `models/core_physics.json`, `models/core_hgb.pkl` (final fits on all data; the table above is out-of-fold, not in-sample), `reports/models/core_ignition_metrics.json`. Reproduce: `python tasks.py train`.

## Spread engine on CAL01 (held-out checkpoints)
See `docs/METHODOLOGY.md`, section "Core simulator", for the calibration protocol. Held-out means: affected AUC 0.980, Brier 0.043; burning AUC 0.921, Brier 0.051.

---

## Supplementary models from the earlier build (not used by the grid simulator)
Three models were trained on the real data the team supplied. None of them is connected to the synthetic simulator, optimiser or Forecast page: the simulator runs on generated terrain, these models describe US and Canadian records. All numbers are in `reports/models/*.json` and shown on the Model page. Seed 20261221.

## A. Vulnerability: P(final size ≥ 100 acres | an ignition occurs)
- Data: FPA-FOD 1992 to 2015 (`DATASET_CARD.md`). Split by year: train 1992 to 2009 (1,430,228 fires), validation 2010 to 2012, test 2013 to 2015 (207,024 fires, 5,144 large). Test scored once.
- Inputs: latitude, longitude, day of year, cause, owner, state. No weather, terrain or fuel (not in the dataset).
- Model: histogram gradient boosting (scikit-learn), hyper-parameters picked on validation log loss from 3 settings (the chosen one ran its full 400-iteration cap, so it may be slightly under-trained), then isotonic calibration fitted on the validation years.
- Test results (95% bootstrap CI): ROC AUC 0.781 [0.775, 0.787]; PR AUC 0.120 [0.113, 0.126] against a base rate of 0.025; Brier skill 0.028; ECE 0.015.
- Baselines: state × month rate AUC 0.706 [0.698, 0.712]; constant rate 0.5.
- Calibration: over-predicts in the top bins (predicted 0.146, observed 0.094) because large fires were rarer in 2013 to 2015 (2.5%) than in training (2.8%). This is a time shift the model cannot see.
- Importance (AUC drop when shuffled): state 0.138, longitude 0.056, cause 0.042, latitude 0.033, day of year 0.026, owner 0.020. This shows what the model uses, not a cause.
- Use: a coarse prior on which ignitions are likely to grow. Not suitable for operational decisions: AUC 0.78 and PR AUC 0.12 are modest, and the inputs ignore the weather that mostly decides fire growth.

## B. Ignition occurrence: P(at least one recorded fire in a 1° cell in a week)
- Same year split. Universe: cells with at least 5 training-period fires (conditional on historically active cells); 1,025,856 training cell-weeks, 170,976 test.
- Inputs: cell latitude, longitude, week of year.
- Test: ROC AUC 0.864 [0.862, 0.866], PR AUC 0.726 [0.723, 0.730], Brier skill 0.351, log loss 0.409.
- Baseline cell × week climatology (unsmoothed): AUC 0.853 [0.851, 0.855], log loss 0.490. The gain over climatology is small; without weather the model learns seasonality and geography only. The climatology baseline is not smoothed, so its log-loss gap exaggerates the model's advantage; the AUC gap is the fairer comparison.

## C. Satellite tile classifier (wildfire vs no wildfire): NOT evidence of fire detection
- Data: 42,850 tiles (`DATASET_CARD.md`); small CNN from scratch on 64 × 64 tiles (resized from 96 because of CPU time), 8 epochs, best epoch by validation AUC.
- Given split test (6,300 tiles): CNN accuracy 97.8%, ROC AUC 0.9975.
- **Control:** a model that sees only the longitude and latitude from the file name gets accuracy 99.95%, AUC 0.9996 on the same test set. In the longitude band where both classes occur it gets 99.9%, against 97.8% for the CNN. On a tile-grouped split (whole 0.5° cells held out) location-only reaches AUC 1.000 and the CNN 0.9988.
- Reading: the labels follow location. The tile set cannot show that a network recognises fire, and the CNN is not worth deploying. Fixing this needs negative tiles sampled from the same places and dates as the positives, and knowledge of whether positive tiles show flames, smoke or burn scars (not stated in the supplied data).

## What was not done
No spread-rate model, no model using weather or terrain, no link from these models to the simulator, and no calibration of `config/fuels.yaml` (FPA-FOD has no fire progression). Hyper-parameter search was small. Reproduce with `make data train`.
