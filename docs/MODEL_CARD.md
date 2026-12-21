# Model card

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
