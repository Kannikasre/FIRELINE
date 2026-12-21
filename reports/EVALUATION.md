# Evaluation

**Data: SYNTHETIC terrain and scenarios. Fuel and unit parameters are uncalibrated assumptions.** Nothing here was run on real fires; the dataset has not been collected yet.

## Design

- Main set: 100 held-out scenarios (seeds 1000-1099), random fleets of 3 to 8 units, 1 to 3 ignitions, wind 4-12 m/s, RH 10-30 %, 96 steps (16 h). Seeds 1-12 were used while developing strategies and are excluded.
- Every strategy runs on the same terrain, ignitions, weather and random stream (common random numbers); differences are paired by scenario.
- Main method (named before running): S4 predictive MPC with physics risk. Baseline: S1 greedy nearest.
- Containment time is censored at the 960-minute horizon when a fire is not contained; "contained" includes fires that burn out by themselves.
- No learned (ML) risk model exists yet, so the risk ablation compares physics risk with no risk only.
- Lineagehttps://youtu.be/YwANe-1W8iU?si=SIUehJchGxtUsRZG: none (not a git repository); config sha256 `70df7100b03a84cc`; Python 3.14.5, numpy 2.4.6, scipy 1.18.1; Windows-11-10.0.26300-SP0, 16 CPUs; wall time 1536.5 s.

## 1. Main results (mean [95% bootstrap CI] over scenarios)

| Strategy | Burned ha | Median / worst ha | Contained | Contain min | Peak active cells | Actions | Water | Travel km (per unit) | Utilisation | Lost units | Value protected | Decision ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S0 no response | 585.4 [509.5, 663.5] | 522 / 1791 | 17% | 890 | 93.6 | 0.0 | 0 | 0.0 (0.0) | 0% | 0.00 | 0 | 0 |
| S1 greedy nearest (baseline) | 131.4 [85.7, 185.0] | 11 / 1249 | 86% | 312 | 24.0 | 17.0 | 45 | 17.5 (4.2) | 90% | 0.00 | 662 | 39 |
| S2 static random | 395.8 [320.3, 476.9] | 322 / 1661 | 37% | 698 | 64.4 | 3.6 | 16 | 12.2 (2.7) | 36% | 0.15 | 269 | 36 |
| S3 threat+Hungarian, no risk | 60.4 [25.2, 106.6] | 7 / 1313 | 94% | 162 | 13.2 | 7.3 | 27 | 7.4 (2.0) | 55% | 0.04 | 777 | 51 |
| S3 threat+Hungarian, physics risk | 62.7 [26.0, 110.3] | 7 / 1313 | 95% | 160 | 14.0 | 6.7 | 26 | 7.2 (2.0) | 55% | 0.04 | 771 | 409 |
| S4 predictive MPC, no risk | 69.6 [32.7, 117.9] | 7 / 1295 | 92% | 172 | 14.9 | 7.0 | 26 | 7.4 (2.0) | 53% | 0.05 | 761 | 1344 |
| S4 predictive MPC, physics risk (main method) | 58.1 [23.5, 103.0] | 7 / 1218 | 94% | 150 | 13.3 | 6.2 | 23 | 6.5 (1.7) | 52% | 0.02 | 776 | 1270 |
| S3 physics risk, no firebreaks | 73.1 [31.3, 126.4] | 7 / 1426 | 93% | 166 | 16.1 | 5.8 | 26 | 6.3 (1.7) | 39% | 0.03 | 750 | 364 |
| S4 physics risk, no firebreaks | 64.3 [27.6, 112.8] | 7 / 1356 | 94% | 154 | 14.4 | 5.0 | 24 | 5.5 (1.5) | 37% | 0.02 | 762 | 1243 |

Value protected = value in cells burned under S0 minus value burned under the strategy (value map: 1 per cell plus synthetic settlement peaks).

![distribution](figures/burned_distribution.png)

## 2. Paired differences versus baseline S1 (negative = better than S1)

| Strategy | KPI | Mean diff [95% CI] | Wilcoxon p | Holm p (burned ha) | Rank-biserial r | Cohen dz | W/T/L |
|---|---|---|---|---|---|---|---|
| S0 | burned_ha | +453.9 [+394.8, +515.7] | 1.22e-17 | 9.74e-17 | +1.00 | +1.47 | 0/3/97 |
| S0 | containment_min | +578.2 [+507.1, +646.6] | 1.15e-15 | - | +1.00 | +1.59 | 0/15/85 |
| S0 | water_used | -45.2 [-56.8, -34.8] | 3.72e-18 | - | -1.00 | -0.81 | 100/0/0 |
| S0 | travel_m | -17487.2 [-21361.8, -14010.3] | 3.9e-18 | - | -1.00 | -0.92 | 100/0/0 |
| S2 | burned_ha | +264.4 [+214.8, +315.0] | 1.04e-15 | 7.26e-15 | +0.98 | +1.03 | 4/12/84 |
| S2 | containment_min | +386.0 [+312.9, +459.6] | 1.73e-13 | - | +0.95 | +1.01 | 6/20/74 |
| S2 | water_used | -29.5 [-40.0, -20.1] | 2.02e-09 | - | -0.73 | -0.58 | 73/11/16 |
| S2 | travel_m | -5319.9 [-8726.2, -2203.3] | 0.302 | - | -0.12 | -0.32 | 43/0/57 |
| S3 | burned_ha | -71.0 [-109.7, -37.1] | 1.33e-08 | 6.64e-08 | -0.79 | -0.37 | 61/31/8 |
| S3 | containment_min | -149.3 [-203.7, -97.8] | 1.09e-09 | - | -0.86 | -0.55 | 58/33/9 |
| S3 | water_used | -18.0 [-27.5, -9.3] | 3.29e-05 | - | -0.56 | -0.39 | 52/27/21 |
| S3 | travel_m | -10068.4 [-13577.6, -7002.0] | 1.96e-13 | - | -0.85 | -0.61 | 91/0/9 |
| S3p | burned_ha | -68.7 [-108.2, -34.1] | 4.53e-08 | 1.36e-07 | -0.75 | -0.35 | 61/30/9 |
| S3p | containment_min | -151.5 [-206.6, -99.1] | 3.03e-09 | - | -0.83 | -0.55 | 58/32/10 |
| S3p | water_used | -18.9 [-28.8, -10.1] | 4.94e-05 | - | -0.55 | -0.40 | 51/28/21 |
| S3p | travel_m | -10243.0 [-13753.8, -7048.3] | 2.42e-14 | - | -0.88 | -0.60 | 93/0/7 |
| S4 | burned_ha | -61.8 [-100.5, -27.6] | 2.73e-07 | 5.46e-07 | -0.73 | -0.32 | 57/34/9 |
| S4 | containment_min | -140.1 [-196.0, -86.7] | 4.4e-08 | - | -0.79 | -0.50 | 53/36/11 |
| S4 | water_used | -19.6 [-29.3, -10.8] | 9.6e-05 | - | -0.54 | -0.42 | 47/32/21 |
| S4 | travel_m | -10121.6 [-13704.0, -6961.6] | 7.75e-13 | - | -0.83 | -0.59 | 91/0/9 |
| S4p | burned_ha | -73.3 [-111.1, -40.2] | 3e-09 | 1.8e-08 | -0.83 | -0.40 | 59/33/8 |
| S4p | containment_min | -161.5 [-214.1, -111.3] | 1.57e-10 | - | -0.91 | -0.62 | 56/35/9 |
| S4p | water_used | -21.8 [-31.1, -13.4] | 9.5e-08 | - | -0.74 | -0.48 | 52/31/17 |
| S4p | travel_m | -10980.4 [-14457.3, -7934.7] | 1.3e-15 | - | -0.92 | -0.65 | 93/0/7 |
| S3p_nb | burned_ha | -58.3 [-98.3, -22.9] | 5.9e-07 | 5.9e-07 | -0.69 | -0.30 | 60/30/10 |
| S3p_nb | containment_min | -145.8 [-200.4, -94.3] | 5.59e-09 | - | -0.82 | -0.53 | 56/34/10 |
| S3p_nb | water_used | -18.7 [-28.5, -9.8] | 4.38e-05 | - | -0.55 | -0.39 | 51/28/21 |
| S3p_nb | travel_m | -11183.8 [-14704.0, -8016.0] | 1.13e-15 | - | -0.92 | -0.65 | 96/0/4 |
| S4p_nb | burned_ha | -67.1 [-105.8, -33.5] | 1.47e-08 | 6.64e-08 | -0.79 | -0.36 | 59/32/9 |
| S4p_nb | containment_min | -158.0 [-210.4, -108.4] | 2.99e-10 | - | -0.90 | -0.61 | 56/35/9 |
| S4p_nb | water_used | -21.4 [-30.8, -13.0] | 2.84e-07 | - | -0.70 | -0.47 | 53/29/18 |
| S4p_nb | travel_m | -11944.0 [-15454.0, -8876.0] | 3.86e-17 | - | -0.97 | -0.71 | 97/0/3 |

![paired](figures/paired_vs_baseline.png)

## 3. Method and ablation comparisons (burned ha; first strategy minus second)

| Question | Comparison | Mean diff [95% CI] | Wilcoxon p | W/T/L |
|---|---|---|---|---|
| Does lookahead (S4) beat no lookahead (S3)? | S4p - S3p | -4.58 [-13.25, +2.37] | 0.517 | 19/65/16 |
| Does physics risk help S3? | S3p - S3 | +2.32 [-1.37, +7.39] | 0.984 | 15/70/15 |
| Does physics risk help S4? | S4p - S4 | -11.47 [-33.66, +2.90] | 0.0638 | 18/69/13 |
| Do firebreaks help S4? | S4p_nb - S4p | +6.17 [-2.37, +19.35] | 0.383 | 3/92/5 |
| Do firebreaks help S3? | S3p_nb - S3p | +10.41 [+1.20, +24.98] | 0.0156 | 0/93/7 |

## 4. Scenarios where the main method is not better

**S4+risk burned more than S1 in 8 of 100 scenarios.**
Largest gaps: seed 1073: 1197 ha vs 799 ha; seed 1065: 1218 ha vs 1199 ha; seed 1064: 1014 ha vs 1001 ha; seed 1094: 17 ha vs 7 ha; seed 1006: 13 ha vs 11 ha.

**S4+risk burned more than S3p in 16 of 100 scenarios.**
Largest gaps: seed 1024: 263 ha vs 93 ha; seed 1096: 71 ha vs 51 ha; seed 1025: 35 ha vs 20 ha; seed 1069: 26 ha vs 13 ha; seed 1060: 539 ha vs 527 ha.

## 5. Adaptability to changing conditions

Each scripted event is applied to the same 20 scenarios as the unchanged base. Mean burned ha (containment rate); change from base in brackets.

| Condition | S0 | S1 baseline | S3+risk | S4+risk |
|---|---|---|---|---|
| base | 565.8 (15%) | 159.8 (80%) | 31.9 (95%) | 9.6 (100%) |
| wind_shift | 596.5 (10%) [+30.7] | 90.7 (85%) [-69.1] | 13.6 (100%) [-18.2] | 9.2 (100%) [-0.4] |
| wind_ramp | 412.4 (30%) [-153.3] | 100.0 (95%) [-59.7] | 18.2 (100%) [-13.6] | 11.2 (100%) [+1.6] |
| moisture_drop | 719.2 (5%) [+153.5] | 188.2 (80%) [+28.5] | 43.2 (95%) [+11.4] | 11.3 (100%) [+1.8] |
| gust | 549.9 (15%) [-15.9] | 135.1 (90%) [-24.7] | 15.1 (100%) [-16.8] | 8.8 (100%) [-0.7] |
| fewer_units | 565.8 (15%) [+0.0] | 204.3 (80%) [+44.6] | 117.0 (85%) [+85.1] | 68.0 (90%) [+58.5] |

![adaptability](figures/adaptability.png)

## 6. Sensitivity (20 scenarios; mean burned ha, containment min)

| Setting | S1 | S3+risk | S4+risk |
|---|---|---|---|
| reference (5 units) | 117.6, 246 | 7.5, 76 | 8.2, 73 |
| no helicopter (4 units) | 169.4, 388 | 66.2, 204 | 78.2, 210 |
| 7 units | 96.3, 241 | 7.5, 76 | 8.9, 80 |
| 9 units | 97.4, 236 | 5.6, 53 | 5.8, 52 |
| speed x0.5 | 142.0, 334 | 25.7, 146 | 26.4, 160 |
| speed x2 | 111.7, 236 | 4.3, 40 | 4.5, 43 |
| capacity x0.5 | 117.8, 249 | 8.8, 84 | 7.8, 74 |
| capacity x2 | 116.3, 242 | 7.5, 76 | 8.2, 73 |
| cooldown +2 steps | 116.8, 250 | 9.0, 96 | 8.1, 84 |
| weights: water x10 | - | - | 7.6, 68 |
| weights: travel x10 | - | - | 8.2, 76 |
| weights: active_cell x0.3 | - | - | 8.7, 77 |
| weights: active_cell x3 | - | - | 8.2, 73 |

The `weights:` rows change the S4 objective only (config/objective.yaml); other strategies do not use it.

![sensitivity](figures/sensitivity.png)

## 7. Interpretation (written after reading the tables above)

**Supported by this evaluation**
- Coordinated response beats the baseline. S4+risk burns 73.3 ha less than S1 on average (95% CI -111.1 to -40.2; Holm-adjusted p = 1.8e-8; 59 wins, 33 ties, 8 losses), contains 161.5 minutes sooner, uses 21.8 fewer water units and travels 11.0 km less in total. The S3 variants give similar gains (-68.7 to -71.0 ha), and S4 without risk gives -61.8 ha.
- The mean is dominated by a few large fires. The five worst scenarios account for 75% (S3+risk) and 77% (S4+risk) of their total burned area, against 38% for S1. Medians are 7 ha for S3 and S4 and 11 ha for S1, so the typical-case gain is much smaller than the mean gain. S4+risk burned more than 200 ha in 6 scenarios, S1 in 19. In five of those six, none of S1, S3+risk or S4+risk burned less than 500 ha, so the fleet could not contain them within 16 hours.
- Unit loss to fire is rare for S3 and S4 (0.02 to 0.05 units per scenario) and common for random static placement (0.15).

**Not supported, or weak**
- **Lookahead (S4) is not shown to beat S3.** S4+risk minus S3+risk is -4.6 ha (CI -13.3 to +2.4, p = 0.52; 19 wins, 65 ties, 16 losses). S4+risk burned more than S3+risk in 16 scenarios, the largest being seed 1024 (263 ha against 93 ha). S4 costs about three times as much decision time. The claim that predictive control improves on threat-ranked matching does not hold on this data.
- **Physics risk** made no difference to S3 (+2.3 ha, p = 0.98) and a borderline, non-significant difference to S4 (-11.5 ha, CI -33.7 to +2.9, p = 0.064). A learned risk model has not been tested because none exists.
- **Firebreaks**: without them S3 burns 10.4 ha more (CI +1.2 to +25.0, uncorrected p = 0.016; they helped in 7 scenarios and never hurt). For S4 the difference is +6.2 ha (CI -2.4 to +19.4). With five ablation tests and no correction, the S3 result is suggestive only.
- **Adaptability is not demonstrated.** Each condition has 20 scenarios and no paired test. Changes from base (for example S3+risk -18.2 ha under a wind shift, S0 -153 ha under a wind ramp) are within the scenario-to-scenario noise, because a changed weather script makes the stochastic runs diverge. The S0 decrease under stronger wind is physically unexplained; a possible cause is a narrower, faster-burning fire at the one-cell-per-step speed cap, which has not been verified. The one clear effect is fewer units: S3+risk burns 117.0 ha and S4+risk 68.0 ha against 204.3 ha for S1.
- **The results depend on assumed unit performance.** With the reference fleet the helicopter (12 cells per step, range 5, 9 cells per drop, all assumptions) contains most fires in about 75 minutes. Removing it raises mean burned area from 7.5 to 66.2 ha (S3+risk) and from 8.2 to 78.2 ha (S4+risk). Adding units or doubling capacity left S3+risk results identical to the reference fleet; halving speed raised them to 25.7 ha.

**Performance budget (decision under 2 s)**
- In the full run (14 processes sharing the machine) mean decision time was 409 ms for S3+risk and 1270 ms for S4+risk, with a worst single decision of 19.2 s. Contention inflated these.
- Re-timed on an otherwise idle machine over 4 scenarios (120 decisions), S4+risk had median 604 ms, 95th percentile 2558 ms and maximum 3881 ms. 9 of 120 decisions exceeded 2 s, all in the one large-fire scenario (seed 1024). The budget is met for typical fires and not for large ones.

**Limits of this evaluation**
- Synthetic terrain and scenarios; uncalibrated fuels; assumed unit parameters. Nothing here predicts real fire outcomes.
- One stochastic replicate per scenario. Holm correction is applied only to the eight burned-area tests against S1; other p-values are uncorrected.
- Scenario parameters were fixed before running and the held-out seeds were not used for design, but the strategies were developed on the same synthetic generator.


Files: `results.json`, `results.csv` (one row per episode), `episodes_raw.json`, `figures/`, `summary.png`.