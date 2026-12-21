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
