# Risk and vulnerability definitions

Implemented in `src/fireline/ml/risk.py`; validation output in `reports/models/risk_validation.json`.

**Per-neighbour ignition probability** p(n -> c | w): probability that cell c ignites within one 10-minute step because neighbour n burns, under weather w. It comes from the selected model (logistic regression on `historical_transitions.csv`) using features of the target cell and the edge: fuel density, moisture, slope toward the target, wind component toward the target, distance (100 or 141.42 m).

**Static susceptibility S(c)** (a property of the terrain, not of any fire):

S(c) = mean over w in W of [ 1 - prod over 8 neighbours n of (1 - p(n -> c | w)) ],   S(c) = 0 on unburnable cells,

with W = 16 compass bearings (every 22.5 deg) x wind speeds {4, 8, 12} m/s, plus calm. So S is the chance that c ignites in the next step if all its neighbours burn, averaged over wind. Because all eight neighbours are assumed burning, S is high everywhere on fuel (median about 0.8 here); only its ranking is meaningful.

**Dynamic burn probability B_h(c)** (depends on the ignition and the weather): the share of ensemble members in which c is affected within h steps of the ignition, using the calibrated spread engine and the wind estimated from the packets available at the time.

**Vulnerable regions**: S (or B_h) smoothed with a Gaussian (sigma 2 cells), top 10% of cells, connected clusters of at least 12 cells, ranked by mean value. A cell is 1 ha, so cells = hectares.

## How well does it work? (CAL01 outcome: cells affected by step 66; 75% of burnable cells)
| Map | ROC AUC | Note |
|---|---|---|
| Distance to the ignition only (no model) | 0.891 | geometry baseline |
| Static susceptibility S | **0.573** | weak: it ignores where the fire starts, and nearly everything burns by step 66 |
| Dynamic B_66, 100 members | 0.961 | in-sample for the two parameters (k, burn duration) fitted on CAL01 |

So the static map is a weak predictor of where *this* fire went and should be read as "where a fire would find it easy to spread", not as a forecast. The forecast is the dynamic map.
