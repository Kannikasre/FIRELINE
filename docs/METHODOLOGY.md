# Methodology

## Fire simulator (src/fireline/sim/)

**Rate of spread.** For a burning cell with fuel class f and dead-fuel moisture m:

R(theta) = R0(f) * (1 + phi) * eta(m / m_ext(f)) * (1 - e) / (1 - e cos(theta))

- phi = |V|, where V is the vector sum of a wind term, `wind_a * (adj(f) * U10)^wind_b` along the wind direction (toward = from + 180), and a slope term, `slope_k * tan(slope)^slope_p` along the upslope direction. This is Rothermel's vector combination, in SI units.
- eta is Rothermel's moisture damping, exactly 0 at the moisture of extinction.
- e is the eccentricity of the fire ellipse from the length-to-breadth ratio (Anderson 1983, capped at 8) computed from the effective wind speed recovered from phi. theta is the angle between the spread direction and the head direction (Alexander ellipse, ignition at a focus).
- The 8 neighbour directions use distances of 100 m (cardinal) and 141.42 m (diagonal) exactly. Rates use the fuel and moisture of the burning (source) cell.
- Dead-fuel moisture relaxes toward the Simard (1968) equilibrium moisture with a 60-minute time lag, and toward 0.35 under rain of at least 0.3 mm/h.

**Discretisation.** Each step (10 min) a burning cell contributes hazard `R * dt / d` to each neighbour. A cell ignites with probability `1 - exp(-sum of hazards)`, which is the exact combination of the pairwise probabilities `1 - exp(-R dt / d)`. A uniform random array is drawn every step whether or not it is needed, so runs with different interventions share one random stream (common random numbers). Cells burn for a fuel-dependent residence time, then become BURNT. Suppressed cells never ignite.

**Parameters are not calibrated.** `config/fuels.yaml` values are order-of-magnitude assumptions, each marked `calibrated: false`. No result in this repository yet depends on real fires.

## Measured behaviour of the CA against the Dijkstra reference

`fireline.sim.arrival` computes the deterministic minimum travel time with edge time `d / R`. The brief expects the CA mean arrival time to converge to it. It does not, and cannot, for two reasons that were measured (flat shrub, 40-60 seeds, fixed weather and moisture, no burn-out):

1. With exponentially distributed waiting times the earliest of many random paths arrives earlier than the deterministic path time. With no wind, the CA mean arrival is about 0.35 of the Dijkstra time, with spatial correlation 0.996. At 4 m/s wind the ratio along the downwind axis is 0.7 to 0.9.
2. A 10-minute step on a 100 m cell caps a cardinal front at 10 m/min. When `R dt / d` is near 1 the CA lags the reference: at 8 m/s wind the axis ratio is 1.25 to 1.5.

The tests therefore assert what holds: an upper bound with no wind, spatial agreement, axis ratio between 0.6 and 1.0 at 4 m/s, and saturation at high rates. Calibration must treat R0 as an effective parameter of this CA, not as a physical rate in m/min.

## Agents and optimisation (src/fireline/agents/, src/fireline/optim/)

**Units** (config/fleet.yaml): crew, engine, dozer, helicopter. Each has speed (cost units per 10-minute step), slope limit, tank, cells per action, action range, cooldown, refill time and a safety buffer. All values are assumptions, not field data.

**Movement.** Dijkstra over the 8-neighbour grid with edge cost `distance * (1 + 2 * |slope|)`. Ground units and dozers cannot enter non-fuel cells (treated as water) or edges steeper than their limit. Nobody enters a burning cell or its buffer. Helicopters ignore terrain. A unit moves along its path until its per-step budget is spent.

**Actions.** Attack suppresses up to `capacity` burning cells in range and spends `water_per_cell` each. A dozer suppresses up to `capacity` unburnt cells from its assigned firebreak list. After acting a unit cannot act for `cooldown` steps. An empty tank sends the unit to the depot, where it refills for `refill` steps. Suppressed cells stay suppressed for the whole episode. A unit standing on a cell that starts burning is suspended and counted as a safety violation. Units also attack burning cells in range when idle, under every strategy.

**Strategies.**
- S0 no response (no fleet). S1 each unit goes to the nearest burning cell (baseline). S2 each unit goes to a random cell and stays.
- S3: front cells are grouped, and each group is scored by its threat, the sum over burning cells of (ignition hazard x value x burn probability) into unburnt neighbours. Units are matched to hotspots with the Hungarian algorithm on travel time plus remaining cooldown minus a threat bonus. Dozers cut the 12 highest smoothed-hazard cells 2 to 4 cells from the flames.
- S4: five candidate plans (S3 with three threat weights, S3 focused on the top front group, and S1) are each rolled forward K=6 times for 6 steps on cloned simulation and fleet. The same seeds are used for every candidate. The cheapest plan by the objective in config/objective.yaml is kept, then each attacker is tried on the top hotspot of other front groups and kept if paired rollouts say it is better. Only the first step is executed, then everything is replanned.

**Explanations.** Every assignment carries a reason, an ETA and rejected alternatives.

**Risk.** `RiskModel.predict(env, sim, t)` has two implementations so far: uniform, and physics (burn probability from K no-response rollouts). No learned risk model exists yet.


## Core simulator (Phase 2, 64x64, 100 m cells, 10-minute steps)
**State.** Per ensemble member, the ignition step of every cell (-1 = never). Burning at step t means ignition <= t < ignition + burn_steps and not extinguished; affected means ignition <= t. Unburnable (rock, 206 cells) never ignites. Random numbers for step t come from `default_rng([seed, t])`, so strategies that differ only in suppression share random numbers.

**Spread.** For every direction of the 8 neighbours, a per-edge probability p comes from the ignition model (features of the target cell, slope between the two cells' elevations over the exact 100 m or 141.4 m distance, wind component along the edge). A cell ignites with probability 1 - prod over burning neighbours (1 - p). The hazard multiplier k rescales p to 1 - (1 - p)^k (k = 1 reproduces the training step).

**Physics-form engine.** R = R0 fuel^a (1 - m/mx) [(1 + kw U) (1 - e)/(1 - e cos psi) + ks tan(slope)], p = 1 - exp(-R dt / d), with the Anderson length-to-breadth ratio (mid-flame wind = 0.4 x 10 m wind) scaled by a calibrated gain. R0, a, mx, kw, ks are fitted on the transitions by maximum likelihood (the component-form fit; `kw` there is for the along-edge wind component, and is reused as the head-wind coefficient here, which is an approximation).

**Minimum-travel-time reference.** Dijkstra with edge weight 1/p (mean waiting time). The automaton's mean arrival is expected to be earlier than this (the minimum of random times is below the minimum of means). Test: rank correlation above 0.95 and median ratio between 0.4 and 1.05.

**Wind.** `wind_est.wind_schedule(scenario, cutoff)` keeps only packets with available_step <= cutoff, cleans them, and takes the median speed and circular-mean direction over stations in a 3-step window, carrying forward through gaps. Phase 3 replaces it with a spatial estimator with shift detection.

**Orientation (checked, not assumed).** Four hypotheses (wind direction is the bearing the wind blows from or toward; row index grows north or south) were scored on CAL01 by Brier score. Compass "from" with rows increasing northward scored 0.130, against 0.175, 0.264 and 0.297 for the others; it is the one used.

**Calibration.** Free parameters: k and burn_steps, grid of 7 x 5 values, objective = Brier(affected) + Brier(burning) over burnable cells, 40 members. Leave-one-checkpoint-out: parameters are chosen on four checkpoints and scored on the fifth with 100 fresh-seeded members. The same parameters were chosen in every fold (k = 0.85, burn_steps = 6), so the reported held-out numbers are not luck of one split; the final parameters fitted on all five are the same. Every forecast for checkpoint c uses only packets available by c.

| Held-out mean over 5 checkpoints | affected AUC | affected Brier | burning AUC | burning Brier |
|---|---|---|---|---|
| Learned engine with estimated wind (main) | 0.980 | 0.043 | 0.921 | 0.051 |
| Same, wind speed set to zero | 0.922 | 0.091 | 0.772 | 0.069 |
| Physics form, component version | 0.965 | 0.072 | 0.853 | 0.065 |
| Physics form, elliptical, calibrated (k, gain) | 0.963 | 0.064 | 0.866 | 0.062 |
| Gradient-boosting engine | 0.976 | 0.051 | 0.904 | 0.056 |
| Physics form, elliptical, textbook gain (uncalibrated) | 0.552 | 0.346 | 0.502 | 0.073 |
| Ranking by distance to the ignition only | 0.940 | - | 0.664 | - |

Expected affected area at the five checkpoints: 165, 565, 1190, 2053, 2904 cells against truth 170, 569, 1211, 2060, 2920 (within 3%). Expected burning cells run up to 14% high (233 vs 209 at step 30, 461 vs 404 at step 54).


## Blackout state estimation (Phase 3)
1. **Availability.** For a checkpoint c, `available_packets` returns only packets with `available_step <= c`. Every reader (thermal, weather, wind) filters before cleaning.
2. **Wind.** A robust per-step circular mean of the available station readings, with an uncertainty that shrinks with the number of readings and grows while the last value is carried forward. A shift is flagged when the direction moves more than 45 degrees.
3. **Prior.** 200 simulator runs from the Phase 2 engine with jittered wind, spread rate scale and burn duration, started from the known ignition, using the estimated wind to c and its last value after.
4. **Observation model.** Per-source histograms of reading given state (unaffected, burning, burnt-out), learned from CAL01 truth at allowed checkpoints only; a burnt-out label needs a 12-step margin.
5. **Fusion.** For each cell, each member's weight is a softmax of tau times the distance-weighted sum of log-likelihoods of nearby readings (Gaussian kernel). Cells with no reading nearby keep uniform weights, which gives the prior.
6. **Constraints.** After fusion: affected never decreases, burning <= affected, new in 3 <= new in 6 <= 1 - affected, unburnable cells are zero.
7. **Stacked correction.** A small gradient-boosting model refines the four probabilities from the fused and prior values, coverage radius and effective sample size, then constraints are re-applied. Trained on all CAL01 checkpoints for the blind scenarios; evaluated leave-one-checkpoint-out.
Fusion settings (kernel length, tau, minimum effective sample size) were chosen inside each fold; every fold chose tau 2.5 and minimum ESS 50.


## Agents and optimisation (Phase 4)
Units (config/fleet.yaml) move over a terrain graph (slope limits, rock impassable, safety buffer from burning cells), act with capacity, cooldown and tank/refill, and are lost if their cell ignites. S1 sends every unit to its nearest burning cell. S3 ranks front hotspots by the value they endanger (sum over burning cells of next-step ignition probability times open value) and assigns attackers by the Hungarian algorithm; dozers build breaks 2-4 cells ahead of the top fronts. S4 builds five candidate S3/S1 plans, simulates each with the fleet model and a 20-member forecast ensemble (16 members under the current wind, 2+2 under a 130-degree shift after 2 steps) for 6 steps with the same random numbers for every candidate, scores expected value burned, active cells, water, travel and lost units (config/objective.yaml), applies a short local search that retargets single attackers, executes the best plan for one step and replans. In Blackout mode the same planners get the estimator's probabilities: ensemble members are sampled from them with a monotone coupling, units avoid cells with burning probability at least 0.10, and the thresholded variants use 0.5.
