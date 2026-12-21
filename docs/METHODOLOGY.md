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
