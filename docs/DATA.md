# Data inventory and dictionary

Produced by `python scripts/inventory_blackout.py` (full JSON: `reports/inventory/blackout.json`). Every count below comes from that run on 2026-12-21. Tests that pin the structural facts: `tests/test_blackout_data.py`.

## What is in `wildfire datasets/`

| Item | Size | Role |
|---|---|---|
| `PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip` | 1.2 MB | **Core data** for FIRELINE and THE BLACKOUT. Extracted to `data/raw/blackout/` (git-ignored). |
| `FPA_FOD_20170508.sqlite` | 796 MB | Supplementary. US Forest Service fire occurrence records, table `Fires`, 1,880,465 rows, 1992 to 2015. Real data, but point records only: no terrain grid, no spread. Used by the earlier ignition and vulnerability models. |
| `train/`, `valid/`, `test/` | about 40,000 JPEG | Supplementary. Wildfire / no-wildfire images (path names carry lon,lat). Not usable by the grid simulator. |
| `archive.zip` | 28 MB | A 740-entry image set with `_annotations.csv` (bounding boxes, 640 px). Same kind of data as the folders above. |

Decision: the Blackout zip is the primary dataset (it contains `core_reference/`, which the brief names as core). The sqlite and image files stay supplementary and are not claimed as inputs to the grid simulator. **The brief's core-dataset requirement is met by `core_reference/`.**

## Blackout files

| File | Rows | Key columns | Notes |
|---|---|---|---|
| `scenario_catalog.csv` | 3 | scenario_id, split, initial_step, last_truth_step, initial_ignition_cell | CAL01 (calibration), BLIND01, BLIND02 (blind). All start step 0 at C2015, end step 72. |
| `checkpoints.csv` | 15 | scenario_id, cutoff_step, cutoff_minute, forecast_horizon_steps_1/2 | Cutoffs 18, 30, 42, 54, 66; horizons 3 and 6 steps. |
| `sensor_sources.csv` | 4 | source_id, sensor_type, thermal_units, description | DRONE_A, DRONE_B (mobile IR), SAT_A (remote IR), GROUND_A (fixed heat nodes). |
| `thermal_packets.csv` | 60,533 | packet_id, source_id, cell_id, event_step, available_step, thermal_value, thermal_unit, quality_hint | See issues. About 20,000 rows per scenario. |
| `weather_packets.csv` | 4,087 | packet_id, station_id, event_step, available_step, x_m, y_m, wind_speed, speed_unit, wind_from_deg, temp_c, humidity_pct | 64 stations on an 8 x 8 lattice (350 m to 5950 m). |
| `calibration_truth.csv` | 20,480 | scenario_id (CAL01 only), cutoff_step, cell_id, burning_now, affected_now, new_affected_3, new_affected_6, burnable | 5 checkpoints x 4,096 cells. |
| `core_reference/terrain.csv` | 4,186 | cell_id, x_m, y_m, elevation, elevation_unit, fuel_density, fuel_moisture, land_cover | 4,096 unique cells. |
| `core_reference/weather.csv` | 1,571 | station_id, hour, x_m, y_m, wind_speed, speed_unit, wind_from_deg, temp_c, humidity_pct | Hourly reference weather, 64 stations, hours 0 to 23. Wind from 41 to 147 deg only, so it is a different regime from the packet streams. |
| `core_reference/historical_transitions.csv` | 12,120 | scenario_id (0 to 119), fuel_density, moisture, slope_deg, wind_toward_target_ms, distance_m, ignited_next_step | 19.69 % positive. distance_m is 100 or 141.42 (the 8 neighbours). |
| `core_reference/resources.csv` | 6 | unit_id, start_cell, speed_m_per_min, capacity_cells, cooldown_min | U1 to U6. Speed 60 to 100, capacity 6 to 14, cooldown 25 to 50. |

Conventions: `cell_id = "C" + 4 digits = row * 64 + col`, row from `y_m / 100`, col from `x_m / 100` (tested; C2015 is row 31, col 31, x = y = 3100 m). Time: step = 10 min; `event_step` is measurement time, `available_step` is arrival time.

## Verified issues (counts from code)

| File | Issue | Count |
|---|---|---|
| thermal_packets | Duplicate packet_id (exact duplicate rows, no conflicting copies) | 1,354 |
| thermal_packets | Mixed units: fraction 31,655 rows, pct 26,901 (plus nulls counted below) | 2 units |
| thermal_packets | thermal_value null | 1,977 |
| thermal_packets | Sentinel -999 | 2,102 |
| thermal_packets | Other negatives (not -999) | 364 |
| thermal_packets | fraction > 1 / pct > 100 | 349 / 353 |
| thermal_packets | Latency (available - event) | 0 to 12 steps, none negative |
| weather_packets | Exact duplicate rows | 171 |
| weather_packets | Nulls: speed 189, direction 166, temp 202, humidity 164 | |
| weather_packets | Sentinel -999: speed 54, direction 58, temp 59, humidity 63 | |
| weather_packets | wind_from_deg outside 0..360 (max 721, negatives); wind_speed max 342; humidity max 145 | present |
| weather_packets | Mixed m/s and km/h | 2 units |
| terrain | Duplicate rows | 90 |
| terrain | elevation_unit ft (values up to 7,657) | 180 rows incl. duplicates |
| terrain | fuel_density -999 | 71 |
| terrain | fuel_moisture null | 134 |
| terrain | land_cover rock (unburnable) | **206 cells** (the brief said 205; terrain and truth agree on 206) |
| historical_transitions | Duplicate rows | 120 |
| historical_transitions | moisture null | 303 |
| core weather | Duplicate rows 35; wind_speed null 75; mixed units | |

Wind direction regimes in the packet streams (median valid `wind_from_deg` over event steps 0-20, 21-40, 41-72): CAL01 73, 191, 35; BLIND01 77, 228, 153; BLIND02 77, 317, 174. All three shift twice, to different directions, so a model fitted on CAL01 wind cannot be reused on the blind scenarios.

CAL01 truth totals (cells): burning 94, 209, 338, 404, 398 and affected 170, 569, 1,211, 2,060, 2,920 at steps 18, 30, 42, 54, 66.

## Not yet verified (to be done when the relevant phase runs)
- Whether `wind_from_deg` is compass (0 = north, clockwise) and what the packets' orientation implies for the spread direction: to be tested against CAL01 truth in Phase 2/3, not assumed.
- Quality and meaning of `quality_hint` (the brief says it is unreliable): to be measured against CAL01 truth.
- The supplementary sqlite and images have not been re-profiled in this session; their figures in earlier docs (`DATASET_CARD.md`) were produced by the earlier build.
