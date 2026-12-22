"""Canonical fields, roles, units, valid ranges and sentinel values.

One table drives detection, profiling and cleaning, so a rule is defined once.
"""
from __future__ import annotations

from dataclasses import dataclass, field

SENTINELS_NUM = (-999.0, -9999.0, -99999.0, 9999.0, 99999.0)
SENTINEL_STR = {"", "nan", "none", "null", "na", "n/a", "#n/a", "-", "--", "?", "missing", "nodata", "no data"}


@dataclass(frozen=True)
class Field:
    name: str
    role_hint: str            # which role this field mostly belongs to
    unit: str | None          # canonical unit
    lo: float | None = None   # valid range in canonical unit
    hi: float | None = None
    synonyms: tuple[str, ...] = ()   # regex fragments matched against lower-case column names
    kind: str = "num"         # num | cat | id | time
    # {alias unit: multiplier to canonical, or "offset" tuples handled in units.py}
    units: tuple[str, ...] = ()


FIELDS: dict[str, Field] = {f.name: f for f in [
    Field("cell_id", "grid", None, kind="id", synonyms=("cell", "cellid", "cell_id", "grid_id")),
    Field("x_m", "grid", "m", 0, None, synonyms=(r"^x(_m)?$", "easting", r"^col(umn)?_m$", "x_coord")),
    Field("y_m", "grid", "m", 0, None, synonyms=(r"^y(_m)?$", "northing", "y_coord")),
    Field("lat", "grid", "deg", -90, 90, synonyms=("^lat", "latitude")),
    Field("lon", "grid", "deg", -180, 180, synonyms=("^lon", "^lng", "longitude")),
    Field("elevation", "terrain", "m", -500, 9000, synonyms=("elev", r"^alt($|_)", "altitude", "dem", "height")),
    Field("fuel_density", "terrain", "frac", 0, 1, synonyms=("fuel_dens", "fuel_load", "vegetation_density", "ndvi", "biomass")),
    Field("fuel_moisture", "terrain", "frac", 0, 1.5, synonyms=("moisture", "fmc", "dead_fuel", "soil_moist")),
    Field("land_cover", "terrain", None, kind="cat", synonyms=("land_?cover", "landuse", "land_use", "fuel_type", "vegetation_type", "lulc")),
    Field("station_id", "weather", None, kind="id", synonyms=("station", "sensor_id", "site")),
    Field("wind_speed", "weather", "m/s", 0, 70, synonyms=("wind_?speed", "wspd", r"^ws$", "windspd"), units=("m/s", "km/h", "mph", "kn")),
    Field("wind_from_deg", "weather", "deg", 0, 360, synonyms=("wind_?(from|dir)", "wdir", "wind_?direction", r"^wd$", "bearing")),
    Field("temp_c", "weather", "C", -60, 60, synonyms=("temp", "airtemp", "temperature", "t2m"), units=("C", "F", "K")),
    Field("humidity_pct", "weather", "%", 0, 100, synonyms=("humid", r"^rh", "relative_hum")),
    Field("event_step", "time", "step", 0, None, kind="time", synonyms=("event_step", "step", "timestep", "t_step")),
    Field("available_step", "time", "step", 0, None, kind="time", synonyms=("available", "arrival", "received")),
    Field("hour", "time", "h", 0, 24, kind="time", synonyms=(r"^hour", r"^hr$")),
    Field("timestamp", "time", None, kind="time", synonyms=("timestamp", "datetime", "date_time", r"^time$", "date")),
    Field("source_id", "thermal", None, kind="id", synonyms=("source", "sensor_type", "platform", "instrument")),
    Field("thermal_value", "thermal", "frac", 0, 1, synonyms=("thermal", "brightness", "frp", "fire_?frac", "heat", "intensity", "reading"), units=("fraction", "pct")),
    Field("quality_hint", "thermal", "frac", 0, 1, synonyms=("quality", "confidence", "conf")),
    Field("packet_id", "thermal", None, kind="id", synonyms=("packet", "record_id", "obs_id")),
    Field("scenario_id", "any", None, kind="id", synonyms=("scenario", "run_id", "episode")),
    Field("slope_deg", "transitions", "deg", -90, 90, synonyms=("slope",)),
    Field("wind_toward_target_ms", "transitions", "m/s", -70, 70, synonyms=("wind_toward", "wind_along")),
    Field("distance_m", "transitions", "m", 0, 1000, synonyms=("^distance", "dist_m")),
    Field("ignited_next_step", "transitions", None, 0, 1, synonyms=("ignited", "label", "target", "burned")),
    Field("unit_id", "resources", None, kind="id", synonyms=("unit", "crew", "engine")),
    Field("start_cell", "resources", None, kind="id", synonyms=("start_cell", "start", "depot")),
    Field("speed_m_per_min", "resources", "m/min", 0, 1000, synonyms=("speed",)),
    Field("capacity_cells", "resources", "cells", 0, 1000, synonyms=("capacity",)),
    Field("cooldown_min", "resources", "min", 0, 10000, synonyms=("cooldown",)),
    Field("burning_now", "truth", None, 0, 1, synonyms=("burning",)),
    Field("affected_now", "truth", None, 0, 1, synonyms=("affected_now", "burned_now")),
    Field("new_affected_3", "truth", None, 0, 1, synonyms=("new_affected_3",)),
    Field("new_affected_6", "truth", None, 0, 1, synonyms=("new_affected_6",)),
    Field("burnable", "truth", None, 0, 1, synonyms=("burnable",)),
]}

# Each role = (required fields, optional fields). Detection scores a role by how many required fields map.
ROLES: dict[str, dict[str, list[str]]] = {
    "terrain": {"req": ["elevation", "fuel_density", "land_cover"], "opt": ["cell_id", "x_m", "y_m", "fuel_moisture", "lat", "lon"]},
    "weather": {"req": ["wind_speed", "wind_from_deg"], "opt": ["station_id", "x_m", "y_m", "temp_c", "humidity_pct", "event_step", "available_step", "hour", "timestamp", "scenario_id", "packet_id"]},
    "thermal": {"req": ["thermal_value", "source_id"], "opt": ["cell_id", "event_step", "available_step", "quality_hint", "packet_id", "scenario_id", "x_m", "y_m", "lat", "lon"]},
    "transitions": {"req": ["ignited_next_step", "distance_m"], "opt": ["fuel_density", "fuel_moisture", "slope_deg", "wind_toward_target_ms", "scenario_id"]},
    "resources": {"req": ["unit_id", "speed_m_per_min", "capacity_cells"], "opt": ["start_cell", "cooldown_min"]},
    "truth": {"req": ["affected_now", "cell_id"], "opt": ["burning_now", "new_affected_3", "new_affected_6", "burnable", "scenario_id"]},
}

# Terrain header aliases used when only `moisture` is present etc. are matched by synonyms above.
LAND_COVER_CLASSES = ("forest", "grass", "shrub", "rock")


@dataclass
class Mapping:
    """User-confirmed mapping from file columns to canonical fields, plus unit declarations."""
    role: str
    columns: dict[str, str] = field(default_factory=dict)   # file column -> canonical name
    units: dict[str, str] = field(default_factory=dict)     # canonical name -> unit of the file column
    unit_columns: dict[str, str] = field(default_factory=dict)  # canonical name -> file column holding a per-row unit
