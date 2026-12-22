"""Validation studies on CAL01 (the only labelled scenario): leave-one-checkpoint-out, baselines, ablations, degradation, wind shifts.

Protocol. For each held-out checkpoint h:
  * the observation model is refitted using ONLY the truth of the other four checkpoints (obs.label_readings(allowed=...));
  * fusion settings are chosen from a small grid by Brier score on the other four checkpoints;
  * the held-out checkpoint is then scored once with those choices.
The physics prior's rate multiplier and burn duration come from Phase 2, where all five leave-one-out folds chose the same values.
Nothing here reads BLIND01 or BLIND02.
"""
from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy import sparse  # noqa: F401
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from fireline.core.config import ROOT
from fireline.data.availability import available_packets
from fireline.sim.core_env import load_core_env
from fireline.sim.wind_est import _raw_weather, clean_weather_frame

from . import obs
from . import submission as S
from .evaluate import TARGETS, score_all, truth_frame
from .forecast import enforce, marginals
from .fusion import FusionConfig, coverage_radius, localised_weights, prepare_readings
from .pipeline import fit_obs_model, get_prior
from .prior import PriorConfig
from .reliability import RelConfig

OUT = ROOT / "reports" / "blackout"
CPS = S.CHECKPOINTS
GRID = [(1.0, 1.0, 20.0), (1.5, 1.5, 50.0), (1.5, 2.5, 50.0), (1.0, 2.5, 50.0), (2.0, 1.5, 50.0), (1.5, 1.0, 20.0)]


def total_brier(res: dict) -> float:
    return float(sum(v["brier"] for v in res["mean"].values()))


class Runner:
    """Caches priors and prepared readings so parameter sweeps only redo the (cheap) weighting step."""

    def __init__(self, scenario: str = "CAL01", prior_cfg: PriorConfig | None = None, tag: str = "",
                 thermal_fn=None, weather_fn=None) -> None:
        self.scenario, self.pcfg, self.tag = scenario, prior_cfg or PriorConfig(), tag
        self.thermal_fn, self.weather_fn = thermal_fn, weather_fn
        self._prior: dict = {}
        self._prep: dict = {}

    def prior(self, c: int):
        if c not in self._prior:
            wx = self.weather_fn(c) if self.weather_fn else None
            self._prior[c] = get_prior(self.scenario, c, self.pcfg, self.tag, wx)
        return self._prior[c]

    def readings(self, c: int) -> pd.DataFrame:
        return self.thermal_fn(c) if self.thermal_fn else obs.available_thermal(self.scenario, c)

    def prepared(self, c: int, model: obs.ObsModel, rel: RelConfig, model_key: str):
        k = (c, model_key, json.dumps(dataclasses.asdict(rel), sort_keys=True))
        if k not in self._prep:
            _est, ens = self.prior(c)
            self._prep[k] = prepare_readings(self.readings(c), ens, model, rel)
        return self._prep[k]

    def predict(self, model: obs.ObsModel, cfg: FusionConfig, model_key: str = "all", fusion: bool = True) -> pd.DataFrame:
        frames, prev = [], None
        for c in CPS:
            _est, ens = self.prior(c)
            if fusion:
                rd, _ = self.prepared(c, model, cfg.rel, model_key)
                w, _ = localised_weights(ens, rd, model, cfg)
                m = enforce(marginals(ens, w), prev)
            else:
                m = enforce(marginals(ens), prev)
            prev = m["affected"]
            frames.append(S.frame(self.scenario, c, m["burning"], m["affected"], m["new3"], m["new6"]))
        return pd.concat(frames, ignore_index=True)


def cfg_from(g: tuple, base: FusionConfig | None = None) -> FusionConfig:
    return replace(base or FusionConfig(), length=g[0], tau=g[1], min_ess=g[2])


def loco(runner: Runner, base: FusionConfig, truth: pd.DataFrame, log=print) -> dict:
    """Held-out predictions for every checkpoint with per-fold observation model and per-fold fusion settings."""
    models = {h: fit_obs_model([c for c in CPS if c != h], base.rel, base.prior) for h in CPS}
    sweeps = {}
    for h in CPS:
        for g in GRID:
            sweeps[(h, g)] = runner.predict(models[h], cfg_from(g, base), model_key=f"loco{h}")
        log(f"  loco fold {h} swept")
    _rows, chosen, frames = {}, {}, []
    for h in CPS:
        others = [c for c in CPS if c != h]
        def score_g(g, others=others, h=h):
            df = sweeps[(h, g)]
            return total_brier(score_all(df[df.cutoff_step.isin(others)], truth))
        g_star = min(GRID, key=score_g)
        chosen[h] = {"length": g_star[0], "tau": g_star[1], "min_ess": g_star[2]}
        frames.append(sweeps[(h, g_star)].query("cutoff_step == @h"))
    pred = pd.concat(frames, ignore_index=True)
    return {"pred": pred, "chosen": chosen, "models": models, "score": score_all(pred, truth)}


def report_row(res: dict) -> dict:
    return {"mean": res["mean"], "per_checkpoint": {c: {t: {k: v[k] for k in ("brier", "auc", "pr_auc", "log_loss")} for t, v in d.items()} for c, d in res["per_checkpoint"].items()}}


# ------------------------------------------------------------------ baselines that use sensors but no physics
def sensor_features(runner: Runner, c: int, model: obs.ObsModel) -> pd.DataFrame:
    """Per-cell hot-spot summaries from readings only (bias-corrected with the same online offsets)."""
    _est, _ens = runner.prior(c)
    rd, _ = runner.prepared(c, model, RelConfig(), "all")
    cells = np.indices((64, 64)).reshape(2, -1).T.astype(float)
    from scipy.spatial import cKDTree
    out = {}
    hot = rd.value.to_numpy() > 0.55
    recent = (rd.event_step.to_numpy() > c - 4)
    tr = cKDTree(cells)
    for name, m in (("hot_recent", hot & recent), ("hot_ever", hot), ("n_recent", recent), ("n_all", np.ones(len(rd), bool))):
        sub = rd[m]
        cnt = np.zeros(4096)
        if len(sub):
            for idx_list in tr.query_ball_point(np.c_[sub.row, sub.col].astype(float), 2.5):
                cnt[idx_list] += 1
        out[name] = cnt
    d = np.full(4096, 30.0)
    sub = rd[hot & recent]
    if len(sub):
        d, _ = cKDTree(np.c_[sub.row, sub.col].astype(float)).query(cells)
    out["dist_hot"] = np.minimum(d, 30.0)
    f = pd.DataFrame(out)
    f["frac_recent"] = f.hot_recent / np.maximum(f.n_recent, 1)
    f["frac_ever"] = f.hot_ever / np.maximum(f.n_all, 1)
    return f


def sensors_only(runner: Runner, models: dict, truth: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """'sensors_only': logistic regression on hot-spot features, fitted on the other four checkpoints (leave-one-out).
    'persistence': raw smoothed detection fractions carried forward; new spread = constant base rate of the other checkpoints."""
    feats = {c: sensor_features(runner, c, models[c]) for c in CPS}
    burnable = load_core_env().burnable.ravel()
    tt = {c: truth[truth.cutoff_step == c].sort_values("cell_id") for c in CPS}
    cols = ["frac_recent", "frac_ever", "dist_hot", "n_all"]
    pred_s, pred_p = [], []
    for h in CPS:
        others = [c for c in CPS if c != h]
        P = {}
        for pc, tc in TARGETS.items():
            X = np.vstack([feats[c][cols].to_numpy()[burnable] for c in others])
            y = np.concatenate([tt[c][tc].to_numpy()[burnable] for c in others])
            lr = LogisticRegression(max_iter=2000, C=1.0).fit(X, y)
            p = np.zeros(4096)
            p[burnable] = lr.predict_proba(feats[h][cols].to_numpy()[burnable])[:, 1]
            P[pc] = p
        pred_s.append(S.frame("CAL01", h, *[enforce_one(P[k]) for k in ("p_burning_now", "p_affected_now", "p_new_affected_3", "p_new_affected_6")]))
        base3 = np.mean(np.concatenate([tt[c]["new_affected_3"].to_numpy()[burnable] for c in others]))
        base6 = np.mean(np.concatenate([tt[c]["new_affected_6"].to_numpy()[burnable] for c in others]))
        f = feats[h]
        per = [np.clip(f.frac_recent.to_numpy(), 0.002, 0.998), np.clip(f.frac_ever.to_numpy(), 0.002, 0.998),
               np.full(4096, base3), np.full(4096, base6)]
        pred_p.append(S.frame("CAL01", h, *[enforce_one(x) for x in per]))
    return {"sensors_only": pd.concat(pred_s, ignore_index=True), "persistence": pd.concat(pred_p, ignore_index=True)}


def enforce_one(p: np.ndarray) -> np.ndarray:
    return np.where(load_core_env().burnable.ravel(), np.clip(p, 0.002, 0.998), 0.0)


# ------------------------------------------------------------------ degradation
def degraded(spec: dict, seed: int = 0):
    """Returns (thermal_fn, weather_fn): cutoff -> available, cleaned frames after the degradation is applied to the RAW packets."""
    rng = np.random.default_rng(seed)
    rt = obs._raw_thermal()
    rt = rt[rt.scenario_id == "CAL01"].copy()
    rw = _raw_weather()
    rw = rw[rw.scenario_id == "CAL01"].copy()
    kind, lvl = spec["kind"], spec.get("level", 0)
    if kind == "drop":
        rt = rt[rng.random(len(rt)) >= lvl]
        rw = rw[rng.random(len(rw)) >= lvl]
    elif kind == "region_blackout":
        cell = rt.cell_id.str[1:].astype(int)
        r, c = cell // 64, cell % 64
        rt = rt[~((r >= 18) & (r < 46) & (c >= 18) & (c < 46))]            # the ignition area and its surroundings
    elif kind == "noise":
        v = pd.to_numeric(rt.thermal_value, errors="coerce")
        rt["thermal_value"] = np.where(v > -900, v + rng.normal(0, lvl, len(rt)) * np.where(rt.thermal_unit == "pct", 100, 1), v)
    elif kind == "conflict":
        m = (rt.source_id == "DRONE_A") & (rt.event_step >= 12)
        v = pd.to_numeric(rt.thermal_value, errors="coerce")
        inv = np.where(rt.thermal_unit == "pct", 100 - v, 1 - v)
        rt["thermal_value"] = np.where(m & (v > -900), inv, v)
    elif kind == "latency":
        rt["available_step"] = rt.available_step + int(lvl)
        rw["available_step"] = rw.available_step + int(lvl)

    def thermal_fn(c: int) -> pd.DataFrame:
        return obs.clean_thermal(available_packets(rt, c, "CAL01"))

    def weather_fn(c: int) -> pd.DataFrame | None:
        if kind not in ("drop", "latency"):
            return None
        return clean_weather_frame(available_packets(rw, c, "CAL01"))
    return thermal_fn, weather_fn


def packet_counts(spec: dict, seed: int = 0) -> dict:
    tf, _ = degraded(spec, seed)
    return {c: len(tf(c)) for c in CPS}


STACK_KEYS = list(TARGETS)


def stack_X(fused_c: pd.DataFrame, prior_c: pd.DataFrame, coverage: np.ndarray, ess: np.ndarray) -> np.ndarray:
    f, p = fused_c.sort_values("cell_id"), prior_c.sort_values("cell_id")
    return np.column_stack([f[STACK_KEYS].to_numpy(), p[STACK_KEYS].to_numpy(), coverage.ravel(), ess.ravel()])


def fit_stack(X_by_cp: dict[int, np.ndarray], truth: pd.DataFrame, cps: list[int]) -> dict:
    """One small gradient-boosted classifier per target, trained on burnable cells of the checkpoints in `cps`."""
    burnable = load_core_env().burnable.ravel()
    models = {}
    for pc, tc in TARGETS.items():
        X = np.vstack([X_by_cp[c][burnable] for c in cps])
        y = np.concatenate([truth[truth.cutoff_step == c].sort_values("cell_id")[tc].to_numpy()[burnable] for c in cps])
        models[pc] = HistGradientBoostingClassifier(max_depth=2, max_iter=60, learning_rate=0.05, l2_regularization=5.0, random_state=0).fit(X, y)
    return models


def apply_stack(models: dict, X: np.ndarray) -> dict[str, np.ndarray]:
    burnable = load_core_env().burnable.ravel()
    out = {}
    for pc, gb in models.items():
        q = np.zeros(4096)
        q[burnable] = gb.predict_proba(X[burnable])[:, 1]
        out[pc] = np.where(burnable, np.clip(q, 0.002, 0.998), 0.0).reshape(64, 64)
    return out


def stacked_correction(fused: pd.DataFrame, prior: pd.DataFrame, extra: dict, truth: pd.DataFrame) -> pd.DataFrame:
    """Optional gradient-boosted correction, leave-one-checkpoint-out. Inputs: fused and prior probabilities, coverage, ESS."""
    X = {c: stack_X(fused[fused.cutoff_step == c], prior[prior.cutoff_step == c], extra[c]["coverage"], extra[c]["ess"]) for c in CPS}
    out = []
    for h in CPS:
        q = apply_stack(fit_stack(X, truth, [c for c in CPS if c != h]), X[h])
        out.append(S.frame("CAL01", h, q["p_burning_now"], q["p_affected_now"], q["p_new_affected_3"], q["p_new_affected_6"]))
    return pd.concat(out, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
    truth = truth_frame()
    base = FusionConfig()
    runner = Runner()
    rep: dict = {"protocol": __doc__, "defaults": dataclasses.asdict(base)}

    # ---- 1. headline: held-out fused vs physics-only
    log("LOCO (fused)")
    lo = loco(runner, base, truth, log)
    prior_df = runner.predict(lo["models"][18], base, fusion=False)
    rep["heldout_fused"] = report_row(lo["score"])
    rep["fusion_settings_chosen_per_fold"] = lo["chosen"]
    rep["physics_only"] = report_row(score_all(prior_df, truth))
    lo["pred"].to_csv(OUT / "heldout_predictions_cal01.csv", index=False)

    # ---- 2. baselines that use sensors without physics
    log("sensor baselines")
    base_models = {h: lo["models"][h] for h in CPS}
    sb = sensors_only(runner, base_models, truth)
    rep["baselines"] = {k: report_row(score_all(v, truth)) for k, v in sb.items()}
    rep["baselines"]["physics_only"] = rep["physics_only"]

    # ---- 3. ablations (each switches off one component; observation model refit per fold with the same switch)
    log("ablations")
    chosen = lo["chosen"]
    def heldout_with(cfg_mod, runner_=None, fusion=True):
        r = runner_ or runner
        frames = []
        for h in CPS:
            cfgh = cfg_mod(replace(base, length=chosen[h]["length"], tau=chosen[h]["tau"], min_ess=chosen[h]["min_ess"]))
            mdl = fit_obs_model([c for c in CPS if c != h], cfgh.rel, cfgh.prior)
            df = r.predict(mdl, cfgh, model_key=f"abl{h}-{json.dumps(dataclasses.asdict(cfgh.rel), sort_keys=True)}", fusion=fusion)
            frames.append(df[df.cutoff_step == h])
        return score_all(pd.concat(frames, ignore_index=True), truth)
    def rel_off(**kw):
        return lambda c: replace(c, rel=replace(c.rel, **kw))
    abl = {
        "full_system": lo["score"],
        "no_reliability_weighting (all r=1)": heldout_with(rel_off(use_bias_penalty=False, use_conflict=False, use_latency=False, use_quality=False, use_spread=False)),
        "no_bias_correction (offsets not subtracted)": heldout_with(rel_off(use_bias_correction=False)),
        "no_bias_correction_and_no_penalty": heldout_with(rel_off(use_bias_correction=False, use_bias_penalty=False, use_spread=False)),
        "no_conflict_handling": heldout_with(rel_off(use_conflict=False)),
        "no_latency_handling": heldout_with(rel_off(use_latency=False)),
        "no_quality_hint": heldout_with(rel_off(use_quality=False)),
    }
    log("ablations: shift / prior variants")
    for name, pc in (("no_shift_scenario_in_forecast", PriorConfig(shift_mode="none")),
                     ("shift_timing_prior_from_CAL01 (in-sample)", PriorConfig(shift_mode="timing")),
                     ("no_wind_tracking (wind frozen at its first estimate)", PriorConfig(wind_tracking=False))):
        r2 = Runner(prior_cfg=pc, tag=name[:12])
        abl[name] = heldout_with(lambda c, pc=pc: replace(c, prior=pc), r2)
    abl["no_physics_prior_sensors_only"] = score_all(sb["sensors_only"], truth)
    abl["physics_prior_only_no_sensors"] = score_all(prior_df, truth)
    rep["ablations"] = {k: report_row(v) for k, v in abl.items()}
    json.dump(rep, open(OUT / "loco_cal01.json", "w"), indent=1, default=float)

    # ---- 4. optional stacked correction
    log("stacked correction")
    extra = {}
    fit_obs_model(CPS, base.rel, base.prior)
    for c in CPS:
        _est, ens = runner.prior(c)
        rd, _ = runner.prepared(c, lo["models"][c], base.rel, f"loco{c}")
        _, ess = localised_weights(ens, rd, lo["models"][c], cfg_from((chosen[c]["length"], chosen[c]["tau"], chosen[c]["min_ess"]), base))
        extra[c] = {"coverage": coverage_radius(rd, c), "ess": ess}
    stacked = stacked_correction(lo["pred"], prior_df, extra, truth)
    rep["stacked_gb_correction"] = report_row(score_all(stacked, truth))
    rep["stacked_gb_correction"]["kept"] = bool(total_brier(score_all(stacked, truth)) < total_brier(lo["score"]) - 0.002)
    json.dump(rep, open(OUT / "loco_cal01.json", "w"), indent=1, default=float)

    # ---- 5. degradation study (held-out protocol, fixed fusion settings = the ones chosen most often)
    log("degradation")
    gs = max({tuple(d.values()) for d in chosen.values()}, key=[tuple(d.values()) for d in chosen.values()].count)
    cfg_fix = replace(base, length=gs[0], tau=gs[1], min_ess=gs[2])
    specs = [{"name": "none", "kind": "none"}] + [{"name": f"drop_{int(p * 100)}pct_of_packets", "kind": "drop", "level": p} for p in (0.25, 0.5, 0.75)] + [
        {"name": "region_blackout_rows18-45_cols18-45", "kind": "region_blackout"},
        {"name": "thermal_noise_sd0.2", "kind": "noise", "level": 0.2}, {"name": "thermal_noise_sd0.4", "kind": "noise", "level": 0.4},
        {"name": "DRONE_A_inverted_after_step12", "kind": "conflict"},
        {"name": "latency_plus_3_steps", "kind": "latency", "level": 3}, {"name": "latency_plus_6_steps", "kind": "latency", "level": 6}]
    deg = {}
    for sp in specs:
        tf, wf = degraded(sp, seed=3)
        rr = Runner(thermal_fn=tf, weather_fn=wf, tag=sp["name"][:20] + "d")
        frames, _pf = [], []
        for h in CPS:
            df = rr.predict(lo["models"][h], cfg_fix, model_key=f"deg{h}")
            frames.append(df[df.cutoff_step == h])
        fused = pd.concat(frames, ignore_index=True)
        prior_only = rr.predict(lo["models"][18], cfg_fix, fusion=False)
        deg[sp["name"]] = {"spec": sp, "packets_available_per_checkpoint": {c: len(tf(c)) for c in CPS},
                           "fused": report_row(score_all(fused, truth)), "physics_only_under_same_degradation": report_row(score_all(prior_only, truth))}
        log("  ", sp["name"], round(total_brier(score_all(fused, truth)), 4), "prior", round(total_brier(score_all(prior_only, truth)), 4))
    rep["degradation"] = deg
    rep["lineage"] = {"seconds": round(time.time() - t0), "members": base.prior.members, "fusion_settings_for_degradation": gs}
    json.dump(rep, open(OUT / "loco_cal01.json", "w"), indent=1, default=float)
    log("done")


if __name__ == "__main__":
    main()
