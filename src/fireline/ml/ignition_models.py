"""Per-neighbour ignition models: P(target ignites in the next 10-min step | one burning neighbour).

Features (same as core_reference/historical_transitions.csv):
    fuel_density [0-1], moisture [0-1], slope_deg (positive = target is uphill of the burning cell),
    wind_toward_target_ms (positive = wind blows from the burning cell toward the target), distance_m (100 or 141.42).

Three model kinds share the `proba(X)` interface, X an (n, 5) array in the order FEATURES (NaN allowed in moisture):
  * LogisticIgnition: closed form, interpretable.
  * PhysicsIgnition: Rothermel-style rate of spread, p = 1 - exp(-R dt / d); parameters fitted by maximum likelihood.
  * HgbIgnition: gradient-boosted trees (comparison model).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize

FEATURES = ["fuel_density", "moisture", "slope_deg", "wind_toward_target_ms", "distance_m"]
DT_MIN = 10.0
LO = np.array([0.0, 0.0, -45.0, -15.0, 100.0])
HI = np.array([1.0, 1.0, 45.0, 15.0, 141.43])  # features are clipped to the training envelope before prediction


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def _prep(X: np.ndarray, median_moist: float) -> np.ndarray:
    X = np.array(X, dtype=float, copy=True)
    X[:, 1] = np.where(np.isnan(X[:, 1]), median_moist, X[:, 1])
    return np.clip(X, LO, HI)


class BaseModel:
    name = "base"
    median_moist = 0.27

    def proba(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray) -> BaseModel:
        raise NotImplementedError


@dataclass
class BaseRate(BaseModel):
    name: str = "base_rate"
    rate: float = 0.2

    def fit(self, X, y):
        self.rate = float(np.mean(y))
        return self

    def proba(self, X):
        return np.full(len(X), self.rate)


@dataclass
class LogisticIgnition(BaseModel):
    name: str = "logistic"
    C: float = 10.0
    coef: np.ndarray = field(default_factory=lambda: np.zeros(5))
    intercept: float = 0.0
    mean: np.ndarray = field(default_factory=lambda: np.zeros(5))
    scale: np.ndarray = field(default_factory=lambda: np.ones(5))
    median_moist: float = 0.27

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        self.median_moist = float(np.nanmedian(np.asarray(X)[:, 1]))
        Xp = _prep(X, self.median_moist)
        self.mean, self.scale = Xp.mean(0), Xp.std(0) + 1e-9
        m = LogisticRegression(C=self.C, max_iter=5000).fit((Xp - self.mean) / self.scale, y)
        self.coef, self.intercept = m.coef_[0].copy(), float(m.intercept_[0])
        return self

    def logit(self, X):
        return ((_prep(X, self.median_moist) - self.mean) / self.scale) @ self.coef + self.intercept

    def proba(self, X):
        return _sigmoid(self.logit(X))

    def raw_coefficients(self) -> dict:
        """Coefficients per natural unit of each feature (not standardised)."""
        c = self.coef / self.scale
        return {f: float(v) for f, v in zip(FEATURES, c, strict=True)}

    def to_json(self) -> str:
        return json.dumps({"kind": "logistic", "features": FEATURES, "coef": self.coef.tolist(), "intercept": self.intercept,
                           "mean": self.mean.tolist(), "scale": self.scale.tolist(), "median_moisture": self.median_moist,
                           "C": self.C}, indent=1)

    @staticmethod
    def from_json(s: str) -> LogisticIgnition:
        d = json.loads(s)
        return LogisticIgnition(coef=np.array(d["coef"]), intercept=d["intercept"], mean=np.array(d["mean"]),
                                scale=np.array(d["scale"]), median_moist=d["median_moisture"], C=d["C"])


@dataclass
class PhysicsIgnition(BaseModel):
    """R = R0 * fuel^a * max(0, 1 - m/mx) * max(floor, 1 + kw*U_along + ks*tan(slope));  p = 1 - exp(-R*dt/d).

    R in m/min. U_along is the wind component toward the target (signed). Fitted by maximum likelihood.
    """
    name: str = "physics"
    R0: float = 3.0
    a: float = 1.0
    mx: float = 0.6
    kw: float = 0.1
    ks: float = 1.5
    floor: float = 0.05
    median_moist: float = 0.27

    PARAMS = ("R0", "a", "mx", "kw", "ks")

    def rate(self, X):
        Xp = _prep(X, self.median_moist)
        fuel, m, slope, u, _ = Xp.T
        damp = np.clip(1.0 - m / max(self.mx, 1e-3), 0.0, None)
        drive = np.maximum(self.floor, 1.0 + self.kw * u + self.ks * np.tan(np.radians(slope)))
        return self.R0 * np.power(np.clip(fuel, 1e-3, 1.0), self.a) * damp * drive

    def proba(self, X):
        d = _prep(X, self.median_moist)[:, 4]
        return 1.0 - np.exp(-self.rate(X) * DT_MIN / d)

    def fit(self, X, y):
        self.median_moist = float(np.nanmedian(np.asarray(X)[:, 1]))
        y = np.asarray(y, float)

        def nll(th: np.ndarray) -> float:
            self.R0, self.a, self.mx, self.kw, self.ks = np.exp(th[0]), th[1], 0.5 + np.exp(th[2]), th[3], th[4]
            p = np.clip(self.proba(X), 1e-6, 1 - 1e-6)
            return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

        best = None
        for th0 in ([np.log(2.0), 1.0, np.log(0.2), 0.1, 1.0], [np.log(5.0), 0.5, np.log(0.5), 0.05, 0.5]):
            r = minimize(nll, th0, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-7})
            if best is None or r.fun < best.fun:
                best = r
        nll(best.x)
        return self

    def params(self) -> dict:
        return {k: float(getattr(self, k)) for k in self.PARAMS}

    def to_json(self) -> str:
        return json.dumps({"kind": "physics", **self.params(), "floor": self.floor, "median_moisture": self.median_moist,
                           "units": "R in m/min; U along in m/s; slope in degrees"}, indent=1)

    @staticmethod
    def from_json(s: str) -> PhysicsIgnition:
        d = json.loads(s)
        return PhysicsIgnition(R0=d["R0"], a=d["a"], mx=d["mx"], kw=d["kw"], ks=d["ks"], floor=d["floor"], median_moist=d["median_moisture"])


@dataclass
class HgbIgnition(BaseModel):
    name: str = "hgb"
    model: object = None
    median_moist: float = 0.27

    def fit(self, X, y):
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.median_moist = float(np.nanmedian(np.asarray(X)[:, 1]))
        self.model = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, l2_regularization=1.0,
                                                    random_state=0).fit(np.clip(np.asarray(X, float), LO, HI), y)
        return self

    def proba(self, X):
        return self.model.predict_proba(np.clip(np.asarray(X, float), LO, HI))[:, 1]


def make(kind: str) -> BaseModel:
    return {"base_rate": BaseRate, "logistic": LogisticIgnition, "physics": PhysicsIgnition, "hgb": HgbIgnition}[kind]()
