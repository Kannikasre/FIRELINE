"""THE single place where "what may be used at checkpoint c" is decided.

A packet is usable at checkpoint `c` iff available_step <= c (arrival time, not measurement time).
Every Blackout code path must obtain packets through `available_packets`; tests/test_leakage.py enforces it.
"""
from __future__ import annotations

import pandas as pd


class LeakageError(AssertionError):
    pass


def available_packets(df: pd.DataFrame, cutoff_step: int, scenario_id: str | None = None) -> pd.DataFrame:
    if "available_step" not in df.columns:
        raise KeyError("packets need an 'available_step' column")
    out = df
    if scenario_id is not None:
        out = out[out["scenario_id"] == scenario_id]
    out = out[out["available_step"] <= cutoff_step]
    assert_no_leakage(out, cutoff_step)
    return out.copy()


def assert_no_leakage(df: pd.DataFrame, cutoff_step: int) -> None:
    if len(df) and (df["available_step"] > cutoff_step).any():
        raise LeakageError(f"{int((df['available_step'] > cutoff_step).sum())} packet(s) arrive after step {cutoff_step}")
    if len(df) and "event_step" in df and (df["event_step"] > cutoff_step).any():
        raise LeakageError("packet measured after the cutoff")
