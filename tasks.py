"""Cross-platform task runner mirroring the Makefile (GNU make is not installed on Windows).

Usage: python tasks.py <target> [<target> ...]
"""
from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ENV = {**os.environ, "PYTHONPATH": str(ROOT / "src")}


def run(*cmd: str, cwd: Path = ROOT) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, env=ENV, check=True)


def extract() -> None:
    """Safely unpack the Blackout zip into data/raw/blackout (path-traversal checked)."""
    src = ROOT / "wildfire datasets" / "PS1_THE_BLACKOUT_Wind_Shift_Datasets.zip"
    dst = ROOT / "data" / "raw" / "blackout"
    dst.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as zf:
        for i in zf.infolist():
            if not (dst / i.filename).resolve().is_relative_to(dst.resolve()):
                raise SystemExit(f"unsafe path in archive: {i.filename}")
        zf.extractall(dst)


TARGETS = {
    "extract": extract,
    "inventory": lambda: run(sys.executable, "-I", "scripts/inventory_blackout.py"),
    "train": lambda: run(sys.executable, "-m", "fireline.ml.train_core"),
    "calibrate": lambda: run(sys.executable, "-m", "fireline.sim.calibrate"),
    "blackout-study": lambda: run(sys.executable, "-m", "blackout.study"),
    "blackout": lambda: run(sys.executable, "-m", "blackout.run"),
    "simulate-eval": lambda: (run(sys.executable, "-m", "fireline.eval.core_suite"), run(sys.executable, "-m", "fireline.eval.core_report")),
    "blackout-ops": lambda: (run(sys.executable, "-m", "fireline.eval.blackout_ops"), run(sys.executable, "-m", "fireline.eval.blackout_ops", "report")),
    "test": lambda: run(sys.executable, "-m", "pytest", "-q"),
    "lint": lambda: run(sys.executable, "-m", "ruff", "check", "src", "tests", "scripts", "tasks.py"),
}

if __name__ == "__main__":
    for t in sys.argv[1:] or ["test"]:
        if t not in TARGETS:
            raise SystemExit(f"unknown target {t!r}; available: {', '.join(TARGETS)}")
        TARGETS[t]()
