"""Phase 7 audit. Exit code 0 only if every check passes. Writes reports/audit.json.

Checks are mechanical; judgement items live in docs/SELF_REVIEW.md.
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
results: list[dict] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append({"check": name, "ok": bool(ok), "detail": detail})
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""))


def files(globs, skip=()):
    for g in globs:
        for p in ROOT.glob(g):
            if p.is_file() and not any(s in p.parts for s in ("node_modules", "dist", "__pycache__")) and p.name not in skip:
                yield p


# 1 constants
import yaml  # noqa: E402

c = yaml.safe_load((ROOT / "config/sim.yaml").read_text())
flat = json.dumps(c)
check("C1 constants 64/100/10", all(str(v) in flat for v in (64, 100, 10)), "config/sim.yaml")

# 2 required docs
need = ["README.md", "docs/PROGRESS.md", "docs/METHODOLOGY.md", "docs/ASSUMPTIONS_AND_LIMITATIONS.md", "docs/DATA_SOURCES.md",
        "docs/DATA_ISSUES.md", "docs/DATASET_CARD.md", "docs/MODEL_CARD.md", "docs/DESIGN_SYSTEM.md", "docs/API.md",
        "docs/USER_GUIDE.md", "docs/REQUIREMENTS_TRACE.md", "docs/SELF_REVIEW.md", "reports/EVALUATION.md", "reports/results.json"]
missing = [n for n in need if not (ROOT / n).exists()]
check("required documents exist", not missing, ", ".join(missing))

# 3 placeholder language
bad = re.compile(r"\b(TODO|FIXME|XXX|coming soon|lorem ipsum|placeholder text)\b", re.I)
hits = []
for p in files(["src/**/*.py", "scripts/*.py", "web/src/**/*.ts", "web/src/**/*.tsx", "web/src/**/*.css", "web/index.html"], skip=("audit.py",)):
    for i, line in enumerate(p.read_text(encoding="utf8", errors="ignore").splitlines(), 1):
        if bad.search(line):
            hits.append(f"{p.relative_to(ROOT)}:{i}")
check("no TODO/placeholder/coming-soon in code or UI", not hits, ", ".join(hits[:5]))

# 4 synthetic labelling
ui = "\n".join(p.read_text(encoding="utf8") for p in files(["web/src/**/*.tsx"]))
check("UI labels synthetic data", ui.count("SYNTHETIC") >= 2 and "SyntheticBadge" in ui)

# 5 secrets
sec = re.compile(r"(MAP_KEY|API_KEY|TOKEN|SECRET)\s*[=:]\s*['\"]?[A-Za-z0-9]{16,}")
leaks = [str(p.relative_to(ROOT)) for p in files(["**/*.py", "**/*.md", "**/*.json", "**/*.yaml", "**/*.yml", "**/*.env", ".env*"], skip=("package-lock.json", "episodes_raw.json"))
         if "wildfire datasets" not in p.parts and "node_modules" not in p.parts and sec.search(p.read_text(encoding="utf8", errors="ignore"))]
check("no secrets in repo", not leaks, ", ".join(leaks))

# 6 offline (allow-listed URLs are XML namespaces and text inside library error messages; none is fetched): bundle has no external fetch URLs; sim runs with network blocked
dist = ROOT / "web/dist"
ext = set()
if dist.exists():
    for p in dist.rglob("*"):
        if p.suffix in (".js", ".css", ".html"):
            for u in re.findall(r"https?://[^\s\"')]+", p.read_text(encoding="utf8", errors="ignore")):
                if not re.match(r"https?://(www\.w3\.org|reactjs\.org|react\.dev|reactrouter\.com|github\.com/ungap|127\.0\.0\.1|localhost)", u):
                    ext.add(u)
check("web bundle has no external URLs", dist.exists() and not ext, ", ".join(sorted(ext)[:3]) if ext else ("web/dist missing" if not dist.exists() else ""))
r = subprocess.run([sys.executable, str(ROOT / "scripts/offline_check.py")], capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
check("offline check (network blocked)", r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-1][:120])

# 7 evaluation provenance
res = ROOT / "reports/results.json"
rep = ROOT / "reports/EVALUATION.md"
if res.exists() and rep.exists():
    d = json.loads(res.read_text())
    check("EVALUATION.md newer than results.json", rep.stat().st_mtime >= res.stat().st_mtime)
    check("results lineage marked synthetic", "synth" in json.dumps(d.get("lineage", "")).lower())
    ep = json.loads((ROOT / "reports/episodes_raw.json").read_text())
    seeds = {e["scn_seed"] for e in ep if e["group"] == "main"}
    check("main set: 100 distinct held-out seeds (1000-1099), all synthetic", seeds == set(range(1000, 1100)) and all(e["synthetic"] for e in ep), f"{len(seeds)} seeds")

# 8 axe
ax = ROOT / "reports/axe.json"
if ax.exists():
    a = json.loads(ax.read_text())
    n = sum(len(v) if isinstance(v, list) else 0 for v in (a.values() if isinstance(a, dict) else a))
    check("axe report has no violations", n == 0, f"{n} violations")
else:
    check("axe report present", False)

# 8b real-data artefacts
tm = ROOT / "reports/models/tabular_metrics.json"
im = ROOT / "reports/models/image_metrics.json"
check("data_quality.json present", (ROOT / "reports/data_quality.json").exists())
if tm.exists():
    m = json.loads(tm.read_text())
    check("tabular models scored on held-out years after training years", m["test_years"][0] > m["valid_years"][1] > m["train_years"][1])
    check("tabular models compared with a baseline", all("baseline_constant" in m[k] for k in ("A_vulnerability", "B_ignition_occurrence")))
else:
    check("tabular metrics present", False)
if im.exists():
    m = json.loads(im.read_text())
    check("image model reported with a location-only control", all("location_only" in m[k] for k in ("given_split", "grouped_split")))
else:
    check("image metrics present", False)

# 9 tests
t = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"], cwd=ROOT, capture_output=True, text=True,
                   env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")})
check("test suite passes", t.returncode == 0, t.stdout.strip().splitlines()[-1] if t.stdout.strip() else t.stderr[-120:])

(ROOT / "reports/audit.json").write_text(json.dumps(results, indent=2))
failed = [x for x in results if not x["ok"]]
print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
sys.exit(1 if failed else 0)
