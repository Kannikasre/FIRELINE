"""Builds reports/EVALUATION.md and figures from reports/results.json (no numbers typed by hand)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
FIG.mkdir(parents=True, exist_ok=True)
R = json.loads((REP / "results.json").read_text())
EP = json.loads((REP / "episodes_raw.json").read_text())

COL = {"S0": "#9ca3af", "S1": "#6b7280", "S2": "#d1d5db", "S3": "#93c5fd", "S3p": "#2563eb",
       "S4": "#fdba74", "S4p": "#c2410c", "S3p_nb": "#bfdbfe", "S4p_nb": "#fed7aa"}
SHORT = {"S0": "S0", "S1": "S1\nbaseline", "S2": "S2", "S3": "S3", "S3p": "S3+risk", "S4": "S4",
         "S4p": "S4+risk", "S3p_nb": "S3 no\nbreaks", "S4p_nb": "S4 no\nbreaks"}
STRATS = R["strategies"]


def burned(key: str, group: str = "main", setting: str | None = None) -> np.ndarray:
    rows = [r for r in EP if r["group"] == group and r["key"] == key
            and (setting is None or r["setting"] == setting)]
    return np.array([r["burned_ha"] for r in sorted(rows, key=lambda r: r["scn_seed"])])


def style(ax: plt.Axes) -> None:
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


def p_distribution(ax: plt.Axes) -> None:
    keys = ["S1", "S2", "S3p", "S4", "S4p"]
    rng = np.random.default_rng(0)
    data = [burned(k) for k in keys]
    ax.boxplot(data, positions=range(len(keys)), widths=0.5, showfliers=False,
               medianprops={"color": "black"}, boxprops={"color": "#374151"},
               whiskerprops={"color": "#374151"}, capprops={"color": "#374151"})
    for i, (k, d) in enumerate(zip(keys, data)):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=9, color=COL[k], alpha=0.8, zorder=3)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xticks(range(len(keys)), [SHORT[k] for k in keys], fontsize=8)
    ax.set_ylabel("Burned area (ha, symlog)", fontsize=8)
    ax.set_title("Burned area per scenario (n=%d, SYNTHETIC)" % len(data[0]), fontsize=9, loc="left")
    style(ax)


def p_paired(ax: plt.Axes) -> None:
    d = burned("S4p") - burned("S1")
    d3 = burned("S3p") - burned("S1")
    order = np.argsort(d)
    x = np.arange(len(d))
    ax.bar(x, d[order], color=COL["S4p"], width=0.8, label="S4+risk minus S1")
    ax.plot(x, d3[order], ".", color=COL["S3p"], ms=3, label="S3+risk minus S1")
    ax.axhline(0, color="black", lw=0.7)
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel("Scenarios sorted by difference", fontsize=8)
    ax.set_ylabel("Burned ha difference (below 0 = better)", fontsize=8)
    ax.set_title("Paired difference vs baseline S1", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    style(ax)


def p_adapt(ax: plt.Axes) -> None:
    settings = list(R["adaptability"])
    keys = ["S1", "S3p", "S4p"]
    w = 0.26
    for j, k in enumerate(keys):
        v = [R["adaptability"][s][k]["burned_ha"] for s in settings]
        ax.bar(np.arange(len(settings)) + (j - 1) * w, v, w, color=COL[k], label=SHORT[k].replace("\n", " "))
    ax.set_xticks(range(len(settings)), [s.replace("_", "\n") for s in settings], fontsize=7)
    ax.set_ylabel("Mean burned area (ha)", fontsize=8)
    ax.set_title("Adaptability: scripted weather changes (SYNTHETIC)", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    style(ax)


def p_sens(ax: plt.Axes) -> None:
    settings = [s for s in R["sensitivity"] if not s.startswith("weights")]
    for k, off in (("S1", -0.2), ("S3p", 0.0), ("S4p", 0.2)):
        ax.scatter([R["sensitivity"][s][k]["burned_ha"] for s in settings],
                   np.arange(len(settings)) + off, color=COL[k], s=22, label=SHORT[k].replace("\n", " "))
    ax.set_yticks(range(len(settings)), settings, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("Mean burned area (ha)", fontsize=8)
    ax.set_title("Sensitivity to fleet and unit parameters", fontsize=9, loc="left")
    ax.legend(fontsize=7, frameon=False)
    style(ax)


def save(fn, name: str, size=(6.2, 3.6)) -> None:
    fig, ax = plt.subplots(figsize=size, dpi=140)
    fn(ax)
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)


for fn, nm in ((p_distribution, "burned_distribution.png"), (p_paired, "paired_vs_baseline.png"),
               (p_adapt, "adaptability.png"), (p_sens, "sensitivity.png")):
    save(fn, nm)
fig, axs = plt.subplots(2, 2, figsize=(12, 7), dpi=140)
for ax, fn in zip(axs.ravel(), (p_distribution, p_paired, p_adapt, p_sens)):
    fn(ax)
fig.suptitle("Fireline evaluation summary (SYNTHETIC terrain and scenarios)", fontsize=11, x=0.01, ha="left")
fig.tight_layout()
fig.savefig(REP / "summary.png")
plt.close(fig)


# ------------------------------------------------------------------------------ markdown
def ci(e: dict, nd: int = 1) -> str:
    return f"{e['mean']:.{nd}f} [{e['ci_lo']:.{nd}f}, {e['ci_hi']:.{nd}f}]"


S = R["main"]["summary"]
lines: list[str] = []
add = lines.append
lin = R["lineage"]
add("# Evaluation\n")
add(f"**Data: {R['label']}** Nothing here was run on real fires; the dataset has not been collected yet.\n")
add("## Design\n")
add(f"- Main set: {R['main']['n_scenarios']} held-out scenarios (seeds {lin['main_seeds'][0]}-{lin['main_seeds'][1]}), "
    "random fleets of 3 to 8 units, 1 to 3 ignitions, wind 4-12 m/s, RH 10-30 %, 96 steps (16 h). "
    "Seeds 1-12 were used while developing strategies and are excluded.")
add("- Every strategy runs on the same terrain, ignitions, weather and random stream (common random numbers); "
    "differences are paired by scenario.")
add("- Main method (named before running): S4 predictive MPC with physics risk. Baseline: S1 greedy nearest.")
add("- Containment time is censored at the 960-minute horizon when a fire is not contained; "
    "\"contained\" includes fires that burn out by themselves.")
add("- No learned (ML) risk model exists yet, so the risk ablation compares physics risk with no risk only.")
add(f"- Lineage: {lin['git_commit']}; config sha256 `{lin['config_sha256'][:16]}`; Python {lin['python']}, "
    f"numpy {lin['numpy']}, scipy {lin['scipy']}; {lin['platform']}, {lin['cpus']} CPUs; wall time {lin['elapsed_s']} s.\n")

add("## 1. Main results (mean [95% bootstrap CI] over scenarios)\n")
add("| Strategy | Burned ha | Median / worst ha | Contained | Contain min | Peak active cells | Actions | Water | Travel km (per unit) | Utilisation | Lost units | Value protected | Decision ms |")
add("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for k, e in S.items():
    vp = e["value_protected"]["mean"]
    add(f"| {STRATS[k]} | {ci(e['burned_ha'])} | {e['burned_ha']['median']:.0f} / {e['burned_ha']['worst']:.0f} | "
        f"{e['contained_rate']:.0%} | {e['containment_min']['mean']:.0f} | {e['peak_active_cells']['mean']:.1f} | "
        f"{e['actions']['mean']:.1f} | {e['water_used']['mean']:.0f} | "
        f"{e['travel_m']['mean'] / 1000:.1f} ({e['travel_per_unit_m'] / 1000:.1f}) | "
        f"{e['utilisation']['mean']:.0%} | {e['safety_violations']['mean']:.2f} | {vp:.0f} | "
        f"{e['decision_ms_mean']['mean']:.0f} |")
add("\nValue protected = value in cells burned under S0 minus value burned under the strategy "
    "(value map: 1 per cell plus synthetic settlement peaks).\n")
add("![distribution](figures/burned_distribution.png)\n")

add("## 2. Paired differences versus baseline S1 (negative = better than S1)\n")
add("| Strategy | KPI | Mean diff [95% CI] | Wilcoxon p | Holm p (burned ha) | Rank-biserial r | Cohen dz | W/T/L |")
add("|---|---|---|---|---|---|---|---|")
for c in R["main"]["comparisons"]:
    if c["base"] != "S1":
        continue
    hp = f"{c['p_holm']:.3g}" if "p_holm" in c else "-"
    add(f"| {c['new']} | {c['kpi']} | {c['mean_diff']:+.1f} [{c['ci_lo']:+.1f}, {c['ci_hi']:+.1f}] | "
        f"{c['p_wilcoxon']:.3g} | {hp} | {c['rank_biserial']:+.2f} | {c['cohen_dz']:+.2f} | "
        f"{c['wins']}/{c['ties']}/{c['losses']} |")
add("\n![paired](figures/paired_vs_baseline.png)\n")

add("## 3. Method and ablation comparisons (burned ha; first strategy minus second)\n")
add("| Question | Comparison | Mean diff [95% CI] | Wilcoxon p | W/T/L |")
add("|---|---|---|---|---|")
for new, base, q in (("S4p", "S3p", "Does lookahead (S4) beat no lookahead (S3)?"),
                     ("S3p", "S3", "Does physics risk help S3?"),
                     ("S4p", "S4", "Does physics risk help S4?"),
                     ("S4p_nb", "S4p", "Do firebreaks help S4?"),
                     ("S3p_nb", "S3p", "Do firebreaks help S3?")):
    c = None
    for x in R["main"]["comparisons"]:
        if x["kpi"] == "burned_ha" and {x["new"], x["base"]} == {new, base}:
            c = x
    if c is None:
        continue
    sign = 1.0 if (c["new"], c["base"]) == (new, base) else -1.0
    add(f"| {q} | {new} - {base} | {sign * c['mean_diff']:+.2f} [{min(sign * c['ci_lo'], sign * c['ci_hi']):+.2f}, "
        f"{max(sign * c['ci_lo'], sign * c['ci_hi']):+.2f}] | {c['p_wilcoxon']:.3g} | "
        f"{c['wins'] if sign > 0 else c['losses']}/{c['ties']}/{c['losses'] if sign > 0 else c['wins']} |")
add("")

add("## 4. Scenarios where the main method is not better\n")
for o in ("S1", "S3p"):
    items = R["main"]["not_better"][f"S4p_vs_{o}"]
    add(f"**S4+risk burned more than {o} in {len(items)} of {R['main']['n_scenarios']} scenarios.**")
    if items:
        worst = sorted(items, key=lambda x: -(x["S4p_ha"] - x[f"{o}_ha"]))[:5]
        add("Largest gaps: " + "; ".join(f"seed {w['seed']}: {w['S4p_ha']:.0f} ha vs {w[f'{o}_ha']:.0f} ha" for w in worst) + ".")
    add("")

add("## 5. Adaptability to changing conditions\n")
add("Each scripted event is applied to the same 20 scenarios as the unchanged base. "
    "Mean burned ha (containment rate); change from base in brackets.\n")
A = R["adaptability"]
ks = ["S0", "S1", "S3p", "S4p"]
add("| Condition | " + " | ".join(SHORT[k].replace("\n", " ") for k in ks) + " |")
add("|---|" + "---|" * len(ks))
for s, v in A.items():
    cells = []
    for k in ks:
        b = A["base"][k]["burned_ha"]
        cells.append(f"{v[k]['burned_ha']:.1f} ({v[k]['contained_rate']:.0%})" +
                     ("" if s == "base" else f" [{v[k]['burned_ha'] - b:+.1f}]"))
    add(f"| {s} | " + " | ".join(cells) + " |")
add("\n![adaptability](figures/adaptability.png)\n")

add("## 6. Sensitivity (20 scenarios; mean burned ha, containment min)\n")
add("| Setting | S1 | S3+risk | S4+risk |")
add("|---|---|---|---|")
for s, v in R["sensitivity"].items():
    add(f"| {s} | " + " | ".join(
        f"{v[k]['burned_ha']:.1f}, {v[k]['containment_min']:.0f}" if k in v else "-" for k in ("S1", "S3p", "S4p")) + " |")
add("\nThe `weights:` rows change the S4 objective only (config/objective.yaml); other strategies do not use it.\n")
add("![sensitivity](figures/sensitivity.png)\n")

extra = REP / "interpretation.md"
if extra.exists():
    add(extra.read_text(encoding="utf-8"))
add("\nFiles: `results.json`, `results.csv` (one row per episode), `episodes_raw.json`, `figures/`, `summary.png`.")
(REP / "EVALUATION.md").write_text("\n".join(lines), encoding="utf-8")
print("wrote EVALUATION.md and figures")
