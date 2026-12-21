import { useEffect, useState } from "react";
import { Download } from "lucide-react";
import { useApp } from "../state/ScenarioContext";
import { api } from "../lib/api";
import { DiffBars, StripBox } from "../components/Charts";
import { Empty, Loading, Panel, SyntheticBadge, download, downloadSvg, fmt } from "../components/ui";
import { toYaml } from "../lib/yaml";

type Results = any;
type Ep = Awaited<ReturnType<typeof api.episodes>>;
const SRC = <a href="/api/files/results.json">results.json</a>;
const pfmt = (p: number) => (p < 0.001 ? "<0.001" : p.toFixed(3));

export function ComparePage() {
  const { params, scenario } = useApp();
  const [r, setR] = useState<Results | null>(null);
  const [eps, setEps] = useState<Ep | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { Promise.all([api.results(), api.episodes()]).then(([a, b]) => { setR(a); setEps(b); }).catch((e) => setErr(String(e.message ?? e))); }, []);
  if (err) return <div className="grid"><div className="page-head"><h1>Compare</h1></div><Empty title="No evaluation results found">{err}. Run <code>python scripts/run_evaluation.py</code>, then <code>python scripts/make_eval_report.py</code>.</Empty></div>;
  if (!r || !eps) return <Loading what="evaluation results" />;

  const S = r.main.summary as Record<string, any>;
  const names: Record<string, string> = r.strategies;
  const by = (k: string) => eps.filter((e) => e.key === k).sort((a, b) => a.seed - b.seed).map((e) => e.burned_ha);
  const cmp = (new_: string, base: string, kpi = "burned_ha") => r.main.comparisons.find((c: any) => c.new === new_ && c.base === base && c.kpi === kpi);
  const vsS1 = Object.keys(S).filter((k) => k !== "S1").map((k) => ({ k, c: cmp(k, "S1") })).filter((x) => x.c);
  const ads = r.adaptability as Record<string, Record<string, any>>;
  const sens = r.sensitivity as Record<string, Record<string, any>>;
  const keyShort = ["S1", "S3p", "S4p"];
  const lin = r.lineage;
  const diff = (a: string) => by(a).map((v, i) => v - by("S1")[i]);

  return (
    <div className="grid">
      <div className="page-head">
        <div><h1>Compare</h1><p>Paired results over {r.main.n_scenarios} held-out scenarios: every strategy sees the same terrain, ignitions, weather and random stream. Lower is better throughout.</p></div>
        <div className="row"><SyntheticBadge />
          <details style={{ position: "relative" }}>
            <summary className="btn" style={{ listStyle: "none" }}><Download size={14} aria-hidden="true" />Export</summary>
            <div className="panel" style={{ position: "absolute", right: 0, zIndex: 5, padding: 8, display: "grid", gap: 6, minWidth: 220, boxShadow: "var(--overlay-shadow)" }}>
              <a href="/api/files/results.csv">Episode results (CSV)</a><a href="/api/files/results.json">Aggregates (JSON)</a>
              <a href="/api/files/EVALUATION.md">Full report (Markdown)</a><a href="/api/files/summary.png">Summary figure (PNG)</a>
              <a href="/api/files/MANIFEST.json">Data manifest (JSON)</a>
              <button className="btn" onClick={() => downloadSvg("chart-dist", "burned_distribution.svg")}>Distribution chart (SVG)</button>
              <button className="btn" onClick={() => downloadSvg("chart-diff", "paired_differences.svg")}>Paired chart (SVG)</button>
              <button className="btn" onClick={() => download("scenario.yaml", toYaml({ ...params, ignitions: scenario?.ignitions ?? null, fleet: scenario?.composition ?? null }), "text/yaml")}>Current scenario (YAML)</button>
            </div>
          </details>
        </div>
      </div>
      <p className="small muted">{r.label} Lineage: Python {lin.python}, numpy {lin.numpy}, config {lin.config_sha256.slice(0, 12)}, {lin.elapsed_s} s on {lin.cpus} CPUs. Source: {SRC}.</p>

      <Panel title="Indicators by strategy (mean with 95% bootstrap interval)" id="kpi">
        <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
          <thead><tr><th>Strategy</th><th className="num">Burned ha</th><th className="num">Median ha</th><th className="num">Worst ha</th><th className="num">Contained</th><th className="num">Containment min</th><th className="num">Water</th><th className="num">Travel km</th><th className="num">Decision ms</th></tr></thead>
          <tbody>{Object.entries(S).map(([k, e]) => (
            <tr key={k}><td>{names[k]}</td>
              <td className="num">{fmt(e.burned_ha.mean)} [{fmt(e.burned_ha.ci_lo)}, {fmt(e.burned_ha.ci_hi)}]</td>
              <td className="num">{fmt(e.burned_ha.median, 0)}</td><td className="num">{fmt(e.burned_ha.worst, 0)}</td>
              <td className="num">{fmt(e.contained_rate * 100, 0)} %</td><td className="num">{fmt(e.containment_min.mean, 0)}</td>
              <td className="num">{fmt(e.water_used.mean, 0)}</td><td className="num">{fmt(e.travel_m.mean / 1000)}</td><td className="num">{fmt(e.decision_ms_mean.mean, 0)}</td></tr>))}</tbody>
        </table></div>
      </Panel>

      <Panel title="Paired difference from the baseline S1, burned area (ha)" id="paired">
        <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
          <thead><tr><th>Strategy</th><th className="num">Mean difference [95% CI]</th><th className="num">Wilcoxon p</th><th className="num">Holm p</th><th className="num">Effect r</th><th className="num">Wins / ties / losses</th></tr></thead>
          <tbody>{vsS1.map(({ k, c }) => (
            <tr key={k}><td>{names[k]}</td><td className="num">{fmt(c.mean_diff)} [{fmt(c.ci_lo)}, {fmt(c.ci_hi)}]</td><td className="num">{pfmt(c.p_wilcoxon)}</td><td className="num">{pfmt(c.p_holm)}</td><td className="num">{fmt(c.rank_biserial, 2)}</td><td className="num">{c.wins} / {c.ties} / {c.losses}</td></tr>))}</tbody>
        </table></div>
        <p className="small muted" style={{ marginTop: 6 }}>Negative = fewer hectares than S1. Effect r is the matched-pairs rank-biserial correlation. Holm correction covers these eight tests only. Source: {SRC}.</p>
      </Panel>

      <div className="grid" style={{ gridTemplateColumns: "1fr 1fr" }}>
        <Panel title="Burned area per scenario" id="dist" actions={<button className="btn" onClick={() => downloadSvg("chart-dist", "burned_distribution.svg")}>SVG</button>}>
          <StripBox id="chart-dist" yLabel="Burned area (ha)" colours={["#6b7280", "#2563eb", "#c2410c"]} series={keyShort.map((k) => ({ label: k, values: by(k) }))} />
          <p className="small muted">Each dot is one scenario; boxes show quartiles. A few large fires dominate the means.</p>
        </Panel>
        <Panel title="Per-scenario wins and losses against S1" id="wl" actions={<button className="btn" onClick={() => downloadSvg("chart-diff", "paired_differences.svg")}>SVG</button>}>
          <DiffBars id="chart-diff" yLabel="Burned ha, minus S1" series={[{ label: "S4+risk", values: diff("S4p"), colour: "#c2410c" }, { label: "S3+risk", values: diff("S3p"), colour: "#2563eb" }]} />
        </Panel>
      </div>

      <Panel title="Method and ablation comparisons" id="abl">
        <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
          <thead><tr><th>Question</th><th className="num">Mean difference, ha [95% CI]</th><th className="num">Wilcoxon p</th><th className="num">Wins / ties / losses</th></tr></thead>
          <tbody>{([["S4p", "S3p", "Lookahead (S4) versus no lookahead (S3)"], ["S3p", "S3", "Physics risk, S3"], ["S4p", "S4", "Physics risk, S4"], ["S4p", "S4p_nb", "Firebreaks, S4 (with minus without)"], ["S3p", "S3p_nb", "Firebreaks, S3 (with minus without)"]] as [string, string, string][]).map(([a, b, q]) => {
            const c = cmp(a, b) ?? cmp(b, a);
            if (!c) return null;
            const flip = c.new !== a;
            const m = flip ? -c.mean_diff : c.mean_diff;
            const lo = flip ? -c.ci_hi : c.ci_lo, hi = flip ? -c.ci_lo : c.ci_hi;
            return <tr key={q}><td>{q}</td><td className="num">{fmt(m, 1)} [{fmt(lo, 1)}, {fmt(hi, 1)}]</td><td className="num">{pfmt(c.p_wilcoxon)}</td><td className="num">{flip ? c.losses : c.wins} / {c.ties} / {flip ? c.wins : c.losses}</td></tr>;
          })}</tbody>
        </table></div>
        <p className="small muted" style={{ marginTop: 6 }}>Uncorrected p-values. No learned risk model exists, so risk ablations compare physics risk with none. Source: {SRC}.</p>
      </Panel>

      <Panel title="Adaptability to changing conditions" id="adapt">
        <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
          <thead><tr><th>Condition (20 scenarios)</th>{["S0", "S1", "S3p", "S4p"].map((k) => <th key={k} className="num">{k} burned ha</th>)}</tr></thead>
          <tbody>{Object.entries(ads).map(([s, v]) => (<tr key={s}><td>{s.replace(/_/g, " ")}</td>{["S0", "S1", "S3p", "S4p"].map((k) => <td key={k} className="num">{fmt(v[k].burned_ha)} ({fmt(v[k].contained_rate * 100, 0)} %)</td>)}</tr>))}</tbody>
        </table></div>
        <p className="small muted" style={{ marginTop: 6 }}>Mean burned area (containment rate). No paired test: differences between conditions are within scenario-to-scenario noise except for fewer units. Source: {SRC}.</p>
      </Panel>

      <Panel title="Sensitivity" id="sens">
        <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
          <thead><tr><th>Setting (20 scenarios)</th><th className="num">S1 ha</th><th className="num">S3+risk ha</th><th className="num">S4+risk ha</th><th className="num">S4+risk containment min</th></tr></thead>
          <tbody>{Object.entries(sens).map(([s, v]) => (<tr key={s}><td>{s}</td><td className="num">{v.S1 ? fmt(v.S1.burned_ha) : "–"}</td><td className="num">{v.S3p ? fmt(v.S3p.burned_ha) : "–"}</td><td className="num">{fmt(v.S4p.burned_ha)}</td><td className="num">{fmt(v.S4p.containment_min, 0)}</td></tr>))}</tbody>
        </table></div>
      </Panel>
    </div>
  );
}
