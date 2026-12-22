import { useEffect, useState } from "react";
import { ErrorBox, Loading, Panel, fmt } from "../components/ui";
import { fetchJson } from "../lib/core";

const NAMES: Record<string, string> = { S0: "No response", S1: "Greedy nearest", S3: "Threat + Hungarian", S4: "Predictive", S4_nohedge: "S4 no shift hedge", S4_nobreak: "S4 no firebreaks", S4_nolocal: "S4 no local search", S4_m8: "S4 8 members", S3_nobreak: "S3 no firebreaks" };

function Bars({ rows, unit, label }: { rows: { name: string; v: number; lo?: number; hi?: number }[]; unit: string; label: string }) {
  const max = Math.max(...rows.map((r) => r.hi ?? r.v), 1e-9), W = 420, rh = 26;
  return (
    <svg viewBox={`0 0 ${W} ${rows.length * rh + 6}`} role="img" aria-label={label} className="chart">
      {rows.map((r, i) => { const x0 = 150, w = (v: number) => (v / max) * (W - x0 - 100); return (
        <g key={r.name} transform={`translate(0 ${i * rh + 3})`}>
          <text x={0} y={15} fontSize="11" fill="var(--text)">{r.name}</text>
          <rect x={x0} y={4} width={w(r.v)} height={14} fill="var(--accent)" rx="2" />
          {r.lo !== undefined && r.hi !== undefined && <g stroke="var(--text)" strokeWidth="1.2"><line x1={x0 + w(r.lo)} x2={x0 + w(r.hi)} y1={11} y2={11} /><line x1={x0 + w(r.lo)} x2={x0 + w(r.lo)} y1={7} y2={15} /><line x1={x0 + w(r.hi)} x2={x0 + w(r.hi)} y1={7} y2={15} /></g>}
          <text x={x0 + w(r.hi ?? r.v) + 5} y={15} fontSize="10.5" fill="var(--text-2)" className="num">{fmt(r.v, 0)} {unit}</text>
        </g>); })}
    </svg>
  );
}

export function EvaluatePage() {
  const [d, setD] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { fetchJson<any>("/api/evaluation").then(setD).catch((e) => setErr(String(e))); }, []);
  if (err) return <ErrorBox title="Evaluation" msg={err} />;
  if (!d) return <Loading what="evaluation results" />;
  const f = d.fireline, b = d.blackout_ops, l = d.blackout_loco;
  return (
    <div className="eval">
      <Panel title={f ? `FIRELINE: ${f.n_scenarios_main} scenarios, same random numbers for every strategy` : "FIRELINE"}>
        {!f ? <p>Not run yet: <code>python tasks.py simulate-eval</code></p> : <>
          <Bars label="Mean burned cells by strategy with 95% bootstrap interval" unit="cells" rows={["S0", "S1", "S3", "S4"].map((k) => ({ name: NAMES[k], v: f.summary[k].burned_cells.mean, lo: f.summary[k].burned_cells.ci95[0], hi: f.summary[k].burned_cells.ci95[1] }))} />
          <table className="tbl small"><caption>Paired differences in burned cells (negative = first is better)</caption><thead><tr><th>Comparison</th><th>Mean diff [95% CI]</th><th>Holm p</th><th>W/T/L</th></tr></thead><tbody>
            {f.paired.filter((r: any) => r.metric === "burned_cells").map((r: any) => <tr key={r.a + r.b}><td>{NAMES[r.a]} vs {NAMES[r.b]}</td><td className="num">{fmt(r.mean_diff, 0)} [{fmt(r.ci95[0], 0)}, {fmt(r.ci95[1], 0)}]</td><td className="num">{r.p_holm < 0.001 ? "<0.001" : fmt(r.p_holm, 3)}</td><td className="num">{r.wins}/{r.ties}/{r.losses}</td></tr>)}</tbody></table>
          <table className="tbl small"><caption>Other KPIs (means)</caption><thead><tr><th>Strategy</th><th>Fire out by step 72</th><th>Peak burning</th><th>Units lost</th><th>Decision time</th></tr></thead><tbody>
            {["S0", "S1", "S3", "S4"].map((k) => { const s = f.summary[k]; return <tr key={k}><td>{NAMES[k]}</td><td className="num">{s.containment_rate.k}/{s.containment_rate.n}</td><td className="num">{fmt(s.peak_active_cells.mean, 0)}</td><td className="num">{fmt(s.safety_violations.mean, 2)}</td><td className="num">{fmt(s.decision_ms_mean.mean, 0)} ms</td></tr>; })}</tbody></table>
          <p className="small muted">Non-wins: Threat + Hungarian loses about 1.5 units per run; predictive is worse than Hungarian in {f.paired.find((r: any) => r.a === "S4" && r.b === "S3" && r.metric === "burned_cells")?.losses} of {f.n_scenarios_main} scenarios; most fires are not put out by any strategy with 7 units. Scenario terrain is real; ignition, depot, asset values and fleet are assumptions.</p></>}
      </Panel>
      {f && <Panel title="Ablations and fleet size (first 40 scenarios)">
        <Bars label="Ablation of the predictive planner" unit="cells" rows={Object.keys(f.ablation_summary).map((k) => ({ name: NAMES[k] ?? k, v: f.ablation_summary[k].burned_cells.mean, lo: f.ablation_summary[k].burned_cells.ci95[0], hi: f.ablation_summary[k].burned_cells.ci95[1] }))} />
        <p className="small muted">None of the removed parts of the predictive planner changes the result detectably (Holm p ≥ 0.84); the gain over Threat + Hungarian comes from scoring whole plans on the forecast ensemble.</p>
        <table className="tbl small"><caption>Mean burned cells by fleet size</caption><thead><tr><th>Fleet</th>{["S0", "S1", "S3", "S4"].map((k) => <th key={k}>{NAMES[k]}</th>)}</tr></thead><tbody>
          {["small", "default", "large"].map((fl) => <tr key={fl}><td>{fl}</td>{["S0", "S1", "S3", "S4"].map((k) => <td key={k} className="num">{fmt(f.fleet_sensitivity[fl][k].burned_cells.mean, 0)}</td>)}</tr>)}</tbody></table>
        <p className="small muted">Greedy nearest gains nothing from a larger fleet: every unit chases the same cell.</p>
      </Panel>}
      {l && <Panel title="BLACKOUT: state estimation on CAL01 (held out, leave one checkpoint out)">
        <table className="tbl small"><thead><tr><th>System</th><th>Sum of 4 Brier scores (lower is better)</th></tr></thead><tbody>
          {[["Persistence", l.baselines?.persistence], ["Sensors only (fitted)", l.baselines?.sensors_only_fitted], ["Physics-only prior", l.physics_only], ["Fused estimate", l.heldout_fused]].map(([n, v]: any) => {
            const m = v?.mean ?? v?.heldout?.mean; const s = m ? Object.values(m).reduce((a: number, x: any) => a + x.brier, 0) as number : NaN; return <tr key={n}><td>{n}</td><td className="num">{fmt(s, 4)}</td></tr>; })}</tbody></table>
        <p className="small muted">Held out means the checkpoint being scored was not used to fit anything for that prediction. Parameters of the simulator were fitted on CAL01; the BLIND scenarios were never used for any choice and have no truth.</p>
      </Panel>}
      {b && <Panel title="BLACKOUT: dispatch decisions on CAL01 (model-based counterfactual, 100 decisions)">
        <Bars label="Expected new affected cells in 12 steps" unit="cells" rows={Object.entries(b.per_strategy).map(([k, v]: any) => ({ name: k.replace(/ \(.*\)/, ""), v: v.new_cells_mean, lo: v.ci95[0], hi: v.ci95[1] }))} />
        <table className="tbl small"><thead><tr><th>Strategy</th><th>Reduction vs no response</th><th>Units lost</th></tr></thead><tbody>
          {Object.entries(b.per_strategy).map(([k, v]: any) => <tr key={k}><td>{k}</td><td className="num">{fmt(v.reduction_pct, 2)}%</td><td className="num">{fmt(v.safety_violations_mean, 2)}</td></tr>)}</tbody></table>
        <p className="small muted">Single dispatch against one realised fire, scored by simulating futures from the true state: the absolute gains are small, and the uncertainty-aware planner is not significantly better than greedy on the estimate. This is a model expectation, not a measured outcome.</p>
      </Panel>}
    </div>
  );
}
