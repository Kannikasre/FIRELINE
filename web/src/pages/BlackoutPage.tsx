import { useEffect, useRef, useState } from "react";
import { Scene3D, type SceneHandle } from "../components/Scene3D";
import { ErrorBox, Loading, Panel, fmt } from "../components/ui";
import { decodeU8, fetchJson, loadCoreMeta, type CoreMeta } from "../lib/core";

const CPS = [18, 30, 42, 54, 66];
const LAYERS: Record<string, { label: string; rgb: [number, number, number] }> = {
  p_burning_now: { label: "Burning now", rgb: [1, 0.35, 0.05] }, p_affected_now: { label: "Affected now (burning or burnt)", rgb: [0.8, 0.1, 0.1] },
  p_new_affected_3: { label: "Newly affected in next 3 steps", rgb: [0.95, 0.75, 0.1] }, p_new_affected_6: { label: "Newly affected in next 6 steps", rgb: [0.7, 0.3, 0.95] },
};

function WindChart({ deg, shifts, cutoff }: { deg: number[]; shifts: any[]; cutoff: number }) {
  const W = 300, H = 90, x = (i: number) => 8 + (i / 71) * (W - 16), y = (d: number) => H - 6 - (d / 360) * (H - 12);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Estimated wind direction over time with detected shifts" className="chart">
      <rect x={x(0)} y={4} width={x(cutoff) - x(0)} height={H - 8} fill="var(--accent-soft)" />
      {[0, 90, 180, 270, 360].map((d) => <g key={d}><line x1={8} x2={W - 8} y1={y(d)} y2={y(d)} stroke="var(--border)" /><text x={0} y={y(d) + 3} fontSize="7" fill="var(--text-2)">{d}</text></g>)}
      <polyline fill="none" stroke="var(--accent)" strokeWidth="1.5" points={deg.map((d, i) => `${x(i)},${y(((d % 360) + 360) % 360)}`).join(" ")} />
      {shifts.map((s, i) => <g key={i}><line x1={x(s.detected_at_event_step)} x2={x(s.detected_at_event_step)} y1={4} y2={H - 4} stroke="var(--critical)" strokeDasharray="3 2" /><text x={x(s.detected_at_event_step) + 2} y={12} fontSize="7" fill="var(--critical)">shift</text></g>)}
      <text x={W - 8} y={H - 1} textAnchor="end" fontSize="7" fill="var(--text-2)">step 0–71; shaded = data available at this checkpoint</text>
    </svg>
  );
}

export function BlackoutPage() {
  const [meta, setMeta] = useState<CoreMeta | null>(null);
  const [scn, setScn] = useState("BLIND01");
  const [cp, setCp] = useState(30);
  const [layer, setLayer] = useState("p_affected_now");
  const [sensors, setSensors] = useState(true);
  const [truth, setTruth] = useState(false);
  const [data, setData] = useState<any>(null);
  const [err, setErr] = useState<string | null>(null);
  const [plan, setPlan] = useState<string>("B3 uncertainty-aware predictive");
  const [loading, setLoading] = useState(false);
  const mine = scn === "YOURS";
  const [dsList, setDsList] = useState<any[]>([]);
  const [tds, setTds] = useState(""); const [wds, setWds] = useState("");
  const [tInfo, setTInfo] = useState<any>(null);
  const [scId, setScId] = useState(""); const [ign, setIgn] = useState<[number, number]>([31, 31]); const [ccut, setCcut] = useState(30);
  const scene = useRef<SceneHandle>(null);
  useEffect(() => { loadCoreMeta().then(setMeta).catch((e) => setErr(String(e))); }, []);
  useEffect(() => { if (new URLSearchParams(location.search).get("custom")) setScn("YOURS"); }, []);
  useEffect(() => { if (mine) fetchJson<any[]>("/api/data/datasets").then((l) => { setDsList(l); const pref = (r: string) => { const x = l.filter((d) => d.role === r); const up = x.filter((d) => d.tags?.includes("UPLOADED")); return (up.length ? up : x).slice(-1)[0]?.id ?? ""; }; if (!tds) setTds(pref("thermal")); if (!wds) setWds(pref("weather")); }).catch((e) => setErr(String(e))); }, [mine]);
  useEffect(() => {
    if (!mine || !tds) return;
    fetchJson<any>(`/api/blackout-custom/describe?ds=${tds}&role=thermal`).then((d) => { setTInfo(d); setErr(null); if (d.scenarios?.length) setScId(d.scenarios[0]); if (d.available_step_range) setCcut(Math.min(d.available_step_range[1], Math.max(d.available_step_range[0], 30))); }).catch((e) => setErr(String(e)));
  }, [mine, tds]);
  const runMine = () => {
    setLoading(true); setErr(null);
    fetchJson<any>("/api/blackout-custom/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ thermal_ds: tds, weather_ds: wds, scenario_id: scId || null, cutoff: ccut, ignition: ign }) })
      .then((d) => { setData({ ...d, scenario: "YOURS", checkpoint: ccut }); setCp(ccut); }).catch((e) => setErr(String(e))).finally(() => setLoading(false));
  };
  useEffect(() => {
    if (mine) return;
    setLoading(true);
    fetchJson<any>(`/api/blackout/${scn}/${cp}`).then((d) => { setData(d); setErr(null); }).catch((e) => setErr(String(e))).finally(() => setLoading(false));
  }, [scn, cp, mine]);
  useEffect(() => {
    if (!data || !scene.current) return;
    const h = scene.current;
    h.setState(null); h.setUnits([], null); h.setValue(null);
    const q = decodeU8(data.layers[layer]); const f = new Float32Array(4096); for (let i = 0; i < 4096; i++) f[i] = q[i] / 255;
    if (truth && data.truth) {
      const a = decodeU8(data.truth.affected_b64), b = decodeU8(data.truth.burning_b64);
      const st = new Uint8Array(4096); for (let i = 0; i < 4096; i++) st[i] = b[i] ? 1 : a[i] ? 2 : 0; h.setState(st); h.setOverlay(null, [0, 0, 0]);
    } else h.setOverlay(f, LAYERS[layer].rgb, 1.2);
    h.setMarkers(sensors ? data.sensors.recent.map((s: any) => ({ r: Math.floor(s.cell / 64), c: s.cell % 64, v: s.v })) : []);
    const rec = data.plans?.[0]?.strategies?.[plan];
    h.setTargets(rec ? rec.assignments.filter((a: any) => a.target).map((a: any) => ({ r: a.target[0], c: a.target[1] })) : []);
    const w = data.wind; h.setWind(w.deg[cp], w.speed[cp]);
  }, [data, layer, sensors, truth, plan, cp]);
  useEffect(() => { if (scn !== "CAL01") setTruth(false); }, [scn]);
  if (err && !data && !mine) return <ErrorBox title="Blackout view" msg={err} />;
  if (!meta) return <Loading what="terrain" />;
  const rec = mine ? null : data?.plans?.[0];
  return (
    <div className="cmd">
      <div className="cmd-stage">
        <Scene3D ref={scene} meta={meta} label="3D map of forecast fire probability from incomplete sensor data" />
        <div className="hud top-left"><div className="hud-clock">checkpoint {cp}</div><div className="small">{mine ? "your data" : scn} · only packets available by step {cp}</div>{loading && <div className="small">loading…</div>}</div>
        <div className="hud top-right small">{truth ? <span className="badge synthetic">SHOWING TRUTH (CAL01 evaluation only)</span> : <span className="badge ok">FORECAST — no truth used</span>}</div>
        <div className="hud bottom-right small legend-3d">
          <span style={{ background: `rgb(${LAYERS[layer].rgb.map((v) => v * 255).join(",")})` }} />{LAYERS[layer].label} (stronger = more likely)
          {sensors && <><span style={{ background: "#33d9ff" }} />cool reading <span style={{ background: "#ff5c33" }} />hot reading</>}
        </div>
      </div>
      <aside className="cmd-side" aria-label="Blackout controls">
        <Panel title="Scenario and checkpoint">
          <div className="row wrap" role="radiogroup" aria-label="Scenario">{["CAL01", "BLIND01", "BLIND02", "YOURS"].map((s) => <button key={s} role="radio" aria-checked={scn === s} className={`btn ${scn === s ? "primary" : ""}`} onClick={() => setScn(s)}>{s}</button>)}</div>
          {mine && <div className="custom">
            <label className="field">Thermal packets<select value={tds} onChange={(e) => setTds(e.target.value)}><option value="">choose…</option>{dsList.filter((d) => d.role === "thermal").map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></label>
            <label className="field">Weather packets<select value={wds} onChange={(e) => setWds(e.target.value)}><option value="">choose…</option>{dsList.filter((d) => d.role === "weather").map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}</select></label>
            {tInfo?.scenarios && <label className="field">Scenario in file<select value={scId} onChange={(e) => setScId(e.target.value)}>{tInfo.scenarios.map((x: string) => <option key={x}>{x}</option>)}</select></label>}
            <div className="row wrap"><label className="field grow">Ignition row<input type="number" min={0} max={63} value={ign[0]} onChange={(e) => setIgn([Number(e.target.value), ign[1]])} /></label>
              <label className="field grow">column<input type="number" min={0} max={63} value={ign[1]} onChange={(e) => setIgn([ign[0], Number(e.target.value)])} /></label></div>
            <label className="field">Forecast at step <span className="num">{ccut}</span><input type="range" min={tInfo?.available_step_range?.[0] ?? 0} max={tInfo?.available_step_range?.[1] ?? 72} value={ccut} onChange={(e) => setCcut(Number(e.target.value))} aria-label="Cutoff step" /></label>
            <button className="btn primary" disabled={!tds || !wds || loading} onClick={runMine}>{loading ? "Estimating…" : "Estimate the fire from my packets"}</button>
            {tInfo?.warning && <p className="small">{tInfo.warning}</p>}
            {err && <ErrorBox title="Could not run" msg={err} />}
            <p className="small muted">{data?.caveat ?? "Upload thermal and weather packet files on the Data page first. Only packets that had arrived by the chosen step are used."}</p>
            {data?.cleaning && <dl className="kv small"><dt>Thermal rows in file</dt><dd className="num">{data.cleaning.thermal.rows_in_file.toLocaleString()}</dd><dt>Available by step</dt><dd className="num">{data.cleaning.thermal.rows_available.toLocaleString()}</dd><dt>Withheld as future</dt><dd className="num">{data.cleaning.thermal.withheld_as_future.toLocaleString()}</dd></dl>}
          </div>}
          <p className="small muted">{mine ? "Your data: the forecast is made only from the packets you uploaded." : scn === "CAL01" ? "Calibration scenario: forecasts shown are held-out (leave-one-checkpoint-out) predictions; truth can be shown for comparison." : "Blind scenario: no truth exists. Everything shown is a prediction or a model expectation."}</p>
          {!mine && <><label className="field">Checkpoint (step) <span className="num">{cp} · {cp * 10} min</span><input type="range" min={0} max={4} value={CPS.indexOf(cp)} onChange={(e) => setCp(CPS[Number(e.target.value)])} aria-label="Checkpoint" /></label>
          <div className="row wrap">{CPS.map((c) => <button key={c} className={`btn ${c === cp ? "primary" : ""}`} onClick={() => setCp(c)}>{c}</button>)}</div></>}
        </Panel>
        <Panel title="Layers">
          <div role="radiogroup" aria-label="Probability layer">{Object.entries(LAYERS).map(([k, v]) => <label key={k} className="check"><input type="radio" name="layer" checked={layer === k} onChange={() => setLayer(k)} />{v.label}</label>)}</div>
          <label className="check"><input type="checkbox" checked={sensors} onChange={(e) => setSensors(e.target.checked)} />Sensor readings from the last 2 steps</label>
          <label className="check"><input type="checkbox" disabled={scn !== "CAL01" || mine} checked={truth} onChange={(e) => setTruth(e.target.checked)} />Show CAL01 truth instead (comparison only)</label>
          {data && <dl className="kv small"><dt>Packets usable</dt><dd className="num">{data.sensors.n_packets_available.toLocaleString()}</dd>
            <dt>Rule</dt><dd>{data.sensors.rule}</dd>
            <dt>Expected burning cells</dt><dd className="num">{fmt(data.expected.p_burning_now, 0)}</dd><dt>Expected affected cells</dt><dd className="num">{fmt(data.expected.p_affected_now, 0)}</dd>
            <dt>Expected new in 6 steps</dt><dd className="num">{fmt(data.expected.p_new_affected_6, 0)}</dd></dl>}
        </Panel>
        {data && <Panel title="Wind estimate">
          <WindChart deg={data.wind.deg} shifts={data.wind.shifts_detected} cutoff={cp} />
          <p className="small">{data.wind.shifts_detected.length ? `Detected shifts at steps ${data.wind.shifts_detected.map((s: any) => s.detected_at_event_step).join(", ")} (more than 45° change). ` : "No shift detected yet. "}Now: from <span className="num">{Math.round(data.wind.deg[cp])}°</span> at <span className="num">{fmt(data.wind.speed[cp], 1)} m/s</span> (± {fmt(data.wind.deg_sd[cp], 0)}°).</p>
        </Panel>}
        <Panel title="Dispatch plans">
          {rec ? <>
            <label className="field">Planner<select value={plan} onChange={(e) => setPlan(e.target.value)}>{Object.keys(rec.strategies).map((k) => <option key={k}>{k}</option>)}</select></label>
            <p className="small">Expected new affected cells in 12 steps with no response: <span className="num">{fmt(rec.expected_new_cells_no_response, 0)}</span>. With this plan, avoided: <span className="num">{fmt(rec.strategies[plan]?.expected_avoided_cells ?? 0, 1)}</span>. Model expectation under the estimator's own beliefs, not a measured outcome.</p>
            <table className="tbl small"><thead><tr><th>Unit</th><th>Order</th><th>Target</th></tr></thead><tbody>
              {rec.strategies[plan]?.assignments.map((a: any) => <tr key={a.unit}><td>{a.unit}</td><td>{a.kind}</td><td className="num">{a.target ? `(${a.target[0]}, ${a.target[1]})` : "–"}</td></tr>)}</tbody></table>
            <p className="small muted">Targets are ringed on the map. Depot at ({rec.depot.join(", ")}).</p></>
            : <p className="small muted">Plans are precomputed for the blind scenarios (reports/evaluation/blind_plans.json). For CAL01 see the Evaluate page.</p>}
        </Panel>
      </aside>
    </div>
  );
}
