import { useRef, useState } from "react";
import { Redo2, Undo2, Download, Upload } from "lucide-react";
import { useApp } from "../state/ScenarioContext";
import { MapCanvas } from "../components/MapCanvas";
import { Empty, ErrorBox, FuelLegend, Loading, Panel, SyntheticBadge, download } from "../components/ui";
import { bytes } from "../lib/decode";
import { fromYaml, toYaml } from "../lib/yaml";

const EVENTS: [string, string, number][] = [["wind_shift", "Wind shift (+120°)", 12], ["wind_ramp", "Wind rises to 1.8×", 12], ["moisture_drop", "Moisture drop (RH −12 points)", 10], ["gust", "Gust (+6 m/s for 1 h)", 12]];

export function ScenarioPage() {
  const { scenario, scenarioError, scenarioLoading, params, setParams, undo, redo, canUndo, canRedo, meta } = useApp();
  const [msg, setMsg] = useState<string | null>(null);
  const file = useRef<HTMLInputElement>(null);
  if (scenarioError && !scenario) return <ErrorBox title="Scenario could not be built" msg={scenarioError} />;
  if (!scenario || !meta) return <Loading what="scenario" />;
  const fuel = bytes(scenario.fuel_b64);
  const fleet = params.fleet ?? scenario.composition;
  const total = Object.values(fleet).reduce((a, b) => a + b, 0);
  const wsErr = params.wind_speed < 0 || params.wind_speed > 30 ? "Wind speed must be 0 to 30 m/s" : null;
  const rhErr = params.rh < 5 || params.rh > 100 ? "Relative humidity must be 5 to 100 %" : null;
  const fleetErr = total < 1 ? "At least one unit is needed" : null;
  const igns = scenario.ignitions;
  const W = 560, H = 120;
  const n = scenario.weather.wind_speed.length;
  const maxWs = Math.max(...scenario.weather.wind_speed, 1) * 1.15;
  const x = (k: number) => 36 + (k / (n - 1)) * (W - 48);
  const toggleIgnition = (r: number, c: number) => {
    if (fuel[r * 64 + c] === 0) { setMsg("That cell is water or non-fuel; choose a burnable cell."); return; }
    setMsg(null);
    const has = igns.some(([a, b]) => a === r && b === c);
    const next = has ? igns.filter(([a, b]) => !(a === r && b === c)) : [...igns, [r, c] as [number, number]];
    if (next.length < 1 || next.length > 5) { setMsg("A scenario needs 1 to 5 ignition points."); return; }
    setParams({ ...params, ignitions: next });
  };
  const set = (patch: Partial<typeof params>) => setParams({ ...params, ...patch });
  return (
    <div>
      <div className="page-head">
        <div><h1>Scenario</h1><p>Terrain is generated from the seed. Click the map to add or remove an ignition point. Changes are kept in the page address, so a scenario can be shared as a link.</p></div>
        <div className="row">
          <SyntheticBadge />
          <button className="btn icon" aria-label="Undo" title="Undo" disabled={!canUndo} onClick={undo}><Undo2 size={14} aria-hidden="true" /></button>
          <button className="btn icon" aria-label="Redo" title="Redo" disabled={!canRedo} onClick={redo}><Redo2 size={14} aria-hidden="true" /></button>
          <button className="btn" onClick={() => download("scenario.yaml", toYaml({ ...params, ignitions: igns, fleet }), "text/yaml")}><Download size={14} aria-hidden="true" />Save YAML</button>
          <button className="btn" onClick={() => file.current?.click()}><Upload size={14} aria-hidden="true" />Load YAML</button>
          <input ref={file} type="file" accept=".yaml,.yml" hidden onChange={async (e) => {
            const f = e.target.files?.[0]; if (!f) return;
            try { setParams(fromYaml(await f.text())); setMsg(null); } catch (er) { setMsg(`Could not read the scenario file: ${(er as Error).message}`); }
            e.target.value = "";
          }} />
        </div>
      </div>
      {msg && <div className="error" role="alert" style={{ marginBottom: 12 }}>{msg}</div>}
      {scenarioError && <ErrorBox title="Scenario could not be built" msg={scenarioError} />}
      <div className="grid" style={{ gridTemplateColumns: "minmax(0, 520px) minmax(0, 1fr)", alignItems: "start" }}>
        <div>
          <MapCanvas title="Terrain and fuel" scenario={scenario} onSelect={(s) => s.cell && toggleIgnition(s.cell[0], s.cell[1])} ariaLabel={`Scenario map with ${igns.length} ignition points. Click a cell to add or remove an ignition.`} />
          <div style={{ marginTop: 12 }}><FuelLegend state={false} /></div>
          {scenarioLoading && <Loading what="scenario" />}
        </div>
        <div className="grid">
          <Panel title="Weather and ignition" id="wx">
            <div className="grid" style={{ gridTemplateColumns: "repeat(4, minmax(0, 1fr))" }}>
              <label className={`field ${wsErr ? "invalid" : ""}`}>Wind speed (m/s)<input type="number" step={0.5} value={params.wind_speed} onChange={(e) => set({ wind_speed: Number(e.target.value) })} aria-invalid={!!wsErr} />{wsErr && <span className="err">{wsErr}</span>}</label>
              <label className="field">Wind from (°)<input type="number" min={0} max={359} value={params.wind_from ?? scenario.weather.wind_from[0]} onChange={(e) => set({ wind_from: Number(e.target.value) })} /></label>
              <label className={`field ${rhErr ? "invalid" : ""}`}>Humidity (%)<input type="number" value={params.rh} onChange={(e) => set({ rh: Number(e.target.value) })} aria-invalid={!!rhErr} />{rhErr && <span className="err">{rhErr}</span>}</label>
              <label className="field">Seed<input type="number" min={0} value={params.seed} onChange={(e) => set({ seed: Math.max(0, Math.floor(Number(e.target.value))), ignitions: null })} /></label>
            </div>
            <p className="small muted" style={{ marginTop: 8 }}>Ignition points: {igns.map(([r, c]) => `r${r} c${c}`).join(", ")}. {params.ignitions ? "" : "Placed by the seed; click the map to choose your own."}</p>
          </Panel>
          <Panel title="Weather timeline and scripted events" id="tl">
            <svg className="chart" viewBox={`0 0 ${W} ${H}`} width="100%" role="img" aria-label="Wind speed over the simulated period with scripted event markers">
              <g className="axis"><line x1={36} x2={W - 12} y1={H - 24} y2={H - 24} /><line x1={36} x2={36} y1={8} y2={H - 24} /></g>
              <polyline fill="none" stroke="var(--accent)" strokeWidth="2" points={scenario.weather.wind_speed.map((v, k) => `${x(k)},${8 + (1 - v / maxWs) * (H - 32)}`).join(" ")} />
              {[0, 0.5, 1].map((t) => <text key={t} x={32} y={8 + (1 - t) * (H - 32) + 3} textAnchor="end">{(t * maxWs).toFixed(0)}{t === 1 ? " m/s" : ""}</text>)}
              <text x={36} y={H - 8}>0 h</text><text x={W - 12} y={H - 8} textAnchor="end">{(((n - 1) * scenario.step_minutes) / 60).toFixed(1)} h</text>
              {EVENTS.filter(([k]) => params.events.includes(k)).map(([k, , s]) => (<g key={k}><line x1={x(s)} x2={x(s)} y1={6} y2={H - 24} stroke="var(--warning)" strokeDasharray="3 3" /><text x={x(s) + 3} y={16} style={{ fill: "var(--warning)" }}>{k.replace("_", " ")}</text></g>))}
            </svg>
            <div className="grid" style={{ gridTemplateColumns: "1fr 1fr", marginTop: 8 }}>
              {EVENTS.map(([k, label, s]) => (
                <label key={k} className="row small" style={{ gap: 6 }}>
                  <input type="checkbox" checked={params.events.includes(k)} onChange={(e) => set({ events: e.target.checked ? [...params.events, k] : params.events.filter((v) => v !== k) })} />{label} <span className="muted">at {(s * scenario.step_minutes) / 60 < 1 ? `${s * scenario.step_minutes} min` : `${((s * scenario.step_minutes) / 60).toFixed(1)} h`}</span>
                </label>
              ))}
            </div>
          </Panel>
          <Panel title={`Fleet (${total} units)`} id="fleet">
            {fleetErr && <p className="err small" role="alert" style={{ color: "var(--critical)" }}>{fleetErr}</p>}
            <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
              <thead><tr><th>Type</th><th className="num">Count</th><th className="num">Speed (cells/step)</th><th className="num">Cells per action</th><th className="num">Range (cells)</th><th className="num">Cooldown (steps)</th><th className="num">Tank</th></tr></thead>
              <tbody>{meta.unit_types.map((t) => { const sp = meta.unit_specs[t]; return (
                <tr key={t}><td>{t}</td>
                  <td className="num"><input type="number" min={0} max={12} aria-label={`${t} count`} style={{ width: 56, height: 26 }} value={fleet[t] ?? 0} onChange={(e) => set({ fleet: { ...fleet, [t]: Math.max(0, Math.min(12, Number(e.target.value))) } })} /></td>
                  <td className="num">{sp.speed}</td><td className="num">{sp.capacity}</td><td className="num">{sp.range}</td><td className="num">{sp.cooldown}</td><td className="num">{sp.tank || "–"}</td></tr>); })}</tbody>
            </table></div>
            <p className="small muted" style={{ marginTop: 8 }}>Unit parameters are assumptions for a simulated fleet. Limit: 12 units per type. Dozers cut firebreaks and carry no water.</p>
          </Panel>
          {!igns.length && <Empty title="No ignition points">Click the map to place one.</Empty>}
        </div>
      </div>
    </div>
  );
}
