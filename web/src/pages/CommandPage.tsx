import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play, RotateCcw, SkipForward, Flame, Wind, Crosshair, Hand, Trophy } from "lucide-react";
import { Scene3D, type SceneHandle } from "../components/Scene3D";
import { ErrorBox, Loading, Panel, fmt, clock } from "../components/ui";
import { decodeF32, fetchJson, loadCoreMeta, parseFrame, wsUrl, type CoreFrame, type CoreMeta } from "../lib/core";

type Tool = "inspect" | "ignite" | "order" | "break";
const FLEETS: Record<string, Record<string, number> | null> = { default: null, small: { crew: 2, engine: 1 }, large: { crew: 6, engine: 4, dozer: 2, helicopter: 2 } };
const STATUS_COL: Record<string, string> = { moving: "var(--accent)", acting: "var(--critical)", refilling: "var(--success)", idle: "var(--text-2)", cooling: "var(--warning)" };

export function CommandPage() {
  const terrain = new URLSearchParams(location.search).get("terrain");
  const [meta, setMeta] = useState<CoreMeta | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [seed, setSeed] = useState(() => Number(new URLSearchParams(location.search).get("seed") ?? 7));
  const [strategy, setStrategy] = useState("S4");
  const [fleet, setFleet] = useState("default");
  const [frame, setFrame] = useState<CoreFrame | null>(null);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(4);
  const [tool, setTool] = useState<Tool>("inspect");
  const [selected, setSelected] = useState<number | null>(null);
  const [hover, setHover] = useState<[number, number] | null>(null);
  const [windSpeed, setWindSpeed] = useState(8);
  const [windDeg, setWindDeg] = useState(270);
  const [bench, setBench] = useState<Record<string, any> | null>(null);
  const [benching, setBenching] = useState(false);
  const scene = useRef<SceneHandle>(null);
  const ws = useRef<WebSocket | null>(null);
  const stateRef = useRef<Uint8Array | null>(null);
  const valueRef = useRef<Float32Array | null>(null);
  const [showAssets, setShowAssets] = useState(true);

  useEffect(() => { loadCoreMeta(terrain).then(setMeta).catch((e) => setErr(String(e))); }, []);

  const send = useCallback((m: object) => { if (ws.current?.readyState === WebSocket.OPEN) ws.current.send(JSON.stringify(m)); }, []);

  const start = useCallback(async (s: number, strat: string, fl: string) => {
    ws.current?.close(); setPlaying(false); setBench(null); setSelected(null);
    try {
      const r = await fetchJson<any>("/api/core/sessions", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ seed: s, strategy: strat, fleet: FLEETS[fl], terrain_run: terrain }) });
      valueRef.current = decodeF32(r.value_b64); scene.current?.setValue(showAssets ? valueRef.current : null);
      setWindSpeed(Math.round(r.wind.speed)); setWindDeg(Math.round(r.wind.from_deg));
      const sock = new WebSocket(wsUrl(`/ws/core/${r.id}`)); sock.binaryType = "arraybuffer"; ws.current = sock;
      sock.onmessage = (ev) => {
        if (typeof ev.data === "string") return;
        const { frame: f, state } = parseFrame(ev.data as ArrayBuffer);
        stateRef.current = state; scene.current?.setState(state); scene.current?.setUnits(f.units, f.depot); scene.current?.setWind(f.wind.from_deg, f.wind.speed);
        scene.current?.setTargets(f.units.filter((u) => u.target && !u.lost).map((u) => ({ r: u.target![0], c: u.target![1] })));
        setFrame(f); if (f.done) setPlaying(false);
      };
      sock.onerror = () => setErr("The simulation connection failed. Is the backend running?");
    } catch (e) { setErr(String(e)); }
  }, [showAssets]);

  useEffect(() => { if (meta) start(seed, strategy, fleet); return () => ws.current?.close(); /* eslint-disable-next-line */ }, [meta, seed, fleet]);
  useEffect(() => { scene.current?.setValue(showAssets ? valueRef.current : null); }, [showAssets]);
  useEffect(() => { send({ cmd: "speed", value: speed }); }, [speed, send]);

  const toggle = () => { send({ cmd: playing ? "pause" : "play" }); setPlaying(!playing); };
  const pick = (r: number, c: number, unit: number | null) => {
    if (tool === "ignite") { send({ cmd: "ignite", r, c }); return; }
    if (unit !== null && (tool === "inspect" || tool === "order" || tool === "break")) { setSelected(unit); return; }
    if ((tool === "order" || tool === "break") && selected !== null) send({ cmd: "unit", id: selected, r, c, kind: tool === "break" ? "break" : "attack" });
  };
  const sel = frame?.units.find((u) => u.id === selected) ?? null;
  const cell = hover && meta ? hover : null;
  const run = async (key: string) => {
    setBenching(true);
    try { const r = await fetchJson<any>("/api/core/benchmark", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ seed, strategy: key, fleet: FLEETS[fleet] }) }); setBench((b) => ({ ...b, [key]: r })); }
    catch (e) { setErr(String(e)); } finally { setBenching(false); }
  };
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (/INPUT|SELECT|TEXTAREA/.test((e.target as HTMLElement).tagName)) return;
      if (e.key === " ") { e.preventDefault(); toggle(); } else if (e.key === "ArrowRight") send({ cmd: "step" });
    };
    window.addEventListener("keydown", k); return () => window.removeEventListener("keydown", k);
  });
  const kpi = frame?.kpi;
  const score = useMemo(() => (kpi ? Math.max(0, Math.round(1000 - kpi.burned_cells / 4 - kpi.units_lost * 60)) : 0), [kpi]);
  if (err) return <ErrorBox title="Command view" msg={err} />;
  if (!meta) return <Loading what="terrain" />;

  return (
    <div className="cmd">
      <div className="cmd-stage">
        <Scene3D ref={scene} meta={meta} onPick={pick} hover={(r, c) => setHover([r, c])} selectedUnit={selected} label="3D fire command map: terrain, fire, units" />
        <div className="hud top-left" role="status" aria-live="polite">
          <div className="hud-clock">{clock(frame?.minutes ?? 0)}</div>
          <div className="small">{terrain ? <span className="badge ok">YOUR TERRAIN</span> : null} step {frame?.t ?? 0} · {frame?.scenario} · seed {seed}</div>
          {frame?.kpi.contained && <div className="badge ok">FIRE OUT</div>}
          {frame?.done && !frame.kpi.contained && <div className="badge synthetic">TIME LIMIT</div>}
        </div>
        <div className="hud top-right">
          <div className="kpi"><span>{fmt(kpi?.burned_ha ?? 0, 0)}</span>ha burned</div>
          <div className="kpi"><span>{kpi?.active ?? 0}</span>burning cells</div>
          <div className="kpi"><span>{kpi?.units_lost ?? 0}</span>units lost</div>
          <div className="kpi score"><span>{score}</span>score</div>
        </div>
        {cell && <div className="hud bottom-left small">row {cell[0]} · col {cell[1]} · elev {meta.elevation[cell[0] * 64 + cell[1]].toFixed(0)} · fuel {meta.fuel[cell[0] * 64 + cell[1]].toFixed(2)} · {["rock", "grass", "shrub", "forest"][meta.cover[cell[0] * 64 + cell[1]]] ?? "?"}</div>}
        <div className="hud bottom-right small legend-3d">
          <span style={{ background: "#ff7a1a" }} />burning <span style={{ background: "#1a1a1c" }} />burnt <span style={{ background: "#3aa9d6" }} />treated <span style={{ background: "#e8c34a" }} />high-value area
        </div>
      </div>
      <aside className="cmd-side" aria-label="Controls">
        <Panel title="Simulation">
          <div className="row wrap">
            <button className="btn primary" onClick={toggle} aria-label={playing ? "Pause" : "Play"}>{playing ? <Pause size={16} /> : <Play size={16} />}{playing ? "Pause" : "Play"}</button>
            <button className="btn" onClick={() => send({ cmd: "step" })} aria-label="Step one interval"><SkipForward size={16} />Step</button>
            <button className="btn" onClick={() => { send({ cmd: "reset" }); setPlaying(false); setBench(null); }} aria-label="Reset"><RotateCcw size={16} />Reset</button>
          </div>
          <label className="field">Speed <span className="num">{speed} steps/s</span><input type="range" min={0.5} max={20} step={0.5} value={speed} onChange={(e) => setSpeed(Number(e.target.value))} /></label>
          <label className="field">Strategy
            <select value={strategy} onChange={(e) => { setStrategy(e.target.value); send({ cmd: "strategy", value: e.target.value }); }}>
              {Object.entries(meta.strategies).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
            </select>
          </label>
          <div className="row wrap">
            <label className="field grow">Scenario seed <input type="number" min={0} value={seed} onChange={(e) => setSeed(Math.max(0, Number(e.target.value)))} /></label>
            <button className="btn" onClick={() => setSeed(Math.floor(Math.random() * 900) + 100)}>New scenario</button>
          </div>
          <label className="field">Fleet
            <select value={fleet} onChange={(e) => setFleet(e.target.value)}><option value="default">Default (7 units)</option><option value="small">Small (3 units)</option><option value="large">Large (14 units)</option></select>
          </label>
        </Panel>
        <Panel title="What-if">
          <div className="row wrap tools" role="radiogroup" aria-label="Map tool">
            {([["inspect", "Inspect", Crosshair], ["ignite", "Add ignition", Flame], ["order", "Order unit", Hand], ["break", "Firebreak (dozer)", Hand]] as const).map(([k, l, I]) => (
              <button key={k} role="radio" aria-checked={tool === k} className={`btn ${tool === k ? "primary" : ""}`} onClick={() => setTool(k)}><I size={14} />{l}</button>))}
          </div>
          <p className="small muted">{tool === "ignite" ? "Click a burnable cell to start a new fire there." : tool === "inspect" ? "Click a unit to inspect why it was sent where it is." : "Click a unit, then click a cell to send it there. It stays under your command until released."}</p>
          <div className="field"><label htmlFor="wd"><Wind size={14} /> Wind from <span className="num">{windDeg}°</span> at <span className="num">{windSpeed} m/s</span></label>
            <input id="wd" type="range" min={0} max={359} value={windDeg} onChange={(e) => setWindDeg(Number(e.target.value))} aria-label="Wind direction" />
            <input type="range" min={0} max={16} step={0.5} value={windSpeed} onChange={(e) => setWindSpeed(Number(e.target.value))} aria-label="Wind speed" />
            <button className="btn" onClick={() => send({ cmd: "wind", speed: windSpeed, deg: windDeg })}>Apply wind from now</button></div>
          <label className="check"><input type="checkbox" checked={showAssets} onChange={(e) => setShowAssets(e.target.checked)} />Show high-value areas (stylised, assumed)</label>
        </Panel>
        <Panel title="Units">
          <ul className="units">
            {frame?.units.map((u) => (
              <li key={u.id} className={u.id === selected ? "sel" : ""}>
                <button className="unit-row" onClick={() => setSelected(u.id)} aria-pressed={u.id === selected}>
                  <strong>{u.type} {u.id}</strong>
                  <span style={{ color: u.lost ? "var(--critical)" : STATUS_COL[u.status] }}>{u.lost ? "lost" : u.status}</span>
                  {u.tank_max > 0 && <span className="num small">{u.tank}/{u.tank_max}</span>}{u.manual && <span className="badge">YOU</span>}
                </button>
              </li>))}
          </ul>
          {sel && <div className="why"><h4>{sel.type} {sel.id}: why</h4>
            <p className="small">{sel.reason || "No assignment (holding)."}</p>
            {sel.target && <p className="small num">target ({sel.target[0]}, {sel.target[1]}) · ETA {sel.eta} steps</p>}
            {sel.manual && <button className="btn" onClick={() => send({ cmd: "release", id: sel.id })}>Hand back to {frame?.strategy}</button>}</div>}
          <p className="small muted">Planner decision time: <span className="num">{fmt(frame?.decision_ms ?? 0, 0)} ms</span></p>
        </Panel>
        <Panel title="Challenge: beat the planners">
          <p className="small">Run the same scenario headlessly with each planner (no changes you made) and compare burned area to your run.</p>
          <div className="row wrap">{["S0", "S1", "S3", "S4"].map((k) => <button key={k} className="btn" disabled={benching || !!terrain} onClick={() => run(k)}><Trophy size={14} />{k}</button>)}</div>
          {benching && <Loading what="planner run" />}
          {bench && <table className="tbl small"><thead><tr><th>Run</th><th>Burned cells</th><th>Fire out</th></tr></thead><tbody>
            <tr><td><strong>You / current</strong></td><td className="num">{kpi?.burned_cells}</td><td>{kpi?.contained ? "yes" : "no"}</td></tr>
            {Object.entries(bench).map(([k, r]) => <tr key={k}><td>{meta.strategies[k]}</td><td className="num">{r.burned_cells}</td><td>{r.contained ? "yes" : "no"}</td></tr>)}</tbody></table>}
          <p className="small muted">Score = 1000 − burned cells/4 − 60 per unit lost (a game score, not a scientific metric).</p>
        </Panel>
        <Panel title="Log"><ul className="log small">{frame?.log.length ? frame.log.map((l, i) => <li key={i}>{l}</li>) : <li className="muted">Nothing yet.</li>}</ul></Panel>
      </aside>
    </div>
  );
}
