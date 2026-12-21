import { useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, Pause, Play, SkipBack, SkipForward, PanelRightClose, PanelRightOpen, RefreshCw, SlidersHorizontal } from "lucide-react";
import { useApp } from "../state/ScenarioContext";
import { MapCanvas } from "../components/MapCanvas";
import type { Layers, Selection } from "../components/MapCanvas";
import { Empty, ErrorBox, FuelLegend, Loading, Panel, RampLegend, UnitLegend, clock, fmt } from "../components/ui";
import type { RunResult, ScenarioData, UnitFrame } from "../lib/api";
import { bytes, floats } from "../lib/decode";
import { FUEL_NAMES, STATE_NAMES } from "../lib/palette";

const N4 = 4096;
const LAYER_LABELS: Record<keyof Layers, string> = {
  risk: "Risk overlay", front: "Fire front", suppressed: "Suppressed cells", paths: "Unit paths", targets: "Target lines", buffers: "Safety buffers",
};
const SPEEDS = [1, 2, 4, 8];

function useFrames(r: RunResult | undefined) {
  return useMemo(() => (r ? bytes(r.frames_b64) : null), [r]);
}
const frameAt = (f: Uint8Array | null, i: number) => (f ? f.subarray(i * N4, (i + 1) * N4) : null);

function unitCounts(us: UnitFrame[]) {
  let active = 0, cooling = 0, refilling = 0;
  for (const u of us) {
    if (u.status === "moving" || u.status === "acting") active++;
    else if (u.status === "cooling") cooling++;
    else if (u.status === "refilling") refilling++;
  }
  return { active, cooling, refilling };
}

function Delta({ v, base, lowerBetter = true, d = 0 }: { v: number; base: number; lowerBetter?: boolean; d?: number }) {
  const diff = v - base;
  if (Math.abs(diff) < 0.5 * 10 ** -d) return <span className="chip same" aria-label="same as baseline">= base</span>;
  const good = lowerBetter ? diff < 0 : diff > 0;
  return <span className={`chip ${good ? "good" : "worse"}`} aria-label={`${diff < 0 ? "lower" : "higher"} than baseline by ${fmt(Math.abs(diff), d)}`}>{diff > 0 ? "+" : "−"}{fmt(Math.abs(diff), d)} vs base</span>;
}

function KpiStrip({ r, i, bi, f, base, stepMin }: { r: RunResult; i: number; bi: number; f: number; base?: RunResult; stepMin: number }) {
  const s = r.series, b = base?.series;
  const uc = unitCounts(r.units[i] ?? []);
  const cells: [string, React.ReactNode, string][] = [
    ["Burned", <>{fmt(s.burned[i], 0)}{b && <Delta v={s.burned[i]} base={b.burned[bi]} />}</>, "ha"],
    ["Active front", fmt(s.active[i], 0), "cells"],
    ["Units active / cooling / refilling", `${uc.active} / ${uc.cooling} / ${uc.refilling}`, ""],
    ["Water used", <>{fmt(s.water[i], 0)}{b && <Delta v={s.water[i]} base={b.water[bi]} />}</>, "units"],
    ["Distance", <>{fmt(s.travel_m[i] / 1000, 1)}{b && <Delta v={s.travel_m[i] / 1000} base={b.travel_m[bi] / 1000} d={1} />}</>, "km"],
    ["Elapsed", clock(f * stepMin), ""],
  ];
  return (
    <div className="kpis" role="group" aria-label={`${r.label} live indicators`}>
      {cells.map(([l, v, u]) => (<div className="kpi" key={l}><div className="l">{l}</div><div className="v">{v}<span className="u">{u}</span></div></div>))}
    </div>
  );
}

function Inspector({ sc, sel, frames, results, i, risk }: { sc: ScenarioData; sel: Selection; frames: (Uint8Array | null)[]; results: RunResult[]; i: number; risk: Float32Array | null }) {
  const elev = useMemo(() => floats(sc.elevation_b64), [sc]);
  const fuel = useMemo(() => bytes(sc.fuel_b64), [sc]);
  const slope = useMemo(() => floats(sc.slope_b64), [sc]);
  const aspect = useMemo(() => floats(sc.aspect_b64), [sc]);
  const moist = useMemo(() => floats(sc.moisture_b64), [sc]);
  const value = useMemo(() => floats(sc.value_b64), [sc]);
  const unit = sel.unitId !== null ? results.map((r) => r.units[Math.min(i, r.frames - 1)]?.find((u) => u.id === sel.unitId)) : [];
  const u0 = unit.find(Boolean);
  const cell = sel.cell;
  const idx = cell ? cell[0] * 64 + cell[1] : -1;
  const firstFire = (fr: Uint8Array | null) => {
    if (!fr || idx < 0) return null;
    for (let k = 0; k <= Math.min(i, (fr.length / N4) - 1); k++) { const st = fr[k * N4 + idx]; if (st === 1 || st === 2) return k * sc.step_minutes; }
    return null;
  };
  const wi = Math.min(i, sc.weather.wind_speed.length - 1);
  return (
    <div className="grid" style={{ gap: 12 }}>
      {!cell && !u0 && <Empty title="Nothing selected">Click a cell or a unit on either map. Hover shows coordinates.</Empty>}
      {cell && (
        <Panel title={`Cell r${cell[0]} c${cell[1]}`} id="insp-cell">
          <dl className="kv">
            <dt>Fuel</dt><dd>{FUEL_NAMES[fuel[idx]]}</dd>
            <dt>Elevation</dt><dd className="num">{fmt(elev[idx], 0)} m</dd>
            <dt>Slope</dt><dd className="num">{fmt(slope[idx], 1)}°</dd>
            <dt>Aspect</dt><dd className="num">{fmt(aspect[idx], 0)}° (faces)</dd>
            <dt>Dead-fuel moisture (start)</dt><dd className="num">{fmt(moist[idx] * 100, 1)} %</dd>
            <dt>Wind now</dt><dd className="num">{fmt(sc.weather.wind_speed[wi], 1)} m/s from {fmt(sc.weather.wind_from[wi], 0)}°</dd>
            <dt>Value weight</dt><dd className="num">{fmt(value[idx], 2)}</dd>
            <dt>Burn probability (no response)</dt><dd className="num">{risk ? fmt(risk[idx] * 100, 0) + " %" : "not loaded"}</dd>
            {results.map((r, k) => (
              <div key={r.key} style={{ display: "contents" }}>
                <dt>{r.key}: state</dt><dd>{frames[k] ? STATE_NAMES[frames[k]![Math.min(i, results[k].frames - 1) * N4 + idx]] : "–"}</dd>
                <dt>{r.key}: ignited at</dt><dd className="num">{firstFire(frames[k]) === null ? "not yet" : clock(firstFire(frames[k])!)}</dd>
              </div>
            ))}
          </dl>
        </Panel>
      )}
      {u0 && (
        <Panel title={`Unit ${u0.id} · ${u0.type}`} id="insp-unit">
          {results.map((r, k) => {
            const u = unit[k];
            if (!u) return null;
            return (
              <div key={r.key} style={{ marginBottom: 12 }}>
                <div className="small muted" style={{ marginBottom: 4 }}>{r.label}</div>
                <dl className="kv">
                  <dt>Status</dt><dd>{u.status}</dd>
                  <dt>Position</dt><dd className="num">r{u.r} c{u.c}</dd>
                  <dt>Tank</dt><dd className="num">{u.tank}</dd>
                  <dt>Cooldown</dt><dd className="num">{u.cooldown} steps</dd>
                  <dt>Target</dt><dd className="num">{u.assignment?.cell ? `r${u.assignment.cell[0]} c${u.assignment.cell[1]} (${u.assignment.kind})` : u.assignment?.kind ?? "none"}</dd>
                  <dt>ETA</dt><dd className="num">{u.assignment ? fmt(u.assignment.eta, 1) + " steps" : "–"}</dd>
                </dl>
                <p className="small" style={{ marginTop: 6 }}><strong>Why: </strong>{u.assignment?.reason || "No assignment."}</p>
                {u.assignment?.alternatives.length ? (<ul className="small muted" style={{ margin: "4px 0 0 16px", padding: 0 }}>{u.assignment.alternatives.map((a) => <li key={a}>{a}</li>)}</ul>) : null}
              </div>
            );
          })}
        </Panel>
      )}
    </div>
  );
}

export function OperatePage() {
  const { scenario, scenarioError, scenarioLoading, run, startRun, meta, params, setParams, forecast, loadForecast, frame, setFrame } = useApp();
  const [keys, setKeys] = useState<[string, string]>(["S1", "S3p"]);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(2);
  const [layers, setLayers] = useState<Layers>({ risk: false, front: true, suppressed: true, paths: false, targets: true, buffers: false });
  const [showLayers, setShowLayers] = useState(true);
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [sel, setSel] = useState<Selection>({ cell: null, unitId: null });
  const [hover, setHover] = useState<[number, number] | null>(null);
  const [drawer, setDrawer] = useState(false);
  const [draft, setDraft] = useState(params);
  const [rerun, setRerun] = useState(false);
  const stepMin = meta?.constants.step_minutes ?? 10;

  const res = run.result;
  const base = res?.[run.strategies[0]];
  const opt = res?.[run.strategies[1]];
  const frames = [useFrames(base), useFrames(opt)];
  const last = Math.max(0, (base?.frames ?? 1) - 1);
  const f = Math.min(frame, last);

  useEffect(() => { setDraft(params); }, [params]);
  useEffect(() => { if (rerun) { setRerun(false); startRun(keys); } }, [rerun]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => { setFrame(0); setPlaying(false); }, [res]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (!playing) return;
    const t = setInterval(() => setFrame(Math.min(last, f + 1)), 1000 / speed);
    if (f >= last) setPlaying(false);
    return () => clearInterval(t);
  }, [playing, speed, f, last, setFrame]);
  useEffect(() => { if (layers.risk && !forecast) loadForecast(); }, [layers.risk]); // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      if (/INPUT|SELECT|TEXTAREA|BUTTON/.test((e.target as HTMLElement).tagName) && e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
      if ((e.target as HTMLElement).tagName === "INPUT" && (e.target as HTMLInputElement).type !== "range") return;
      if (e.altKey) return;
      if (e.key === " ") { e.preventDefault(); if ((e.target as HTMLElement).tagName !== "BUTTON") setPlaying((p) => !p); }
      else if (e.key === "ArrowRight") { if ((e.target as HTMLElement).tagName !== "INPUT") setFrame(Math.min(last, f + 1)); }
      else if (e.key === "ArrowLeft") { if ((e.target as HTMLElement).tagName !== "INPUT") setFrame(Math.max(0, f - 1)); }
      else if (e.key === "]") setSpeed((s) => SPEEDS[Math.min(SPEEDS.length - 1, SPEEDS.indexOf(s) + 1)]);
      else if (e.key === "[") setSpeed((s) => SPEEDS[Math.max(0, SPEEDS.indexOf(s) - 1)]);
      else if (e.key.toLowerCase() === "l") setShowLayers((v) => !v);
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, [f, last, setFrame]);

  const marks = useMemo(() => {
    if (!scenario || !opt) return { act: [] as number[], wind: [] as number[], done: -1 };
    const wd = scenario.weather.wind_from;
    const wind: number[] = [];
    for (let k = 1; k < wd.length; k++) if (Math.abs(((wd[k] - wd[k - 1] + 540) % 360) - 180) > 8) wind.push(k);
    const done = opt.series.active.findIndex((a, k) => k > 0 && a === 0);
    return { act: opt.act_steps, wind, done };
  }, [scenario, opt]);

  const riskOverlay = useMemo(() => forecast ? { data: floats(forecast.burn_prob_b64.end), max: 1, opacity: 0.7 } : null, [forecast]);
  const trails = (r: RunResult | undefined) => (r ? r.units.slice(0, f + 1) : undefined);

  if (scenarioError) return <ErrorBox title="Scenario could not be built" msg={scenarioError} />;
  if (!scenario || !meta) return <Loading what="scenario" />;
  const strategyOptions = Object.entries(meta.strategies);
  const diff = run.previous && res && opt && run.previous[run.strategies[1]] ? { prev: run.previous[run.strategies[1]].kpis, cur: opt.kpis } : null;

  return (
    <div>
      <div className="page-head">
        <div>
          <h1>Operate</h1>
          <p>Baseline and optimised responses on the same fire, weather and random stream. Playback is in 10-minute steps.</p>
        </div>
      </div>
      <div className="toolbar" role="toolbar" aria-label="Run controls">
          <label className="field" style={{ gridAutoFlow: "column", alignItems: "center", gap: 6 }}>Baseline
            <select value={keys[0]} onChange={(e) => setKeys([e.target.value, keys[1]])}>{strategyOptions.map(([k, v]) => <option key={k} value={k}>{k} · {v}</option>)}</select></label>
          <label className="field" style={{ gridAutoFlow: "column", alignItems: "center", gap: 6 }}>Optimised
            <select value={keys[1]} onChange={(e) => setKeys([keys[0], e.target.value])}>{strategyOptions.map(([k, v]) => <option key={k} value={k}>{k} · {v}</option>)}</select></label>
          <button className="btn primary" disabled={run.status === "running" || scenarioLoading} onClick={() => startRun(keys)}><Play size={14} aria-hidden="true" />Run simulation</button>
          <button className="btn" aria-pressed={drawer} onClick={() => setDrawer(!drawer)}><SlidersHorizontal size={14} aria-hidden="true" />What-if</button>
      </div>
      {keys.some((k) => k.startsWith("S4")) && <p className="small muted" style={{ marginBottom: 8 }}>S4 plans by simulating each candidate response ahead, so a run can take from seconds to about a minute for large fires.</p>}

      {drawer && (
        <Panel title="What-if: change the weather or the fleet and re-run" id="whatif" actions={<button className="btn" onClick={() => setDrawer(false)}>Close</button>}>
          <div className="row" style={{ alignItems: "end", gap: 16 }}>
            <label className="field">Wind speed (m/s)<input type="number" min={0} max={30} step={0.5} value={draft.wind_speed} onChange={(e) => setDraft({ ...draft, wind_speed: Number(e.target.value) })} /></label>
            <label className="field">Wind from (°)<input type="number" min={0} max={359} step={5} value={draft.wind_from ?? scenario.weather.wind_from[0]} onChange={(e) => setDraft({ ...draft, wind_from: Number(e.target.value) })} /></label>
            {meta.unit_types.map((t) => (
              <label className="field" key={t}>{t}<input type="number" min={0} max={12} value={(draft.fleet ?? scenario.composition)[t] ?? 0} onChange={(e) => setDraft({ ...draft, fleet: { ...(draft.fleet ?? scenario.composition), [t]: Number(e.target.value) } })} /></label>
            ))}
            <button className="btn primary" disabled={run.status === "running"} onClick={() => { setParams(draft); setRerun(true); }}><RefreshCw size={14} aria-hidden="true" />Apply and re-run</button>
          </div>
          {diff && (
            <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table" style={{ marginTop: 12 }}>
              <table aria-label="Difference from the previous run, optimised strategy">
                <thead><tr><th>Indicator (optimised)</th><th className="num">Previous</th><th className="num">Now</th><th className="num">Change</th></tr></thead>
                <tbody>
                  {(["burned_ha", "containment_min", "water_used", "travel_m", "safety_violations"] as const).map((k) => (
                    <tr key={k}><td>{k.replace(/_/g, " ")}</td><td className="num">{fmt(Number(diff.prev[k]), 0)}</td><td className="num">{fmt(Number(diff.cur[k]), 0)}</td><td className="num">{fmt(Number(diff.cur[k]) - Number(diff.prev[k]), 0)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      )}

      {run.status === "running" && <Loading what={`simulation (${run.strategies.join(", ")})`} />}
      {run.status === "error" && <ErrorBox title="Simulation failed" msg={run.error ?? "unknown error"} />}
      {run.status === "idle" && !res && (
        <div style={{ marginTop: 12 }}>
          <Empty title="No simulation has been run">Choose a baseline and an optimised strategy, then run. The scenario below is set on the Scenario page.</Empty>
          <div style={{ marginTop: 12, maxWidth: 420 }}><MapCanvas title="Scenario preview" scenario={scenario} ariaLabel="Preview of the scenario terrain and ignition points" onHover={setHover} hover={hover} /></div>
        </div>
      )}

      {res && base && opt && (
        <div className={`split ${inspectorOpen ? "" : "collapsed"}`} style={{ marginTop: 12 }}>
          {[base, opt].map((r, k) => (
            <div key={r.key}>
              <MapCanvas
                title={k === 0 ? `Baseline · ${r.key}` : `Optimised · ${r.key}`} scenario={scenario}
                frame={frameAt(frames[k], Math.min(f, r.frames - 1))} units={r.units[Math.min(f, r.frames - 1)]} trails={trails(r)}
                overlay={riskOverlay} layers={layers} selection={sel} hover={hover} onHover={setHover} onSelect={setSel}
                ariaLabel={`${k === 0 ? "Baseline" : "Optimised"} map at ${clock(f * stepMin)}: ${r.series.burned[Math.min(f, r.frames - 1)]} hectares burned, ${r.series.active[Math.min(f, r.frames - 1)]} cells burning`}
              />
              <KpiStrip r={r} i={Math.min(f, r.frames - 1)} bi={Math.min(f, (base?.frames ?? 1) - 1)} f={f} base={k === 1 ? base : undefined} stepMin={stepMin} />
            </div>
          ))}
          <aside aria-label="Inspector" style={{ minWidth: 0 }}>
            <div className="row" style={{ justifyContent: "space-between", marginBottom: 8 }}>
              {inspectorOpen && <h2>Inspector</h2>}
              <button className="btn icon" aria-label={inspectorOpen ? "Collapse inspector" : "Expand inspector"} onClick={() => setInspectorOpen(!inspectorOpen)}>{inspectorOpen ? <PanelRightClose size={16} aria-hidden="true" /> : <PanelRightOpen size={16} aria-hidden="true" />}</button>
            </div>
            {inspectorOpen && <Inspector sc={scenario} sel={sel} frames={frames} results={[base, opt]} i={f} risk={riskOverlay?.data ?? null} />}
          </aside>
        </div>
      )}

      {res && base && (
        <div className="grid" style={{ marginTop: 12, gridTemplateColumns: showLayers ? "minmax(0,1fr) 260px" : "1fr" }}>
          <section className="panel" aria-label="Playback">
            <div className="transport">
              <button className="btn icon" aria-label="First step" onClick={() => { setFrame(0); setPlaying(false); }}><SkipBack size={14} aria-hidden="true" /></button>
              <button className="btn icon" aria-label="Previous step" onClick={() => setFrame(Math.max(0, f - 1))}><ChevronLeft size={14} aria-hidden="true" /></button>
              <button className="btn primary icon" aria-label={playing ? "Pause" : "Play"} onClick={() => setPlaying(!playing)}>{playing ? <Pause size={14} aria-hidden="true" /> : <Play size={14} aria-hidden="true" />}</button>
              <button className="btn icon" aria-label="Next step" onClick={() => setFrame(Math.min(last, f + 1))}><ChevronRight size={14} aria-hidden="true" /></button>
              <button className="btn icon" aria-label="Last step" onClick={() => { setFrame(last); setPlaying(false); }}><SkipForward size={14} aria-hidden="true" /></button>
              <div className="scrub">
                <input type="range" min={0} max={last} value={f} aria-label="Simulation time" aria-valuetext={clock(f * stepMin)} onChange={(e) => setFrame(Number(e.target.value))} />
                <div className="marks" aria-hidden="true">
                  {marks.act.map((s) => <i key={`a${s}`} className="act" style={{ left: `${(s / last) * 100}%` }} />)}
                  {marks.wind.map((s) => <i key={`w${s}`} className="wind" style={{ left: `${(s / last) * 100}%` }} />)}
                  {marks.done > 0 && <i className="done" style={{ left: `${(marks.done / last) * 100}%` }} />}
                </div>
              </div>
              <span className="num" style={{ minWidth: 92, textAlign: "right" }}>{clock(f * stepMin)}</span>
              <label className="field" style={{ gridAutoFlow: "column", alignItems: "center", gap: 6 }}>Speed
                <select value={speed} onChange={(e) => setSpeed(Number(e.target.value))} aria-label="Playback speed">{SPEEDS.map((s) => <option key={s} value={s}>{s} steps/s</option>)}</select></label>
            </div>
            <div className="small muted" style={{ padding: "0 12px 8px" }}>
              Markers on the scrubber: blue = optimised unit action, amber = wind shift, green = optimised fire contained.
            </div>
          </section>
          {showLayers && (
            <Panel title="Layers" id="layers" actions={<span className="small muted">L</span>}>
              <div className="grid" style={{ gap: 6 }}>
                {(Object.keys(LAYER_LABELS) as (keyof Layers)[]).map((k) => (
                  <label key={k} className="row small" style={{ gap: 6 }}>
                    <input type="checkbox" checked={layers[k]} onChange={(e) => setLayers({ ...layers, [k]: e.target.checked })} />{LAYER_LABELS[k]}
                  </label>
                ))}
              </div>
              <div className="grid" style={{ gap: 12, marginTop: 12 }}>
                <FuelLegend /><UnitLegend />
                {layers.risk && <RampLegend label="Burn probability (no response)" min="0" max="100 %" />}
              </div>
            </Panel>
          )}
        </div>
      )}

      {res && base && opt && (
        <details style={{ marginTop: 12 }}>
          <summary>Map summary as a table</summary>
          <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table" style={{ marginTop: 8 }}>
            <table aria-label={`Cell counts at ${clock(f * stepMin)}`}>
              <thead><tr><th>State</th><th className="num">{base.key} cells</th><th className="num">{opt.key} cells</th></tr></thead>
              <tbody>
                {STATE_NAMES.map((n, s) => {
                  const cnt = (fr: Uint8Array | null) => { let c = 0; if (fr) for (let k = 0; k < N4; k++) if (fr[f * N4 + k] === s) c++; return c; };
                  return <tr key={n}><td>{n}</td><td className="num">{cnt(frames[0])}</td><td className="num">{cnt(frames[1])}</td></tr>;
                })}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </div>
  );
}
