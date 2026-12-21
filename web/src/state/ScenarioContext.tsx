import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";
import { useSearchParams } from "react-router-dom";
import { DEFAULT_PARAMS, api } from "../lib/api";
import type { ForecastData, Meta, RunResult, ScenarioData, ScenarioParams } from "../lib/api";
import { runAndWait } from "../lib/api";

export function paramsFromSearch(sp: URLSearchParams): ScenarioParams {
  const num = (k: string, d: number) => { const v = sp.get(k); return v !== null && v !== "" && !Number.isNaN(Number(v)) ? Number(v) : d; };
  const ign = sp.get("ign");
  const fleet = sp.get("fleet");
  return {
    seed: num("seed", DEFAULT_PARAMS.seed),
    wind_speed: num("ws", DEFAULT_PARAMS.wind_speed),
    wind_from: sp.get("wd") === null ? null : num("wd", 0),
    rh: num("rh", DEFAULT_PARAMS.rh),
    n_ignitions: num("ni", DEFAULT_PARAMS.n_ignitions),
    ignitions: ign ? ign.split(";").map((s) => s.split(".").map(Number) as [number, number]) : null,
    fleet: fleet ? Object.fromEntries(fleet.split(",").map((s) => { const [k, v] = s.split("."); return [k, Number(v)]; })) : null,
    events: sp.get("ev") ? sp.get("ev")!.split(",") : [],
    max_steps: num("steps", DEFAULT_PARAMS.max_steps),
  };
}
export function paramsToSearch(p: ScenarioParams): URLSearchParams {
  const sp = new URLSearchParams();
  sp.set("seed", String(p.seed)); sp.set("ws", String(p.wind_speed)); sp.set("rh", String(p.rh)); sp.set("ni", String(p.n_ignitions));
  if (p.wind_from !== null) sp.set("wd", String(p.wind_from));
  if (p.ignitions) sp.set("ign", p.ignitions.map(([r, c]) => `${r}.${c}`).join(";"));
  if (p.fleet) sp.set("fleet", Object.entries(p.fleet).map(([k, v]) => `${k}.${v}`).join(","));
  if (p.events.length) sp.set("ev", p.events.join(","));
  if (p.max_steps !== DEFAULT_PARAMS.max_steps) sp.set("steps", String(p.max_steps));
  return sp;
}

export interface RunState {
  status: "idle" | "running" | "done" | "error";
  result: Record<string, RunResult> | null;
  previous: Record<string, RunResult> | null;
  error: string | null;
  strategies: string[];
  params: ScenarioParams | null;
}

interface Ctx {
  meta: Meta | null;
  metaError: string | null;
  params: ScenarioParams;
  setParams: (p: ScenarioParams, record?: boolean) => void;
  undo: () => void; redo: () => void; canUndo: boolean; canRedo: boolean;
  scenario: ScenarioData | null; scenarioError: string | null; scenarioLoading: boolean;
  forecast: ForecastData | null; forecastError: string | null; forecastLoading: boolean; loadForecast: () => void;
  run: RunState; startRun: (strategies: string[]) => void;
  frame: number; setFrame: (f: number) => void;
}
const C = createContext<Ctx | null>(null);
export const useApp = () => { const c = useContext(C); if (!c) throw new Error("no provider"); return c; };

export function AppProvider({ children }: { children: ReactNode }) {
  const [sp, setSp] = useSearchParams();
  const params = useMemo(() => paramsFromSearch(sp), [sp]);
  const [meta, setMeta] = useState<Meta | null>(null);
  const [metaError, setMetaError] = useState<string | null>(null);
  const [scenario, setScenario] = useState<ScenarioData | null>(null);
  const [scenarioError, setScenarioError] = useState<string | null>(null);
  const [scenarioLoading, setScenarioLoading] = useState(true);
  const [forecast, setForecast] = useState<ForecastData | null>(null);
  const [forecastError, setForecastError] = useState<string | null>(null);
  const [forecastLoading, setForecastLoading] = useState(false);
  const [run, setRun] = useState<RunState>({ status: "idle", result: null, previous: null, error: null, strategies: ["S1", "S3p"], params: null });
  const [frame, setFrame] = useState(0);
  const past = useRef<ScenarioParams[]>([]);
  const future = useRef<ScenarioParams[]>([]);
  const [, bump] = useState(0);
  const cancel = useRef({ cancelled: false });
  const key = JSON.stringify(params);

  useEffect(() => { api.meta().then(setMeta).catch((e) => setMetaError(String(e.message ?? e))); }, []);
  useEffect(() => {
    let live = true;
    setScenarioLoading(true);
    const t = setTimeout(() => {
      api.scenario(params).then((s) => { if (live) { setScenario(s); setScenarioError(null); } })
        .catch((e) => { if (live) setScenarioError(String(e.message ?? e)); })
        .finally(() => { if (live) setScenarioLoading(false); });
    }, 120);
    setForecast(null); setForecastError(null);
    return () => { live = false; clearTimeout(t); };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key]);

  const setParams = useCallback((p: ScenarioParams, record = true) => {
    if (record) { past.current.push(params); future.current = []; }
    setSp(paramsToSearch(p), { replace: true });
    bump((n) => n + 1);
  }, [params, setSp]);
  const undo = useCallback(() => {
    const prev = past.current.pop();
    if (!prev) return;
    future.current.push(params);
    setSp(paramsToSearch(prev), { replace: true }); bump((n) => n + 1);
  }, [params, setSp]);
  const redo = useCallback(() => {
    const nxt = future.current.pop();
    if (!nxt) return;
    past.current.push(params);
    setSp(paramsToSearch(nxt), { replace: true }); bump((n) => n + 1);
  }, [params, setSp]);

  const loadForecast = useCallback(() => {
    setForecastLoading(true); setForecastError(null);
    api.forecast(params).then(setForecast).catch((e) => setForecastError(String(e.message ?? e))).finally(() => setForecastLoading(false));
  }, [params]);

  const startRun = useCallback((strategies: string[]) => {
    cancel.current.cancelled = true;
    const sig = { cancelled: false };
    cancel.current = sig;
    setRun((r) => ({ status: "running", result: r.result, previous: r.status === "done" ? r.result : r.previous, error: null, strategies, params }));
    runAndWait(params, strategies, 0, sig)
      .then((result) => { if (!sig.cancelled) setRun((r) => ({ ...r, status: "done", result })); })
      .catch((e) => { if (!sig.cancelled) setRun((r) => ({ ...r, status: "error", error: String(e.message ?? e) })); });
  }, [params]);

  const value: Ctx = {
    meta, metaError, params, setParams, undo, redo, canUndo: past.current.length > 0, canRedo: future.current.length > 0,
    scenario, scenarioError, scenarioLoading, forecast, forecastError, forecastLoading, loadForecast, run, startRun,
    frame, setFrame,
  };
  return <C.Provider value={value}>{children}</C.Provider>;
}
