export interface ScenarioParams {
  seed: number;
  wind_speed: number;
  wind_from: number | null;
  rh: number;
  n_ignitions: number;
  ignitions: [number, number][] | null;
  fleet: Record<string, number> | null;
  events: string[];
  max_steps: number;
}
export const DEFAULT_PARAMS: ScenarioParams = {
  seed: 1, wind_speed: 8, wind_from: null, rh: 20, n_ignitions: 2, ignitions: null, fleet: null, events: [], max_steps: 96,
};
export interface Meta {
  constants: { rows: number; cols: number; cell_size_m: number; step_minutes: number };
  data_mode: string;
  strategies: Record<string, string>;
  unit_types: string[];
  default_fleet: Record<string, number>;
  unit_specs: Record<string, { name: string; kind: string; action: string; speed: number; max_slope_tan: number; tank: number; capacity: number; range: number; cooldown: number; refill: number; water_per_cell: number; buffer: number }>;
  has_results: boolean; has_model: boolean; has_data_quality: boolean;
}
export interface ScenarioData {
  synthetic: boolean; label: string; name: string; shape: [number, number]; cell_size_m: number; step_minutes: number;
  max_steps: number; elevation_b64: string; fuel_b64: string; value_b64: string; slope_b64: string;
  aspect_b64: string; moisture_b64: string; ignitions: [number, number][]; depot: [number, number];
  composition: Record<string, number>;
  weather: { wind_speed: number[]; wind_from: number[]; temp_c: number[]; rh: number[] };
  events: string[];
}
export interface UnitFrame {
  id: number; type: string; r: number; c: number; status: string; tank: number; cooldown: number;
  assignment: null | { kind: string; cell: [number, number] | null; reason: string; eta: number; alternatives: string[] };
}
export interface RunResult {
  key: string; label: string; frames: number; frames_b64: string; units: UnitFrame[][];
  series: { burned: number[]; active: number[]; water: number[]; travel_m: number[] };
  act_steps: number[]; lost_steps: number[];
  kpis: Record<string, number | boolean>;
}
export interface ForecastData {
  synthetic: boolean; method: string; rollouts: number; horizon_min: number;
  burn_prob_b64: Record<string, string>; arrival_min_b64: Record<string, string>;
  regions: { block: [number, number]; centre: [number, number]; mean_burn_probability: number; value: number; score: number }[];
}

async function j<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try { const b = await res.json(); detail = typeof b.detail === "string" ? b.detail : JSON.stringify(b.detail); } catch { /* keep status text */ }
    throw new Error(`${res.status}: ${detail}`);
  }
  return res.json() as Promise<T>;
}
const post = (url: string, body: unknown) =>
  fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

export const api = {
  meta: () => fetch("/api/meta").then(j<Meta>),
  scenario: (p: ScenarioParams) => post("/api/scenario", p).then(j<ScenarioData>),
  forecast: (p: ScenarioParams, rollouts = 30) => post(`/api/forecast?rollouts=${rollouts}`, p).then(j<ForecastData>),
  startRun: (scenario: ScenarioParams, strategies: string[], seed = 0) =>
    post("/api/run", { scenario, strategies, seed }).then(j<{ job_id: string }>),
  run: (id: string) => fetch(`/api/run/${id}`).then(j<{ status: string; result?: Record<string, RunResult>; error?: string }>),
  results: () => fetch("/api/results").then(j<any>),
  episodes: () => fetch("/api/episodes").then(j<{ seed: number; key: string; burned_ha: number; containment_min: number }[]>),
  dataset: () => fetch("/api/dataset").then(j<{ files: any[]; issues: string[][]; quality_report: any; image_quality: any }>),
  model: () => fetch("/api/model").then(j<{ available: boolean; tabular: any; image: any; reason: string | null }>),
};

export async function runAndWait(scenario: ScenarioParams, strategies: string[], seed: number, signal: { cancelled: boolean }) {
  const { job_id } = await api.startRun(scenario, strategies, seed);
  for (;;) {
    if (signal.cancelled) throw new Error("cancelled");
    const r = await api.run(job_id);
    if (r.status === "done" && r.result) return r.result;
    if (r.status === "error") throw new Error(r.error ?? "run failed");
    await new Promise((res) => setTimeout(res, 600));
  }
}
