export interface CoreMeta {
  grid: { rows: number; cols: number; cell_m: number; step_minutes: number };
  elevation: Float32Array; fuel: Float32Array; moisture: Float32Array; burnable: Uint8Array; cover: Uint8Array;
  elev_range: [number, number];
  strategies: Record<string, string>;
  unit_types: Record<string, { kind: string; action: string; speed: number; tank: number; capacity: number; range: number; cooldown: number }>;
  default_fleet: Record<string, number>;
  orientation: string; stylised: string; source: { kind: string; [k: string]: unknown };
}
export interface CoreUnit {
  id: number; type: string; r: number; c: number; status: string; tank: number; tank_max: number; lost: boolean; manual: boolean;
  target: [number, number] | null; kind: string | null; reason: string; eta: number;
}
export interface CoreFrame {
  t: number; minutes: number; done: boolean; strategy: string; decision_ms: number; wind: { speed: number; from_deg: number };
  scenario: string; seed: number; depot: [number, number];
  kpi: { burned_cells: number; burned_ha: number; active: number; peak_active: number; value_burned: number; units_lost: number; water: number; travel_m: number; actions: number; contained: boolean };
  units: CoreUnit[]; log: string[];
}
const dec = <T extends Float32Array | Uint8Array>(b64: string, C: new (b: ArrayBuffer) => T): T => {
  const s = atob(b64); const u = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) u[i] = s.charCodeAt(i);
  return new C(u.buffer);
};
export const decodeF32 = (b: string) => dec(b, Float32Array);
export const decodeU8 = (b: string) => dec(b, Uint8Array);

export async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const r = await fetch(url, init);
  if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 200)}`);
  return r.json() as Promise<T>;
}
export async function loadCoreMeta(terrainRun?: string | null): Promise<CoreMeta> {
  const m = await fetchJson<any>(`/api/core/meta${terrainRun ? `?terrain_run=${encodeURIComponent(terrainRun)}` : ""}`);
  return { ...m, elevation: decodeF32(m.elevation_b64), fuel: decodeF32(m.fuel_b64), moisture: decodeF32(m.moisture_b64),
    burnable: decodeU8(m.burnable_b64), cover: decodeU8(m.cover_b64) };
}
export function parseFrame(buf: ArrayBuffer): { frame: CoreFrame; state: Uint8Array } {
  const n = new DataView(buf).getUint32(0, true);
  const frame = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n))) as CoreFrame;
  return { frame, state: new Uint8Array(buf.slice(4 + n)) };
}
export const wsUrl = (path: string) => `${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${path}`;
