import type { ScenarioParams } from "./api";
import { DEFAULT_PARAMS } from "./api";

export function toYaml(p: ScenarioParams): string {
  const L = [
    "# Fireline scenario (SYNTHETIC terrain generated from the seed)",
    `seed: ${p.seed}`, `wind_speed_ms: ${p.wind_speed}`,
    `wind_from_deg: ${p.wind_from === null ? "null" : p.wind_from}`, `rh_percent: ${p.rh}`,
    `n_ignitions: ${p.n_ignitions}`, `max_steps: ${p.max_steps}`,
  ];
  L.push(p.ignitions ? "ignitions:" : "ignitions: null");
  p.ignitions?.forEach(([r, c]) => L.push(`  - [${r}, ${c}]`));
  L.push(p.fleet ? "fleet:" : "fleet: null");
  if (p.fleet) Object.entries(p.fleet).forEach(([k, v]) => L.push(`  ${k}: ${v}`));
  L.push(p.events.length ? "events:" : "events: []");
  p.events.forEach((e) => L.push(`  - ${e}`));
  return L.join("\n") + "\n";
}

export function fromYaml(text: string): ScenarioParams {
  const out: ScenarioParams = { ...DEFAULT_PARAMS };
  let section = "";
  const ign: [number, number][] = []; const fleet: Record<string, number> = {}; const events: string[] = [];
  for (const raw of text.split(/\r?\n/)) {
    const line = raw.replace(/#.*$/, "").trimEnd();
    if (!line.trim()) continue;
    const m = /^(\w+):\s*(.*)$/.exec(line);
    if (m && !line.startsWith(" ")) {
      section = m[1];
      const v = m[2];
      if (section === "seed") out.seed = Number(v);
      else if (section === "wind_speed_ms") out.wind_speed = Number(v);
      else if (section === "wind_from_deg") out.wind_from = v === "null" ? null : Number(v);
      else if (section === "rh_percent") out.rh = Number(v);
      else if (section === "n_ignitions") out.n_ignitions = Number(v);
      else if (section === "max_steps") out.max_steps = Number(v);
      continue;
    }
    const item = line.trim();
    if (section === "ignitions") { const mm = /^-\s*\[(\d+),\s*(\d+)\]/.exec(item); if (mm) ign.push([Number(mm[1]), Number(mm[2])]); }
    else if (section === "fleet") { const mm = /^(\w+):\s*(\d+)/.exec(item); if (mm) fleet[mm[1]] = Number(mm[2]); }
    else if (section === "events") { const mm = /^-\s*(\w+)/.exec(item); if (mm) events.push(mm[1]); }
  }
  if (ign.length) out.ignitions = ign;
  if (Object.keys(fleet).length) out.fleet = fleet;
  out.events = events;
  for (const k of ["seed", "wind_speed", "rh", "n_ignitions", "max_steps"] as const) if (!Number.isFinite(out[k])) throw new Error(`invalid ${k}`);
  return out;
}
