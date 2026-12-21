import { useEffect, useMemo, useRef } from "react";
import type { ScenarioData, UnitFrame } from "../lib/api";
import { BURNING, BURNT, FUEL_COLOURS, SUPPRESSED, inferno, terrain } from "../lib/palette";
import type { RGB } from "../lib/palette";
import { bytes, floats } from "../lib/decode";

export interface Layers {
  risk: boolean;
  front: boolean;
  suppressed: boolean;
  paths: boolean;
  targets: boolean;
  buffers: boolean;
}
export type BaseLayer = "fuel" | "terrain" | "moisture";
export interface Overlay {
  data: Float32Array;
  max: number;
  opacity: number;
  /** if set, values are drawn as bands (arrival-time contours) instead of a continuous ramp */
  bands?: number[];
}
export interface Selection {
  cell: [number, number] | null;
  unitId: number | null;
}
export interface MapProps {
  title: string;
  scenario: ScenarioData;
  base?: BaseLayer;
  frame?: Uint8Array | null;
  units?: UnitFrame[];
  trails?: UnitFrame[][];
  overlay?: Overlay | null;
  layers?: Partial<Layers>;
  selection?: Selection;
  hover?: [number, number] | null;
  highlightBlock?: [number, number] | null;
  onHover?: (c: [number, number] | null) => void;
  onSelect?: (s: Selection) => void;
  ariaLabel: string;
}

const N = 64;
const S = 10; // canvas pixels per cell
const UNIT_FILL = "#ffffff";
const UNIT_EDGE = "#12161b";

function shape(ctx: CanvasRenderingContext2D, type: string, x: number, y: number, r: number) {
  ctx.beginPath();
  if (type === "crew") ctx.arc(x, y, r, 0, Math.PI * 2);
  else if (type === "engine") ctx.rect(x - r, y - r, 2 * r, 2 * r);
  else if (type === "dozer") { ctx.moveTo(x, y - r * 1.25); ctx.lineTo(x + r * 1.25, y); ctx.lineTo(x, y + r * 1.25); ctx.lineTo(x - r * 1.25, y); ctx.closePath(); }
  else { ctx.moveTo(x, y - r * 1.2); ctx.lineTo(x + r * 1.1, y + r * 0.9); ctx.lineTo(x - r * 1.1, y + r * 0.9); ctx.closePath(); }
}

export function MapCanvas(p: MapProps) {
  const ref = useRef<HTMLCanvasElement>(null);
  const sc = p.scenario;
  const fuel = useMemo(() => bytes(sc.fuel_b64), [sc.fuel_b64]);
  const elev = useMemo(() => floats(sc.elevation_b64), [sc.elevation_b64]);
  const moist = useMemo(() => floats(sc.moisture_b64), [sc.moisture_b64]);
  const shade = useMemo(() => {
    const out = new Float32Array(N * N);
    for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) {
      const e = (rr: number, cc: number) => elev[Math.min(N - 1, Math.max(0, rr)) * N + Math.min(N - 1, Math.max(0, cc))];
      // light from the north-west: positive when the surface faces it
      out[r * N + c] = (e(r + 1, c + 1) - e(r - 1, c - 1)) / 40;
    }
    return out;
  }, [elev]);
  const ez = useMemo(() => [Math.min(...elev), Math.max(...elev)], [elev]);
  const layers: Layers = { risk: false, front: true, suppressed: true, paths: false, targets: false, buffers: false, ...p.layers };
  const base = p.base ?? "fuel";

  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    cv.width = N * S;
    cv.height = N * S;
    const ctx = cv.getContext("2d")!;
    const off = document.createElement("canvas");
    off.width = N; off.height = N;
    const octx = off.getContext("2d")!;
    const img = octx.createImageData(N, N);
    for (let i = 0; i < N * N; i++) {
      let rgb: RGB;
      const st = p.frame ? p.frame[i] : 0;
      if (base === "terrain") rgb = terrain(elev[i], ez[0], ez[1], Math.max(-1, Math.min(1, shade[i])));
      else if (base === "moisture") rgb = fuel[i] === 0 ? FUEL_COLOURS[0] : inferno(1 - Math.min(1, moist[i] / 0.3));
      else rgb = FUEL_COLOURS[fuel[i]];
      if (st === 1) rgb = BURNING;
      else if (st === 2) rgb = BURNT;
      else if (st === 3) rgb = SUPPRESSED;
      if (p.overlay && layers.risk && fuel[i] !== 0) {
        const v = p.overlay.data[i];
        let t = -1;
        if (p.overlay.bands) {
          const band = v < 0 ? -1 : p.overlay.bands.findIndex((m) => v <= m);
          if (band >= 0) t = 1 - band / p.overlay.bands.length;
        } else if (v >= 0.02) {
          t = v / p.overlay.max;
        }
        if (t >= 0) {
          const col = inferno(t);
          const a = p.overlay.opacity;
          rgb = [rgb[0] * (1 - a) + col[0] * a, rgb[1] * (1 - a) + col[1] * a, rgb[2] * (1 - a) + col[2] * a];
        }
      }
      img.data[i * 4] = rgb[0]; img.data[i * 4 + 1] = rgb[1]; img.data[i * 4 + 2] = rgb[2]; img.data[i * 4 + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, N * S, N * S);

    const f = p.frame;
    const at = (r: number, c: number) => (r < 0 || c < 0 || r >= N || c >= N ? -1 : f ? f[r * N + c] : -1);
    if (f && layers.suppressed) {
      ctx.strokeStyle = "rgba(255,255,255,0.9)"; ctx.lineWidth = 1;
      ctx.beginPath();
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) if (f[r * N + c] === 3) {
        ctx.moveTo(c * S, (r + 1) * S); ctx.lineTo((c + 1) * S, r * S);
      }
      ctx.stroke();
    }
    if (f && layers.front) {
      ctx.strokeStyle = "#ffe08a"; ctx.lineWidth = 1.5; ctx.beginPath();
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) if (f[r * N + c] === 1) {
        if (at(r - 1, c) !== 1) { ctx.moveTo(c * S, r * S); ctx.lineTo((c + 1) * S, r * S); }
        if (at(r + 1, c) !== 1) { ctx.moveTo(c * S, (r + 1) * S); ctx.lineTo((c + 1) * S, (r + 1) * S); }
        if (at(r, c - 1) !== 1) { ctx.moveTo(c * S, r * S); ctx.lineTo(c * S, (r + 1) * S); }
        if (at(r, c + 1) !== 1) { ctx.moveTo((c + 1) * S, r * S); ctx.lineTo((c + 1) * S, (r + 1) * S); }
      }
      ctx.stroke();
    }
    if (f && layers.buffers) {
      ctx.strokeStyle = "#ffffff"; ctx.setLineDash([3, 3]); ctx.lineWidth = 1; ctx.beginPath();
      const near = (r: number, c: number) => { for (let dr = -1; dr <= 1; dr++) for (let dc = -1; dc <= 1; dc++) if (at(r + dr, c + dc) === 1) return true; return false; };
      for (let r = 0; r < N; r++) for (let c = 0; c < N; c++) if (near(r, c)) {
        if (!near(r - 1, c)) { ctx.moveTo(c * S, r * S); ctx.lineTo((c + 1) * S, r * S); }
        if (!near(r + 1, c)) { ctx.moveTo(c * S, (r + 1) * S); ctx.lineTo((c + 1) * S, (r + 1) * S); }
        if (!near(r, c - 1)) { ctx.moveTo(c * S, r * S); ctx.lineTo(c * S, (r + 1) * S); }
        if (!near(r, c + 1)) { ctx.moveTo((c + 1) * S, r * S); ctx.lineTo((c + 1) * S, (r + 1) * S); }
      }
      ctx.stroke(); ctx.setLineDash([]);
    }
    const cx = (c: number) => (c + 0.5) * S;
    if (p.trails && layers.paths) {
      const ids = new Set(p.trails.flat().map((u) => u.id));
      ctx.lineWidth = 3; ctx.strokeStyle = "rgba(18,22,27,0.8)"; ctx.lineJoin = "round";
      for (const pass of [0, 1]) {
        ctx.lineWidth = pass === 0 ? 3.5 : 1.5;
        ctx.strokeStyle = pass === 0 ? "rgba(18,22,27,0.8)" : "rgba(255,255,255,0.95)";
        for (const id of ids) {
          ctx.beginPath();
          let started = false;
          for (const fr of p.trails) {
            const u = fr.find((x) => x.id === id);
            if (!u) continue;
            if (!started) { ctx.moveTo(cx(u.c), cx(u.r)); started = true; } else ctx.lineTo(cx(u.c), cx(u.r));
          }
          ctx.stroke();
        }
      }
    }
    if (p.units && layers.targets) {
      ctx.setLineDash([4, 3]); ctx.lineWidth = 1.5;
      for (const u of p.units) {
        const a = u.assignment;
        if (!a || !a.cell || a.kind === "hold") continue;
        ctx.strokeStyle = a.kind === "break" ? "#9be3ff" : "#ffffff";
        ctx.beginPath(); ctx.moveTo(cx(u.c), cx(u.r)); ctx.lineTo(cx(a.cell[1]), cx(a.cell[0])); ctx.stroke();
        ctx.strokeRect(a.cell[1] * S + 1, a.cell[0] * S + 1, S - 2, S - 2);
      }
      ctx.setLineDash([]);
    }
    // depot and ignitions
    const [dr, dc] = sc.depot;
    ctx.lineWidth = 2; ctx.strokeStyle = UNIT_EDGE; ctx.fillStyle = "#ffffff";
    ctx.fillRect(dc * S - 1, dr * S - 1, S + 2, S + 2); ctx.strokeRect(dc * S - 1, dr * S - 1, S + 2, S + 2);
    ctx.fillStyle = UNIT_EDGE; ctx.font = "bold 10px Inter, sans-serif"; ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.fillText("D", cx(dc), cx(dr) + 0.5);
    for (const [r, c] of sc.ignitions) {
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 3; ctx.beginPath();
      ctx.moveTo(cx(c) - 5.5, cx(r) - 5.5); ctx.lineTo(cx(c) + 5.5, cx(r) + 5.5); ctx.moveTo(cx(c) + 5.5, cx(r) - 5.5); ctx.lineTo(cx(c) - 5.5, cx(r) + 5.5); ctx.stroke();
      ctx.strokeStyle = "#b32d00"; ctx.lineWidth = 1.5; ctx.stroke();
    }
    if (p.units) {
      for (const u of p.units) {
        if (u.status === "suspended") continue;
        const x = cx(u.c), y = cx(u.r);
        shape(ctx, u.type, x, y, 5.6);
        ctx.fillStyle = UNIT_FILL; ctx.fill(); ctx.lineWidth = 1.6; ctx.strokeStyle = UNIT_EDGE; ctx.stroke();
        if (p.selection?.unitId === u.id) { ctx.strokeStyle = "#ffe08a"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 8, 0, Math.PI * 2); ctx.stroke(); }
      }
    }
    if (p.highlightBlock) {
      const [br, bc] = p.highlightBlock;
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 2; ctx.setLineDash([6, 3]);
      ctx.strokeRect(bc * 8 * S + 1, br * 8 * S + 1, 8 * S - 2, 8 * S - 2); ctx.setLineDash([]);
    }
    if (p.selection?.cell) {
      const [r, c] = p.selection.cell;
      ctx.strokeStyle = "#12161b"; ctx.lineWidth = 3; ctx.strokeRect(c * S, r * S, S, S);
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5; ctx.strokeRect(c * S, r * S, S, S);
    }
    if (p.hover) {
      const [r, c] = p.hover;
      ctx.strokeStyle = "rgba(255,255,255,0.75)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(0, cx(r)); ctx.lineTo(N * S, cx(r)); ctx.moveTo(cx(c), 0); ctx.lineTo(cx(c), N * S); ctx.stroke();
    }
  }, [p.frame, p.units, p.trails, p.overlay, p.selection, p.hover, p.highlightBlock, p.layers, base, sc, fuel, elev, moist, shade, ez]);

  const cellAt = (e: React.MouseEvent): [number, number] => {
    const rect = e.currentTarget.getBoundingClientRect();
    const c = Math.min(N - 1, Math.max(0, Math.floor(((e.clientX - rect.left) / rect.width) * N)));
    const r = Math.min(N - 1, Math.max(0, Math.floor(((e.clientY - rect.top) / rect.height) * N)));
    return [r, c];
  };
  const km = (N * sc.cell_size_m) / 1000;
  const sel = p.selection ?? { cell: null, unitId: null };

  return (
    <div className="mapwrap">
      <canvas
        ref={ref}
        role="img"
        aria-label={p.ariaLabel}
        tabIndex={0}
        onMouseMove={(e) => p.onHover?.(cellAt(e))}
        onMouseLeave={() => p.onHover?.(null)}
        onClick={(e) => {
          const [r, c] = cellAt(e);
          const hit = p.units?.find((u) => u.status !== "suspended" && Math.abs(u.r - r) <= 0 && Math.abs(u.c - c) <= 0);
          p.onSelect?.(hit ? { cell: [r, c], unitId: hit.id } : { cell: [r, c], unitId: null });
        }}
        onKeyDown={(e) => {
          const d: Record<string, [number, number]> = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1] };
          if (e.altKey && d[e.key]) {
            e.preventDefault();
            const [r, c] = sel.cell ?? [32, 32];
            p.onSelect?.({ cell: [Math.min(N - 1, Math.max(0, r + d[e.key][0])), Math.min(N - 1, Math.max(0, c + d[e.key][1]))], unitId: null });
          }
        }}
      />
      <span className={`map-tag ${sc.synthetic ? "synthetic" : ""}`}>{p.title}{sc.synthetic ? " · SYNTHETIC" : ""}</span>
      <span className="north" aria-hidden="true">N ↑</span>
      <span className="scalebar" aria-hidden="true"><i style={{ width: `${(1 / km) * 100 * 0.5}px`, minWidth: 40 }} /> 1 km = 10 cells</span>
      <span className="coords" aria-hidden="true">{p.hover ? `r${p.hover[0]} c${p.hover[1]} · ${(p.hover[1] * sc.cell_size_m + 50).toFixed(0)} E, ${((N - p.hover[0]) * sc.cell_size_m - 50).toFixed(0)} N m` : "hover a cell"}</span>
    </div>
  );
}
