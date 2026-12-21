import type { ReactNode } from "react";
import { FUEL_COLOURS, FUEL_NAMES, INFERNO_CSS } from "../lib/palette";

export const Loading = ({ what }: { what: string }) => (
  <div className="loading" role="status"><span className="spin" aria-hidden="true" />Loading {what}…</div>
);
export const ErrorBox = ({ title, msg }: { title: string; msg: string }) => (
  <div className="error" role="alert"><strong>{title}</strong><div className="small">{msg}</div></div>
);
export const Empty = ({ title, children }: { title: string; children?: ReactNode }) => (
  <div className="empty"><h3>{title}</h3><div className="small">{children}</div></div>
);
export const Panel = ({ title, actions, children, id }: { title: string; actions?: ReactNode; children: ReactNode; id?: string }) => (
  <section className="panel" aria-labelledby={id}>
    <header><h3 id={id}>{title}</h3><div className="row">{actions}</div></header>
    <div className="body">{children}</div>
  </section>
);
export const SyntheticBadge = () => <span className="badge synthetic" title="Terrain, fuel, value and weather are generated, not measured">SYNTHETIC</span>;
export const fmt = (v: number, d = 1) => (Number.isFinite(v) ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "–");
export const clock = (min: number) => `${Math.floor(min / 60)} h ${String(Math.round(min % 60)).padStart(2, "0")} min`;

export function FuelLegend({ state = true }: { state?: boolean }) {
  return (
    <div className="legend" aria-label="Map legend">
      {FUEL_NAMES.map((n, i) => (
        <div key={n}><span className="sw" style={{ background: `rgb(${FUEL_COLOURS[i].join(",")})` }} />{n}</div>
      ))}
      {state && (<>
        <div><span className="sw" style={{ background: "var(--m-burning)" }} />Burning</div>
        <div><span className="sw" style={{ background: "var(--m-burnt)" }} />Burnt</div>
        <div><span className="sw" style={{ background: "var(--m-suppressed)", backgroundImage: "linear-gradient(135deg, transparent 45%, #fff 45%, #fff 55%, transparent 55%)" }} />Suppressed (hatched)</div>
      </>)}
    </div>
  );
}
export function UnitLegend() {
  const s = (d: string) => <svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden="true" style={{ marginRight: 6, verticalAlign: -3 }}><path d={d} fill="#fff" stroke="#12161b" strokeWidth="1.5" /></svg>;
  return (
    <div className="legend" aria-label="Unit legend">
      <div>{s("M-4.5 0a4.5 4.5 0 1 0 9 0a4.5 4.5 0 1 0 -9 0")}Crew</div>
      <div>{s("M-4.5 -4.5h9v9h-9z")}Engine</div>
      <div>{s("M0 -5.6L5.6 0L0 5.6L-5.6 0z")}Dozer</div>
      <div>{s("M0 -5.4L5 4L-5 4z")}Helicopter</div>
    </div>
  );
}
export function RampLegend({ label, min, max, unit }: { label: string; min: string; max: string; unit?: string }) {
  return (
    <div className="legend">
      <div>{label}</div>
      <div className="ramp" style={{ background: INFERNO_CSS }} role="img" aria-label={`${label} from ${min} to ${max}`} />
      <div className="ticks"><span>{min}</span><span>{max}{unit ?? ""}</span></div>
    </div>
  );
}
export function download(name: string, text: string, mime: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: mime }));
  a.download = name; a.click(); URL.revokeObjectURL(a.href);
}
export function downloadSvg(id: string, name: string) {
  const el = document.getElementById(id);
  if (!el) return;
  const clone = el.cloneNode(true) as SVGElement;
  clone.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  clone.querySelectorAll("text").forEach((t) => t.setAttribute("fill", "#3a414b"));
  download(name, clone.outerHTML, "image/svg+xml");
}
