const sym = (v: number) => Math.sign(v) * Math.log10(1 + Math.abs(v) / 10);

export function StripBox({ id, series, yLabel, colours }: { id: string; series: { label: string; values: number[] }[]; yLabel: string; colours: string[] }) {
  const W = 560, H = 280, m = { l: 52, r: 12, t: 12, b: 40 };
  const all = series.flatMap((s) => s.values);
  const top = sym(Math.max(...all, 10));
  const y = (v: number) => m.t + (1 - sym(v) / top) * (H - m.t - m.b);
  const bw = (W - m.l - m.r) / series.length;
  const q = (a: number[], p: number) => { const s = [...a].sort((x, z) => x - z); const i = (s.length - 1) * p; const lo = Math.floor(i); return s[lo] + (s[Math.min(s.length - 1, lo + 1)] - s[lo]) * (i - lo); };
  const ticks = [0, 10, 100, 1000].filter((t) => sym(t) <= top);
  return (
    <svg id={id} className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel} by strategy, strip and box plot on a symmetric log scale`} width="100%">
      <g className="axis">
        {ticks.map((t) => (<g key={t}><line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} strokeDasharray="2 3" /><text x={m.l - 6} y={y(t) + 3} textAnchor="end">{t}</text></g>))}
      </g>
      <text x={12} y={H / 2} transform={`rotate(-90 12 ${H / 2})`} textAnchor="middle">{yLabel}</text>
      {series.map((s, i) => {
        const cx = m.l + bw * (i + 0.5);
        const q1 = q(s.values, 0.25), med = q(s.values, 0.5), q3 = q(s.values, 0.75);
        return (
          <g key={s.label}>
            <rect x={cx - bw * 0.22} width={bw * 0.44} y={y(q3)} height={Math.max(1, y(q1) - y(q3))} fill="none" stroke="var(--n-9)" />
            <line x1={cx - bw * 0.22} x2={cx + bw * 0.22} y1={y(med)} y2={y(med)} stroke="var(--text)" strokeWidth="2" />
            {s.values.map((v, k) => (<circle key={k} cx={cx + (((k * 37) % 21) - 10) * bw * 0.014} cy={y(v)} r="2.2" fill={colours[i]} fillOpacity="0.85" />))}
            <text x={cx} y={H - 22} textAnchor="middle">{s.label}</text>
            <text x={cx} y={H - 10} textAnchor="middle">median {med.toFixed(0)}</text>
          </g>
        );
      })}
    </svg>
  );
}

export function DiffBars({ id, series, yLabel }: { id: string; series: { label: string; values: number[]; colour: string }[]; yLabel: string }) {
  const W = 560, H = 260, m = { l: 52, r: 12, t: 12, b: 30 };
  const main = series[0];
  const order = main.values.map((_, i) => i).sort((a, b) => main.values[a] - main.values[b]);
  const all = series.flatMap((s) => s.values);
  const top = sym(Math.max(...all.map(Math.abs), 10));
  const y = (v: number) => m.t + (1 - (sym(v) / top + 1) / 2) * (H - m.t - m.b);
  const n = main.values.length;
  const bw = (W - m.l - m.r) / n;
  return (
    <svg id={id} className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${yLabel}: per-scenario paired differences sorted, below zero is better`} width="100%">
      <g className="axis">
        {[-1000, -100, -10, 0, 10, 100, 1000].filter((t) => Math.abs(sym(t)) <= top).map((t) => (
          <g key={t}><line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} strokeDasharray={t === 0 ? "" : "2 3"} /><text x={m.l - 6} y={y(t) + 3} textAnchor="end">{t}</text></g>))}
      </g>
      <text x={12} y={H / 2} transform={`rotate(-90 12 ${H / 2})`} textAnchor="middle">{yLabel}</text>
      {order.map((idx, k) => {
        const v = main.values[idx];
        return <rect key={k} x={m.l + k * bw + 0.5} width={Math.max(1, bw - 1)} y={Math.min(y(0), y(v))} height={Math.abs(y(v) - y(0))} fill={main.colour} />;
      })}
      {series.slice(1).map((s) => order.map((idx, k) => (<circle key={`${s.label}${k}`} cx={m.l + k * bw + bw / 2} cy={y(s.values[idx])} r="1.8" fill={s.colour} />)))}
      <text x={m.l} y={H - 8}>scenarios sorted by {main.label} (bars); dots: {series.slice(1).map((s) => s.label).join(", ")}</text>
    </svg>
  );
}

export function ReliabilityChart({ id, curves }: { id: string; curves: { label: string; colour: string; pts: { mean_pred: number; observed: number }[] }[] }) {
  const W = 360, H = 300, m = { l: 48, r: 12, t: 12, b: 40 };
  const max = Math.max(0.05, ...curves.flatMap((c) => c.pts.flatMap((p) => [p.mean_pred, p.observed])));
  const top = Math.ceil(max * 20) / 20;
  const x = (v: number) => m.l + (v / top) * (W - m.l - m.r);
  const y = (v: number) => m.t + (1 - v / top) * (H - m.t - m.b);
  const ticks = [0, top / 2, top];
  return (
    <svg id={id} className="chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Reliability curve: observed frequency against predicted probability, with the diagonal as perfect calibration" width="100%">
      <g className="axis">
        {ticks.map((t) => (<g key={t}><line x1={m.l} x2={W - m.r} y1={y(t)} y2={y(t)} strokeDasharray="2 3" /><text x={m.l - 6} y={y(t) + 3} textAnchor="end">{t.toFixed(2)}</text><text x={x(t)} y={H - 24} textAnchor="middle">{t.toFixed(2)}</text></g>))}
      </g>
      <line x1={x(0)} y1={y(0)} x2={x(top)} y2={y(top)} stroke="var(--n-8)" strokeDasharray="4 3" />
      <text x={W / 2} y={H - 8} textAnchor="middle">predicted probability</text>
      <text x={12} y={H / 2} transform={`rotate(-90 12 ${H / 2})`} textAnchor="middle">observed frequency</text>
      {curves.map((c) => (
        <g key={c.label}>
          <polyline fill="none" stroke={c.colour} strokeWidth="2" points={c.pts.map((p) => `${x(p.mean_pred)},${y(p.observed)}`).join(" ")} />
          {c.pts.map((p, i) => (<circle key={i} cx={x(p.mean_pred)} cy={y(p.observed)} r="3" fill={c.colour} />))}
        </g>
      ))}
    </svg>
  );
}
