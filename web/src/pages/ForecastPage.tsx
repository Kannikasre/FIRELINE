import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useApp } from "../state/ScenarioContext";
import { MapCanvas } from "../components/MapCanvas";
import type { BaseLayer, Overlay } from "../components/MapCanvas";
import { Empty, ErrorBox, FuelLegend, Loading, Panel, RampLegend, SyntheticBadge, fmt } from "../components/ui";
import { floats } from "../lib/decode";
import { api } from "../lib/api";

type Layer = "terrain" | "fuel" | "moisture" | "p1h" | "p3h" | "p6h" | "pend" | "arrival";
const LAYERS: [Layer, string][] = [["terrain", "Terrain"], ["fuel", "Fuel"], ["moisture", "Moisture"], ["p1h", "Burn probability +1 h"], ["p3h", "Burn probability +3 h"], ["p6h", "Burn probability +6 h"], ["pend", "Burn probability, full run"], ["arrival", "Arrival time"]];
const BANDS = [60, 180, 360, 960];

export function ForecastPage() {
  const { scenario, scenarioError, forecast, forecastError, forecastLoading, loadForecast, params } = useApp();
  const [layer, setLayer] = useState<Layer>("pend");
  const [q, setQ] = useState<"p10" | "p50" | "p90">("p50");
  const [hl, setHl] = useState<[number, number] | null>(null);
  const [model, setModel] = useState<{ available: boolean; reason: string | null } | null>(null);
  useEffect(() => { if (!forecast && !forecastLoading && !forecastError) loadForecast(); }, [forecast, forecastLoading, forecastError, loadForecast, params]);
  useEffect(() => { api.model().then(setModel).catch(() => setModel({ available: false, reason: "Model status could not be read." })); }, []);

  const overlay: Overlay | null = useMemo(() => {
    if (!forecast) return null;
    if (layer === "arrival") return { data: floats(forecast.arrival_min_b64[q]), max: 1, opacity: 0.75, bands: BANDS };
    const key = layer === "p1h" ? "1h" : layer === "p3h" ? "3h" : layer === "p6h" ? "6h" : layer === "pend" ? "end" : null;
    return key ? { data: floats(forecast.burn_prob_b64[key]), max: 1, opacity: 0.75 } : null;
  }, [forecast, layer, q]);

  if (scenarioError) return <ErrorBox title="Scenario could not be built" msg={scenarioError} />;
  if (!scenario) return <Loading what="scenario" />;
  const base: BaseLayer = layer === "terrain" ? "terrain" : layer === "moisture" ? "moisture" : "fuel";
  return (
    <div className="grid">
      <div className="page-head">
        <div><h1>Forecast</h1><p>Where fire would go if nobody responded, from an ensemble of physics simulations of this scenario. There is no learned model behind these maps.</p></div>
        <SyntheticBadge />
      </div>
      <div className="grid" style={{ gridTemplateColumns: "minmax(0, 560px) minmax(0, 1fr)", alignItems: "start" }}>
        <div>
          <div className="row" style={{ marginBottom: 8 }}>
            <label className="field" style={{ gridAutoFlow: "column", alignItems: "center", gap: 6 }}>Layer
              <select value={layer} onChange={(e) => setLayer(e.target.value as Layer)}>{LAYERS.map(([k, l]) => <option key={k} value={k}>{l}</option>)}</select></label>
            {layer === "arrival" && (
              <label className="field" style={{ gridAutoFlow: "column", alignItems: "center", gap: 6 }}>Uncertainty
                <select value={q} onChange={(e) => setQ(e.target.value as "p10" | "p50" | "p90")}>
                  <option value="p10">Earliest plausible (10th percentile)</option><option value="p50">Median</option><option value="p90">Latest plausible (90th percentile)</option>
                </select></label>
            )}
          </div>
          <MapCanvas title={LAYERS.find((l) => l[0] === layer)![1]} scenario={scenario} base={base} overlay={overlay} layers={{ risk: true }} highlightBlock={hl}
            ariaLabel={`Forecast map: ${LAYERS.find((l) => l[0] === layer)![1]}`} />
          <div className="grid" style={{ marginTop: 12, gridTemplateColumns: "1fr 1fr" }}>
            <FuelLegend state={false} />
            {layer.startsWith("p") ? <RampLegend label="Burn probability" min="0" max="100 %" /> : null}
            {layer === "arrival" && (
              <div className="legend"><div>Arrival time bands</div>{["≤ 1 h", "1–3 h", "3–6 h", "6 h+"].map((l, i) => (<div key={l}><span className="sw" style={{ background: `rgb(${[252, 207, 80].map((v, k) => Math.round(v * (1 - i / 4) * (k === 0 ? 1 : 1))).join(",")})`, opacity: 1 - i * 0.15 }} />{l}</div>))}<div className="muted small">Unburnt in at least half the runs: no colour</div></div>
            )}
          </div>
        </div>
        <div className="grid">
          {forecastLoading && <Loading what={`ensemble forecast (${30} simulations)`} />}
          {forecastError && <ErrorBox title="Forecast failed" msg={forecastError} />}
          {forecast && (
            <Panel title="Most vulnerable 8×8-cell regions" id="regions">
              <p className="small muted" style={{ marginBottom: 8 }}>Score = burn probability × value, summed over the block. {forecast.rollouts} simulations, {forecast.horizon_min / 60} h horizon. Hover a row to outline it on the map.</p>
              <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table aria-label="Ranked vulnerable regions">
                <thead><tr><th className="num">#</th><th>Block (row, col)</th><th className="num">Mean burn prob.</th><th className="num">Value</th><th className="num">Score</th></tr></thead>
                <tbody>{forecast.regions.map((r, i) => (
                  <tr key={i} tabIndex={0} onMouseEnter={() => setHl(r.block)} onMouseLeave={() => setHl(null)} onFocus={() => setHl(r.block)} onBlur={() => setHl(null)}>
                    <td className="num">{i + 1}</td><td>r{r.block[0] * 8}–{r.block[0] * 8 + 7}, c{r.block[1] * 8}–{r.block[1] * 8 + 7}</td>
                    <td className="num">{fmt(r.mean_burn_probability * 100, 0)} %</td><td className="num">{fmt(r.value, 0)}</td><td className="num">{fmt(r.score, 0)}</td>
                  </tr>))}</tbody>
              </table></div>
            </Panel>
          )}
          <Panel title="Model quality" id="mq">
            {model && !model.available ? (
              <Empty title="No trained model">{model.reason} <Link to="/model">Model page</Link></Empty>
            ) : <p className="small muted">See the <Link to="/model">Model page</Link>.</p>}
          </Panel>
        </div>
      </div>
    </div>
  );
}
