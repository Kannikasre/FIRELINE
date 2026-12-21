import { useEffect, useState } from "react";
import { api } from "../lib/api";
import { Empty, ErrorBox, Loading, Panel, fmt } from "../components/ui";
import { ReliabilityChart } from "../components/Charts";

type Metric = { roc_auc: number; roc_auc_ci95: number[]; pr_auc: number; pr_auc_ci95: number[]; brier_skill_vs_prevalence: number; log_loss: number; ece: number; n: number; positives?: number; reliability?: { mean_pred: number; observed: number }[]; accuracy?: number; wildfire_share?: number; majority_class_accuracy?: number };
const ci = (v: number, c: number[], d = 3) => `${fmt(v, d)} [${fmt(c[0], d)}, ${fmt(c[1], d)}]`;

function TabularTable({ rows }: { rows: [string, Metric][] }) {
  return (
    <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
      <thead><tr><th>Model</th><th className="num">ROC AUC [95% CI]</th><th className="num">PR AUC [95% CI]</th><th className="num">Brier skill</th><th className="num">Log loss</th><th className="num">ECE</th></tr></thead>
      <tbody>{rows.map(([n, m]) => (
        <tr key={n}><td>{n}</td><td className="num">{ci(m.roc_auc, m.roc_auc_ci95)}</td><td className="num">{ci(m.pr_auc, m.pr_auc_ci95)}</td><td className="num">{fmt(m.brier_skill_vs_prevalence, 3)}</td><td className="num">{fmt(m.log_loss, 3)}</td><td className="num">{fmt(m.ece, 3)}</td></tr>
      ))}</tbody>
    </table></div>
  );
}

function ImageTable({ rows }: { rows: [string, Metric][] }) {
  return (
    <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
      <thead><tr><th>Test set and model</th><th className="num">Tiles</th><th className="num">Wildfire share</th><th className="num">Accuracy</th><th className="num">Majority-class accuracy</th><th className="num">ROC AUC [95% CI]</th></tr></thead>
      <tbody>{rows.map(([n, m]) => (
        <tr key={n}><td>{n}</td><td className="num">{fmt(m.n, 0)}</td><td className="num">{fmt((m.wildfire_share ?? 0) * 100, 1)} %</td><td className="num">{fmt((m.accuracy ?? 0) * 100, 1)} %</td><td className="num">{fmt((m.majority_class_accuracy ?? 0) * 100, 1)} %</td><td className="num">{ci(m.roc_auc, m.roc_auc_ci95)}</td></tr>
      ))}</tbody>
    </table></div>
  );
}

export function ModelPage() {
  const [m, setM] = useState<Awaited<ReturnType<typeof api.model>> | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.model().then(setM).catch((e) => setErr(String(e.message ?? e))); }, []);
  if (err) return <ErrorBox title="Model status unavailable" msg={err} />;
  if (!m) return <Loading what="model status" />;
  const t = m.tabular, im = m.image;
  return (
    <div className="grid">
      <div className="page-head"><div><h1>Model</h1><p>Models trained on real data: the FPA-FOD fire records and the satellite tile set. They are evaluated on held-out years or held-out tiles, and compared with simple baselines. They are not connected to the synthetic simulator on the other pages.</p></div></div>
      {!m.available && (
        <Empty title="No predictive model has been trained">{m.reason}</Empty>
      )}
      {t && (<>
        <Panel title="Vulnerability: probability a fire becomes large (≥ 100 acres)" id="vuln">
          <p className="small muted">Inputs: location, day of year, cause, owner, state. Trained on {t.train_years[0]}–{t.train_years[1]}, validated {t.valid_years[0]}–{t.valid_years[1]}, scored once on {t.test_years[0]}–{t.test_years[1]} ({fmt(t.A_vulnerability.model.n, 0)} fires, {fmt(t.A_vulnerability.model.positives, 0)} large). No weather or terrain is available in this dataset.</p>
          <TabularTable rows={[["Gradient boosting (calibrated)", t.A_vulnerability.model], ["Baseline: state × month rate", t.A_vulnerability.baseline_state_month], ["Baseline: constant rate", t.A_vulnerability.baseline_constant]]} />
          <div className="row" style={{ alignItems: "flex-start", gap: 24, marginTop: 12 }}>
            <div style={{ flex: "0 1 360px" }}>
              <h3>Reliability on test years</h3>
              <ReliabilityChart id="rel-a" curves={[{ label: "Model", colour: "var(--accent)", pts: t.A_vulnerability.model.reliability }]} />
              <p className="small muted">Above the diagonal means under-predicting. The top bins over-predict: large fires were rarer in the test years ({fmt(t.A_vulnerability.model.positives / t.A_vulnerability.model.n * 100, 2)} %) than in training ({fmt(t.A_vulnerability.train_prevalence * 100, 2)} %).</p>
            </div>
            <div style={{ flex: "1 1 260px" }}>
              <h3>Permutation importance (AUC drop)</h3>
              <table><tbody>{Object.entries(t.A_vulnerability.permutation_importance_auc_drop as Record<string, number>).sort((a, b) => b[1] - a[1]).map(([k, v]) => (<tr key={k}><td>{k}</td><td className="num">{fmt(v, 3)}</td></tr>))}</tbody></table>
              <p className="small muted">Permutation importance shows what the model uses, not a cause.</p>
            </div>
          </div>
        </Panel>
        <Panel title="Ignition occurrence: any fire in a 1° cell in a week" id="ign">
          <p className="small muted">{t.B_ignition_occurrence.definition}. Held-out years as above ({fmt(t.B_ignition_occurrence.model.n, 0)} cell-weeks).</p>
          <TabularTable rows={[["Gradient boosting", t.B_ignition_occurrence.model], ["Baseline: cell × week climatology", t.B_ignition_occurrence.baseline_climatology_cell_week], ["Baseline: constant rate", t.B_ignition_occurrence.baseline_constant]]} />
          <p className="small muted" style={{ marginTop: 8 }}>The gain over climatology is small. Without weather the model can only learn seasonality and geography.</p>
        </Panel>
      </>)}
      {im && (
        <Panel title="Satellite tiles: wildfire or not" id="img">
          <p className="small muted">Small convolutional network trained from scratch on 64 × 64 tiles. File names give each tile's coordinates. Wildfire tiles lie at longitudes −80 to −57 and latitudes 45 to 58.5; no-wildfire tiles at −123 to −73 and 43.6 to 51.2. The label is therefore partly a place, and a model that sees only longitude and latitude is the control that matters.</p>
          <ImageTable rows={[["Given split · CNN", im.given_split.cnn], ["Given split · location only", im.given_split.location_only], ["Overlap region · CNN", im.given_split.cnn_overlap_region], ["Overlap region · location only", im.given_split.location_only_overlap_region], ["Tile-grouped split · CNN", im.grouped_split.cnn], ["Tile-grouped split · location only", im.grouped_split.location_only]]} />
          {[[im.given_split.location_only, im.given_split.cnn], [im.given_split.location_only_overlap_region, im.given_split.cnn_overlap_region], [im.grouped_split.location_only, im.grouped_split.cnn]].every(([l, c]: Metric[]) => l.roc_auc >= c.roc_auc) && <p style={{ marginTop: 8 }}><strong>Finding:</strong> coordinates alone separate the classes at least as well as the image network on every test set above. The image results therefore do not show that a model can see fire; they show the labels follow location.</p>}
          <p className="small muted" style={{ marginTop: 8 }}>Overlap region: tiles with longitude between −79.7 and −73.4, where both classes occur. Grouped split: whole 0.5° cells are held out, so no test tile shares a cell with a training tile.</p>
        </Panel>
      )}
      <Panel title="What these models do not do" id="limits">
        <ul className="small">
          <li>The simulator, optimiser and the Forecast page do not use them. The simulator runs on synthetic terrain; these models are on real US and Canadian records.</li>
          <li>FPA-FOD has no weather, terrain or fuel, so the models are close to climatology.</li>
          <li>Whether a tile shows an actual fire or only a burn scar is not known from the data supplied.</li>
        </ul>
      </Panel>
    </div>
  );
}
