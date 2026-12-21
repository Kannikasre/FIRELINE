import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { api } from "../lib/api";
import { Empty, ErrorBox, Loading, Panel, fmt } from "../components/ui";

type Dataset = Awaited<ReturnType<typeof api.dataset>>;

const LINEAGE = [
  ["Elevation, slope, aspect", "fireline.data.synthetic (smoothed random field)", "SYNTHETIC", "Real source planned: Copernicus DEM GLO-30"],
  ["Fuel class", "fireline.data.synthetic (thresholded random field)", "SYNTHETIC", "Real source planned: ESA WorldCover 2021"],
  ["Weather series", "scripted constants plus events (scenario YAML)", "SYNTHETIC", "A 3-day Open-Meteo sample exists in data/raw but is not used by the simulator yet"],
  ["Dead-fuel moisture", "Simard equilibrium moisture from temperature and humidity", "Derived", "Depends on the weather above"],
  ["Value at risk", "synthetic settlement peaks", "SYNTHETIC", "Real source planned: OpenStreetMap"],
];

export function DataPage() {
  const [d, setD] = useState<Dataset | null>(null);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { api.dataset().then(setD).catch((e) => setErr(String(e.message ?? e))); }, []);
  if (err) return <ErrorBox title="Dataset inventory unavailable" msg={err} />;
  if (!d) return <Loading what="dataset inventory" />;
  return (
    <div className="grid">
      <div className="page-head">
        <div>
          <h1>Data</h1>
          <p>What has been collected, where each layer on the 64×64 grid comes from, and what has gone wrong so far.</p>
        </div>
      </div>
      <Panel title="Data quality report" id="dq">
        {d.quality_report ? (<>
          <p className="small muted">FPA-FOD fire records 1992–2015 (real). {fmt(d.quality_report.rows_raw, 0)} rows read, {fmt(d.quality_report.rows_clean, 0)} kept.</p>
          <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
            <thead><tr><th>Check</th><th className="num">Value</th></tr></thead>
            <tbody>
              <tr><td>Dropped: coordinates outside the US range</td><td className="num">{fmt(d.quality_report.dropped_bad_geo, 0)}</td></tr>
              <tr><td>Dropped: non-positive size</td><td className="num">{fmt(d.quality_report.dropped_nonpositive_size, 0)}</td></tr>
              <tr><td>Dropped: discovery year disagrees with year field</td><td className="num">{fmt(d.quality_report.year_mismatch_dropped, 0)}</td></tr>
              <tr><td>Duplicate record IDs</td><td className="num">{fmt(d.quality_report.duplicate_fod_id, 0)}</td></tr>
              <tr><td>Cause missing or undefined</td><td className="num">{fmt(d.quality_report.cause_missing_or_undefined, 0)}</td></tr>
              <tr><td>Discovery time missing</td><td className="num">{fmt(d.quality_report.discovery_time_missing_share * 100, 1)} %</td></tr>
              <tr><td>Share of fires ≥ 100 acres</td><td className="num">{fmt(d.quality_report.large_share * 100, 2)} %</td></tr>
              {Object.entries(d.quality_report.splits as Record<string, { rows: number; large: number; years: number[] }>).map(([k, v]) => (
                <tr key={k}><td>Split “{k}” (years {v.years[0]}–{v.years[1]})</td><td className="num">{fmt(v.rows, 0)} rows, {fmt(v.large, 0)} large</td></tr>
              ))}
            </tbody>
          </table></div>
          {d.image_quality && <p className="small muted" style={{ marginTop: 8 }}>Satellite tiles: {fmt(d.image_quality.images, 0)} images; {d.image_quality.truncated_files_decoded_partially.length} truncated files were decoded partially and logged.</p>}
          <p className="small muted">No imputation was applied. Weather, terrain and fuel are not in this dataset.</p>
        </>) : (
          <Empty title="No data-quality report exists">
            Run <code>python scripts/build_fpa_dataset.py</code> to generate <code>reports/data_quality.json</code>.
          </Empty>
        )}
      </Panel>
      <Panel title={`Collected raw files (${d.files.length})`} id="files">
        {d.files.length === 0 ? <Empty title="No files in the manifest">Run <code>python scripts/fetch_data.py</code> on a networked machine.</Empty> : (
          <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
            <thead><tr><th>Source</th><th>File</th><th className="num">Bytes</th><th>Downloaded</th><th>Licence</th><th>SHA-256</th></tr></thead>
            <tbody>{d.files.map((f) => (
              <tr key={f.path}><td>{f.source}</td><td className="num" style={{ textAlign: "left" }}>{f.path}</td><td className="num">{fmt(f.bytes, 0)}</td><td>{f.downloaded}</td><td>{f.licence}</td><td className="num" style={{ textAlign: "left" }}>{String(f.sha256).slice(0, 12)}…</td></tr>
            ))}</tbody>
          </table></div>
        )}
      </Panel>
      <Panel title="Where each layer on the grid comes from" id="lineage">
        <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
          <thead><tr><th>Layer</th><th>Produced by</th><th>Status</th><th>Note</th></tr></thead>
          <tbody>{LINEAGE.map((r) => (<tr key={r[0]}><td>{r[0]}</td><td>{r[1]}</td><td>{r[2] === "SYNTHETIC" ? <span className="badge synthetic">SYNTHETIC</span> : r[2]}</td><td>{r[3]}</td></tr>))}</tbody>
        </table></div>
      </Panel>
      <Panel title={`Collection problems (${d.issues.length})`} id="issues">
        {d.issues.length === 0 ? <p className="small muted">None logged.</p> : (
          <div className="tablewrap" tabIndex={0} role="region" aria-label="Scrollable table"><table>
            <thead><tr><th>Date</th><th>Source</th><th>Problem</th></tr></thead>
            <tbody>{d.issues.map((r, i) => (<tr key={i}><td>{r[0]}</td><td>{r[1]}</td><td>{r[2]}</td></tr>))}</tbody>
          </table></div>
        )}
        <p className="small muted" style={{ marginTop: 8 }}>Everything the simulator and optimiser currently use is synthetic. See the <Link to="/compare">Compare</Link> page for results.</p>
      </Panel>
    </div>
  );
}
