import { useCallback, useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";
import { Flame, Moon, Trash2, UploadCloud } from "lucide-react";
import { ErrorBox, Loading, Panel, fmt } from "../components/ui";
import { fetchJson } from "../lib/core";

interface DS { id: string; name: string; kind: string; role: string; fmt: string; rows: number; cols: number; size_bytes: number; quality: number | null; status: string; tags: string[] }
const ROLES = ["terrain", "weather", "thermal"];

function putFile(file: File, onProgress: (p: number) => void): Promise<{ created: DS[] }> {
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("PUT", `/api/data/upload?filename=${encodeURIComponent(file.name)}`);
    x.upload.onprogress = (e) => e.lengthComputable && onProgress(e.loaded / e.total);
    x.onload = () => (x.status === 201 ? resolve(JSON.parse(x.responseText)) : reject(new Error(`${x.status}: ${JSON.parse(x.responseText || "{}").detail ?? x.responseText}`)));
    x.onerror = () => reject(new Error("Upload failed: the server did not respond."));
    x.send(file);
  });
}

export function DataLabPage() {
  const [list, setList] = useState<DS[] | null>(null);
  const [sel, setSel] = useState<string | null>(null);
  const [detail, setDetail] = useState<any>(null);
  const [mapping, setMapping] = useState<Record<string, string>>({});
  const [run, setRun] = useState<any>(null);
  const [msg, setMsg] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [prog, setProg] = useState<number | null>(null);
  const [drag, setDrag] = useState(false);
  const file = useRef<HTMLInputElement>(null);

  const refresh = useCallback(() => fetchJson<DS[]>("/api/data/datasets").then(setList).catch((e) => setErr(String(e))), []);
  useEffect(() => { refresh(); }, [refresh]);
  useEffect(() => {
    if (!sel) { setDetail(null); return; }
    setRun(null);
    fetchJson<any>(`/api/data/datasets/${sel}`).then((d) => { setDetail(d); setMapping(d.mapping.columns); const done = d.runs?.find((r: any) => r.status === "done"); if (done) setRun(done); }).catch((e) => setErr(String(e)));
  }, [sel]);

  const upload = async (files: FileList | File[]) => {
    setErr(null); setMsg(null);
    for (const f of Array.from(files)) {
      try { setProg(0); const r = await putFile(f, setProg); setMsg(`Uploaded ${f.name}: ${r.created.length} table(s) detected.`); await refresh(); setSel(r.created[0].id); }
      catch (e) { setErr(String((e as Error).message)); } finally { setProg(null); }
    }
  };
  const setRole = async (role: string) => {
    await fetchJson(`/api/data/datasets/${sel}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ role }) }).catch((e) => setErr(String(e)));
    const d = await fetchJson<any>(`/api/data/datasets/${sel}`); setDetail(d); setMapping(d.mapping.columns); refresh();
  };
  const saveMapping = async () => {
    try {
      await fetchJson(`/api/data/datasets/${sel}/mapping`, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ role: detail.dataset.role, columns: mapping, units: detail.mapping.units, unit_columns: detail.mapping.unit_columns }) });
      setMsg("Mapping saved."); setErr(null);
    } catch (e) { setErr(String(e)); }
  };
  const clean = async () => {
    setErr(null); setRun({ status: "running", progress: 0, stage: "starting" });
    try {
      const { run_id } = await fetchJson<{ run_id: string }>(`/api/data/datasets/${sel}/clean`, { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
      for (;;) {
        const r = await fetchJson<any>(`/api/data/runs/${run_id}`); setRun(r);
        if (r.status !== "running" && r.status !== "queued") break;
        await new Promise((res) => setTimeout(res, 350));
      }
      refresh();
    } catch (e) { setErr(String(e)); }
  };
  const remove = async (id: string) => {
    if (!confirm("Delete this dataset and its cleaning runs?")) return;
    await fetch(`/api/data/datasets/${id}`, { method: "DELETE" }); if (sel === id) setSel(null); refresh();
  };

  if (!list) return err ? <ErrorBox title="Data" msg={err} /> : <Loading what="datasets" />;
  const fields: string[] = detail ? [...(detail.canonical_fields[detail.dataset.role]?.req ?? []), ...(detail.canonical_fields[detail.dataset.role]?.opt ?? [])] : [];
  const rep = run?.report;
  return (
    <div className="eval">
      <div className="page-head"><h1>Data</h1><p>Bring your own files. They are stored only on this computer, cleaned with steps you can see, and then used by the Command and Blackout views.</p></div>
      {err && <ErrorBox title="Something went wrong" msg={err} />}
      {msg && <p className="small" role="status">{msg}</p>}
      <Panel title="1. Upload">
        <div className={`drop ${drag ? "over" : ""}`} onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); upload(e.dataTransfer.files); }}>
          <UploadCloud size={28} aria-hidden="true" />
          <p>Drop files here, or <button className="btn" onClick={() => file.current?.click()}>choose files</button></p>
          <p className="small muted">CSV, TSV, JSON, GeoJSON, Excel, zipped shapefile, GeoTIFF, NetCDF or a ZIP of several. Large-file limit applies. Terrain needs elevation, fuel density, land cover and x_m/y_m or cell_id; thermal packets need cell_id, source_id, thermal_value, event_step and available_step; weather needs wind_speed and wind_from_deg.</p>
          <input ref={file} type="file" multiple hidden onChange={(e) => e.target.files && upload(e.target.files)} aria-label="Choose files to upload" />
          {prog !== null && <progress value={prog} max={1} aria-label="Upload progress" />}
        </div>
      </Panel>
      <Panel title={`Library (${list.length})`}>
        <table className="tbl small"><thead><tr><th>Name</th><th>Type</th><th>Rows</th><th>Quality</th><th /></tr></thead><tbody>
          {list.map((d) => (
            <tr key={d.id} className={d.id === sel ? "selrow" : ""}>
              <td><button className="linkish" onClick={() => setSel(d.id)}>{d.name}</button> {d.tags.includes("UPLOADED") && <span className="badge">YOURS</span>}</td>
              <td>{d.role}</td><td className="num">{d.rows.toLocaleString()}</td><td className="num">{d.quality ?? "–"}</td>
              <td>{d.tags.includes("UPLOADED") && <button className="btn icon" aria-label={`Delete ${d.name}`} onClick={() => remove(d.id)}><Trash2 size={14} /></button>}</td>
            </tr>))}
        </tbody></table>
      </Panel>
      {detail && <>
        <Panel title={`2. Check what the file is: ${detail.dataset.name}`}>
          <label className="field">This file is
            <select value={detail.dataset.role} onChange={(e) => setRole(e.target.value)}>{ROLES.map((r) => <option key={r}>{r}</option>)}</select></label>
          <p className="small muted">Detected role: {detail.detection.role.role ?? "unknown"} (confidence {fmt((detail.detection.role.confidence ?? 0) * 100, 0)}%). Check the column mapping, then save it.</p>
          <table className="tbl small"><thead><tr><th>Your column</th><th>Means</th></tr></thead><tbody>
            {detail.preview.columns.map((c: string) => (
              <tr key={c}><td className="num">{c}</td><td>
                <select value={mapping[c] ?? ""} aria-label={`Meaning of ${c}`} onChange={(e) => setMapping((m) => { const n = { ...m }; if (e.target.value) n[c] = e.target.value; else delete n[c]; return n; })}>
                  <option value="">(ignore)</option>{fields.map((f) => <option key={f}>{f}</option>)}</select></td></tr>))}
          </tbody></table>
          <button className="btn" onClick={saveMapping}>Save mapping</button>
          <div className="tablewrap" tabIndex={0} role="region" aria-label="Preview of the first rows"><table className="tbl small"><thead><tr>{detail.preview.columns.map((c: string) => <th key={c}>{c}</th>)}</tr></thead>
            <tbody>{detail.preview.data.slice(0, 8).map((r: any[], i: number) => <tr key={i}>{r.map((v, j) => <td key={j} className="num">{v === null ? "·" : String(v)}</td>)}</tr>)}</tbody></table></div>
        </Panel>
        <Panel title="3. Clean">
          <p className="small">Steps (in order): {detail.default_pipeline.filter((s: any) => s.enabled).map((s: any) => s.name.replace(/_/g, " ")).join(" → ")}. Every change is logged; nothing is invented (imputed values are flagged, and thermal readings are never imputed).</p>
          <button className="btn primary" onClick={clean} disabled={run?.status === "running"}>Clean this dataset</button>
          {run?.status === "running" && <div role="status"><progress value={run.progress} max={1} aria-label="Cleaning progress" /> <span className="small">{run.stage}</span></div>}
          {run?.status === "error" && <ErrorBox title="Cleaning failed" msg={String(run.error)} />}
          {run?.status === "done" && rep && <>
            <dl className="kv small"><dt>Rows</dt><dd className="num">{rep.rows_before.toLocaleString()} → {rep.rows_after.toLocaleString()}</dd>
              <dt>Quality score</dt><dd className="num">{rep.before.quality_score} → {rep.after.quality_score}</dd><dt>Time</dt><dd className="num">{rep.seconds} s</dd></dl>
            <table className="tbl small"><caption>What was changed</caption><thead><tr><th>Step</th><th>Field</th><th>Action</th><th>Count</th></tr></thead><tbody>
              {rep.log.slice(0, 40).map((l: any, i: number) => <tr key={i}><td>{l.step}</td><td>{l.field}</td><td>{l.action.replace(/_/g, " ")}</td><td className="num">{l.n}</td></tr>)}</tbody></table>
            <h3>4. Use it</h3>
            <div className="row wrap">
              {detail.dataset.role === "terrain" && <Link className="btn primary" to={`/command?terrain=${run.id}`}><Flame size={14} /> Simulate fire on this terrain</Link>}
              {(detail.dataset.role === "thermal" || detail.dataset.role === "weather") && <Link className="btn primary" to="/blackout?custom=1"><Moon size={14} /> Estimate the fire from these packets</Link>}
              <a className="btn" href={`/api/data/runs/${run.id}/download`}>Download cleaned table</a>
            </div>
            {detail.dataset.role === "terrain" && <p className="small muted">The spread model was fitted on the Blackout core data; on other terrain it runs but is not validated.</p>}
          </>}
        </Panel>
      </>}
    </div>
  );
}
