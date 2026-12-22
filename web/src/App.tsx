import { useEffect, useRef, useState } from "react";
import { NavLink, Route, Routes, useLocation } from "react-router-dom";
import { BarChart3, CircleHelp, Database, Flame, LineChart, Moon, SlidersHorizontal, Sun, TrendingUp } from "lucide-react";
import { AppProvider, useApp } from "./state/ScenarioContext";
import { SyntheticBadge, clock } from "./components/ui";
import { DataLabPage } from "./pages/DataLabPage";
import { ScenarioPage } from "./pages/ScenarioPage";
import { ForecastPage } from "./pages/ForecastPage";
import { OperatePage } from "./pages/OperatePage";
import { ComparePage } from "./pages/ComparePage";
import { ModelPage } from "./pages/ModelPage";
import { CommandPage } from "./pages/CommandPage";
import { BlackoutPage } from "./pages/BlackoutPage";
import { EvaluatePage } from "./pages/EvaluatePage";

const NAV = [
  { to: "/command", label: "Command", icon: Flame },
  { to: "/blackout", label: "Blackout", icon: Moon },
  { to: "/evaluate", label: "Evaluate", icon: BarChart3 },
  { to: "/data", label: "Data", icon: Database },
  { to: "/scenario", label: "Legacy: Scenario", icon: SlidersHorizontal },
  { to: "/forecast", label: "Legacy: Forecast", icon: TrendingUp },
  { to: "/operate", label: "Legacy: Operate", icon: Flame },
  { to: "/compare", label: "Legacy: Compare", icon: BarChart3 },
  { to: "/model", label: "Model", icon: LineChart },
];

function Shell() {
  const { meta, params, scenario, run, frame } = useApp();
  const loc = useLocation();
  const [theme, setTheme] = useState<string>(() => localStorage.getItem("theme") ?? (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light"));
  const help = useRef<HTMLDialogElement>(null);
  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem("theme", theme); }, [theme]);
  useEffect(() => {
    const k = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.key === "?" && !/INPUT|SELECT|TEXTAREA/.test(t.tagName)) { help.current?.showModal(); }
    };
    window.addEventListener("keydown", k);
    return () => window.removeEventListener("keydown", k);
  }, []);
  const status = run.status === "running" ? "Running" : run.status === "done" ? "Run complete" : run.status === "error" ? "Run failed" : "No run yet";
  const search = loc.search;
  const stepMin = meta?.constants.step_minutes ?? 10;
  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand"><Flame size={18} aria-hidden="true" />Fireline</div>
        {["/command", "/blackout", "/evaluate", "/data", "/"].includes(loc.pathname) ? (
          <div className="ctx" aria-label="Data context"><span><strong>Core terrain: real 64×64 dataset grid, 100 m cells, 10-minute steps</strong></span><span>units, ignitions and asset values are assumptions</span></div>
        ) : loc.pathname === "/model" ? (
          <div className="ctx" aria-label="Data context"><span><strong>Real records (FPA-FOD, satellite tiles)</strong></span><span>not connected to the synthetic simulator</span></div>
        ) : (
        <div className="ctx" aria-label="Scenario context">
            <span><strong>{scenario?.name ?? "…"}</strong></span>
            {meta?.data_mode === "SYNTHETIC" || scenario?.synthetic ? <SyntheticBadge /> : <span className="badge ok">REAL DATA</span>}
            <span>seed <strong className="num">{params.seed}</strong></span>
            <span>t = <strong className="num">{clock(frame * stepMin)}</strong></span>
            <span role="status">{status}</span>
          </div>
        )}
        <button className="btn icon" aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`} title="Toggle theme" onClick={() => setTheme(theme === "dark" ? "light" : "dark")}>
          {theme === "dark" ? <Sun size={16} aria-hidden="true" /> : <Moon size={16} aria-hidden="true" />}
        </button>
        <button className="btn icon" aria-label="Help and keyboard shortcuts" title="Help (?)" onClick={() => help.current?.showModal()}><CircleHelp size={16} aria-hidden="true" /></button>
      </header>
      <nav className="rail" aria-label="Workflow">
        <ul>
          {NAV.map((n, i) => (
            <li key={n.to}>
              <NavLink to={{ pathname: n.to, search }} title={n.label}>
                <span className="step" aria-hidden="true">{i + 1}</span><n.icon size={16} aria-hidden="true" /><span className="lbl">{n.label}</span>
              </NavLink>
            </li>
          ))}
        </ul>
      </nav>
      <main className="main" id="main">
        <Routes>
          <Route path="/" element={<CommandPage />} />
          <Route path="/command" element={<CommandPage />} />
          <Route path="/blackout" element={<BlackoutPage />} />
          <Route path="/evaluate" element={<EvaluatePage />} />
          <Route path="/data" element={<DataLabPage />} />
          <Route path="/scenario" element={<ScenarioPage />} />
          <Route path="/forecast" element={<ForecastPage />} />
          <Route path="/operate" element={<OperatePage />} />
          <Route path="/compare" element={<ComparePage />} />
          <Route path="/model" element={<ModelPage />} />
        </Routes>
      </main>
      <dialog ref={help} aria-labelledby="help-title">
        <h2 id="help-title">Keyboard shortcuts</h2>
        <dl className="kv" style={{ margin: "12px 0" }}>
          <dt>Space</dt><dd>Play or pause</dd><dt>← →</dt><dd>Step one 10-minute interval</dd>
          <dt>[ ]</dt><dd>Slower, faster</dd><dt>L</dt><dd>Show or hide the layer panel</dd>
          <dt>Alt + arrows</dt><dd>Move the selected cell (map focused)</dd><dt>?</dt><dd>This help</dd>
        </dl>
        <p className="small muted">All terrain, fuel, value and weather shown here are synthetic. Fuel and unit parameters are uncalibrated assumptions.</p>
        <form method="dialog" style={{ marginTop: 12 }}><button className="btn primary" autoFocus>Close</button></form>
      </dialog>
    </div>
  );
}

export function App() {
  return (
    <AppProvider>
      <Shell />
    </AppProvider>
  );
}
