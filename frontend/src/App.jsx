import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity, AlertTriangle, ArrowDown, ArrowUp, BarChart3, ChevronDown,
  ChevronRight, Database, FileUp, Layers, Minus, RefreshCw,
  RotateCcw, Server, Settings2, Sparkles, TrendingUp, Upload, X, Zap,
} from "lucide-react";
import PlotlyChart from "./components/PlotlyChart.jsx";
import ThemeSwitcher from "./components/ThemeSwitcher.jsx";
import { applyTheme, getStoredTheme } from "./theme.js";
import {
  fetchEvaluation, fetchHealth, fetchPredictions, fetchSimulation,
  fetchSingleRecommendation, generateSyntheticWorkload, resetWorkloadSource,
  uploadWorkloadCsv,
} from "./api.js";

/* ───────── colour tokens ───────── */
const C = {
  actual: "var(--color-neutral-100)",
  rf: "var(--color-accent)",
  baseline: "var(--color-warn)",
  lastVal: "var(--color-neutral-200)",
  predictive: "var(--color-good)",
  reactive: "var(--color-warn)",
  fixed: "var(--color-neutral-300)",
  peak: "var(--color-neutral-400)",
  littles: "var(--color-good)",
  bound: "var(--color-neutral-500)",
};

/* ─────────────────────────────────────────────────────────────────────
   Stat Card – a simple metric tile
   ───────────────────────────────────────────────────────────────────── */
function Stat({ label, value, sub, accent }) {
  return (
    <div className="bg-surface-1 border border-white/[0.04] rounded-card p-4 flex flex-col gap-1">
      <span className="text-[11px] text-neutral-500 font-medium uppercase tracking-wide">{label}</span>
      <span className={`text-xl font-semibold font-mono ${accent || "text-neutral-100"}`}>{value}</span>
      {sub && <span className="text-[11px] text-neutral-500">{sub}</span>}
    </div>
  );
}

/* ─────────────────────────────────────────────────────────────────────
   Panel – a card wrapper
   ───────────────────────────────────────────────────────────────────── */
function Panel({ title, subtitle, badge, children, className = "" }) {
  return (
    <section className={`bg-surface-1 border border-white/[0.04] rounded-card ${className}`}>
      {(title || subtitle) && (
        <div className="px-5 pt-4 pb-2 flex flex-wrap items-start justify-between gap-2">
          <div>
            {title && <h3 className="text-[13px] font-semibold text-neutral-200">{title}</h3>}
            {subtitle && <p className="text-[11px] text-neutral-500 mt-0.5 max-w-2xl">{subtitle}</p>}
          </div>
          {badge && (
            <span className="text-[10px] font-mono text-accent/80 bg-accent/[0.08] border border-accent/[0.12] px-2 py-0.5 rounded-md whitespace-nowrap">
              {badge}
            </span>
          )}
        </div>
      )}
      <div className="px-5 pb-5">{children}</div>
    </section>
  );
}

/* ─────────────────────────────────────────────────────────────────────
   Collapsible sidebar section
   ───────────────────────────────────────────────────────────────────── */
function SideSection({ title, defaultOpen = true, children }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div>
      <button
        onClick={() => setOpen((o) => !o)}
        className="w-full flex items-center justify-between text-[11px] font-semibold uppercase tracking-wider text-neutral-500 hover:text-neutral-400 transition py-1"
      >
        {title}
        {open ? <ChevronDown className="h-3 w-3" /> : <ChevronRight className="h-3 w-3" />}
      </button>
      {open && <div className="mt-2 space-y-3">{children}</div>}
    </div>
  );
}

/* ─────────────────────────────────────────────────────────────────────
   Slider row
   ───────────────────────────────────────────────────────────────────── */
function SliderRow({ label, value, displayValue, ...rest }) {
  return (
    <div>
      <div className="flex justify-between text-[11px] mb-1.5">
        <span className="text-neutral-500">{label}</span>
        <span className="font-mono text-neutral-300">{displayValue ?? value}</span>
      </div>
      <input type="range" value={value} {...rest} />
    </div>
  );
}

/* ═══════════════════════════════════════════════════════════════════════
   MAIN APP
   ═══════════════════════════════════════════════════════════════════════ */
export default function App() {
  // Apply stored theme on initial render
  useEffect(() => {
    const stored = getStoredTheme();
    applyTheme(stored);
  }, []);
  /* ── state ─────────────────────────── */
  const [activeTab, setActiveTab] = useState("forecast");
  const [sidebarOpen, setSidebarOpen] = useState(true); // sidebar toggles responsive drawer
  const [showDisclaimer, setShowDisclaimer] = useState(false);

  const [config, setConfig] = useState({
    windowSize: "1min",
    horizonSteps: 1,
    modelType: "random_forest",
    safetyFactor: 1.25,
    minConcurrency: 1,
    maxConcurrency: 40,
    enableBurstAdjustment: true,
    cooldownWindows: 3,
    hysteresisDeadband: 1,
    reactiveDelayWindows: 1,
    useCustomFixed: false,
    fixedConcurrency: 6,
    recentLimit: 240,
  });

  const [genParams, setGenParams] = useState({ nMinutes: 2880, baseDurationMs: 420, seed: 42 });
  const [showGenPanel, setShowGenPanel] = useState(false);

  const [calcInputs, setCalcInputs] = useState({
    predicted_invocations: 320, avg_duration_ms: 420, current_concurrency: 4,
    low_demand_streak: 0, rolling_std_invocations: 22, growth_rate: 0.15,
  });
  const [calcResult, setCalcResult] = useState(null);
  const [calcLoading, setCalcLoading] = useState(false);

  const [health, setHealth] = useState(null);
  const [predData, setPredData] = useState(null);
  const [simData, setSimData] = useState(null);
  const [evalData, setEvalData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [actionLoading, setActionLoading] = useState(false);
  const [error, setError] = useState(null);
  const [toast, setToast] = useState(null);
  const fileRef = useRef(null);

  const flash = useCallback((msg) => {
    setToast(msg);
    setTimeout(() => setToast((p) => (p === msg ? null : p)), 4000);
  }, []);

  /* ── data loading ──────────────────── */
  const load = useCallback(async (cfg) => {
    if (Number(cfg.minConcurrency) > Number(cfg.maxConcurrency)) {
      setError(`Min concurrency (${cfg.minConcurrency}) can't exceed max (${cfg.maxConcurrency}).`);
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const [h, p, s, e] = await Promise.all([
        fetchHealth(), fetchPredictions(cfg), fetchSimulation(cfg), fetchEvaluation(cfg),
      ]);
      setHealth(h); setPredData(p); setSimData(s); setEvalData(e);
    } catch (err) {
      setError(err.message || "Failed to reach FastAPI backend.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    const t = setTimeout(() => load(config), 200);
    return () => clearTimeout(t);
  }, [config, load]);

  const set = (k, v) => setConfig((p) => ({ ...p, [k]: v }));

  /* ── handlers ──────────────────────── */
  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setActionLoading(true); setError(null);
    try {
      const r = await uploadWorkloadCsv(file);
      flash(`Loaded ${r.rows_validated} rows from ${file.name}`);
      await load(config);
    } catch (err) { setError(`CSV error: ${err.message}`); }
    finally { setActionLoading(false); if (fileRef.current) fileRef.current.value = ""; }
  };

  const handleGenerate = async () => {
    setActionLoading(true); setError(null);
    try {
      const r = await generateSyntheticWorkload(genParams);
      flash(`Generated ${r.rows_generated} rows (seed ${genParams.seed})`);
      await load(config);
    } catch (err) { setError(err.message); }
    finally { setActionLoading(false); }
  };

  const handleReset = async () => {
    setActionLoading(true); setError(null);
    try { await resetWorkloadSource(); flash("Reset to default workload.csv"); await load(config); }
    catch (err) { setError(err.message); }
    finally { setActionLoading(false); }
  };

  const handleCalc = useCallback(async () => {
    setCalcLoading(true);
    try {
      const r = await fetchSingleRecommendation({
        predicted_invocations: Number(calcInputs.predicted_invocations),
        avg_duration_ms: Number(calcInputs.avg_duration_ms),
        window_seconds: config.windowSize === "5min" ? 300 : 60,
        horizon_steps: Number(config.horizonSteps),
        safety_factor: Number(config.safetyFactor),
        min_concurrency: Number(config.minConcurrency),
        max_concurrency: Number(config.maxConcurrency),
        current_concurrency: Number(calcInputs.current_concurrency),
        low_demand_streak: Number(calcInputs.low_demand_streak),
        rolling_std_invocations: Number(calcInputs.rolling_std_invocations),
        growth_rate: Number(calcInputs.growth_rate),
        enable_burst_adjustment: Boolean(config.enableBurstAdjustment),
        scale_down_cooldown_windows: Number(config.cooldownWindows),
        hysteresis_deadband: Number(config.hysteresisDeadband),
      });
      setCalcResult(r);
    } catch (err) { setError(err.message); }
    finally { setCalcLoading(false); }
  }, [calcInputs, config]);

  /* ── derived data ──────────────────── */
  const preds      = predData?.predictions || [];
  const nextFc     = predData?.next_window_forecast || null;
  const nextRec    = predData?.next_window_recommendation || null;
  const timeline   = simData?.timeline || [];
  const summaries  = simData?.summaries || {};
  const predSim    = summaries.predictive || {};
  const reactSim   = summaries.reactive || {};
  const rfM        = predData?.metrics?.random_forest || {};
  const baseM      = predData?.metrics?.baseline_rolling_mean || {};

  /* ── chart traces ──────────────────── */
  const ts = useMemo(() => preds.map((r) => r.target_timestamp || r.timestamp), [preds]);

  const demandTraces = useMemo(() => [
    { x: ts, y: preds.map((r) => r.target_invocations), type: "scatter", mode: "lines",
      name: "Actual", line: { color: C.actual, width: 1.5 } },
    { x: ts, y: preds.map((r) => r.predicted_random_forest), type: "scatter", mode: "lines",
      name: `Random Forest (+${config.horizonSteps}m)`, line: { color: C.rf, width: 2 } },
    { x: ts, y: preds.map((r) => r.predicted_baseline_rolling_mean), type: "scatter", mode: "lines",
      name: "Baseline (rolling mean)", line: { color: C.baseline, width: 1.4, dash: "dot" } },
    { x: ts, y: preds.map((r) => r.predicted_baseline_last_value), type: "scatter", mode: "lines",
      name: "Baseline (last obs)", line: { color: C.lastVal, width: 1.2, dash: "dash" }, visible: "legendonly" },
  ], [preds, ts, config.horizonSteps]);

  const concTraces = useMemo(() => [
    { x: ts, y: preds.map((r) => r.recommended_concurrency), type: "scatter", mode: "lines",
      name: "Recommended", line: { color: C.predictive, width: 2.2, shape: "hv" },
      fill: "tozeroy", fillcolor: "rgba(52,211,153,0.07)" },
    { x: ts, y: preds.map((r) => r.estimated_peak_concurrency), type: "scatter", mode: "lines",
      name: "Est. peak", line: { color: C.peak, width: 1.5, dash: "dash" } },
    { x: ts, y: preds.map((r) => r.littles_law_avg_concurrency), type: "scatter", mode: "lines",
      name: "Little's law avg", line: { color: C.littles, width: 1.5 } },
    { x: ts, y: ts.map(() => Number(config.minConcurrency)), type: "scatter", mode: "lines",
      name: "Min", line: { color: C.bound, width: 1, dash: "dot" } },
    { x: ts, y: ts.map(() => Number(config.maxConcurrency)), type: "scatter", mode: "lines",
      name: "Max", line: { color: C.bound, width: 1, dash: "dot" } },
  ], [preds, ts, config.minConcurrency, config.maxConcurrency]);

  const simTs = useMemo(() => timeline.map((r) => r.timestamp), [timeline]);

  const policyTraces = useMemo(() => {
    const fc = simData?.config?.resolved_fixed_concurrency ?? config.fixedConcurrency;
    return [
      { x: simTs, y: timeline.map((r) => r.required_peak_concurrency), type: "scatter", mode: "lines",
        name: "Required peak", line: { color: C.actual, width: 1.6 } },
      { x: simTs, y: timeline.map((r) => r.predictive_warm_concurrency), type: "scatter", mode: "lines",
        name: "Predictive", line: { color: C.predictive, width: 2, shape: "hv" } },
      { x: simTs, y: timeline.map((r) => r.reactive_warm_concurrency), type: "scatter", mode: "lines",
        name: "Reactive", line: { color: C.reactive, width: 1.5, dash: "dash", shape: "hv" } },
      { x: simTs, y: timeline.map((r) => r.fixed_warm_concurrency), type: "scatter", mode: "lines",
        name: `Fixed (${fc})`, line: { color: C.fixed, width: 1.5, dash: "dot" } },
    ];
  }, [timeline, simTs, simData, config.fixedConcurrency]);

  const cumColdTraces = useMemo(() => [
    { x: simTs, y: timeline.map((r) => r.fixed_cum_cold_sandboxes), type: "scatter", mode: "lines",
      name: "Fixed", line: { color: C.fixed, width: 1.6 } },
    { x: simTs, y: timeline.map((r) => r.reactive_cum_cold_sandboxes), type: "scatter", mode: "lines",
      name: "Reactive", line: { color: C.reactive, width: 1.8 } },
    { x: simTs, y: timeline.map((r) => r.predictive_cum_cold_sandboxes), type: "scatter", mode: "lines",
      name: "Predictive", line: { color: C.predictive, width: 2 } },
  ], [timeline, simTs]);

  const tradeoffTraces = useMemo(() => {
    const f = summaries.fixed || {}, r = summaries.reactive || {}, p = summaries.predictive || {};
    const lbl = ["Fixed", "Reactive", "Predictive"];
    return [
      { x: lbl, y: [f.cold_start_exposure_rate_pct||0, r.cold_start_exposure_rate_pct||0, p.cold_start_exposure_rate_pct||0],
        name: "Cold-start rate %", type: "bar", marker: { color: C.reactive }, yaxis: "y", offsetgroup: 1 },
      { x: lbl, y: [f.capacity_utilization_pct||0, r.capacity_utilization_pct||0, p.capacity_utilization_pct||0],
        name: "Utilisation %", type: "bar", marker: { color: C.rf }, yaxis: "y2", offsetgroup: 2 },
    ];
  }, [summaries]);

  const regimeTraces = useMemo(() => {
    const br = evalData?.forecast_evaluation?.by_regime_test_metrics || {};
    const k = Object.keys(br);
    return [
      { x: k, y: k.map((r) => br[r]?.baseline_rolling_mean?.mae||0), name: "Baseline MAE", type: "bar", marker: { color: C.baseline } },
      { x: k, y: k.map((r) => br[r]?.random_forest?.mae||0), name: "RF MAE", type: "bar", marker: { color: C.rf } },
    ];
  }, [evalData]);

  const fiTraces = useMemo(() => {
    const fi = evalData?.feature_importances || {};
    const e = Object.entries(fi).reverse();
    return [{ x: e.map(([,v])=>v), y: e.map(([k])=>k), type: "bar", orientation: "h", name: "Importance", marker: { color: C.rf } }];
  }, [evalData]);

  /* ── tabs config ───────────────────── */
  const tabs = [
    { id: "forecast", label: "Forecast", icon: TrendingUp },
    { id: "simulator", label: "Simulator", icon: Layers },
    { id: "evaluation", label: "Evaluation", icon: BarChart3 },
  ];

  const scalingIcon = (action) => {
    if (action === "scale_up") return <ArrowUp className="h-3 w-3 text-good" />;
    if (action === "scale_down") return <ArrowDown className="h-3 w-3 text-warn" />;
    return <Minus className="h-3 w-3 text-neutral-500" />;
  };

  /* ───────────────────────────────────────────────────────────────────
     RENDER
     ─────────────────────────────────────────────────────────────────── */
  return (
    <div className="min-h-screen flex flex-col bg-surface-0">

      {/* ╔══════ HEADER ══════╗ */}
      <header className="sticky top-0 z-30 bg-surface-0/80 backdrop-blur-sm border-b border-white/[0.04] px-4 md:px-6 h-12 flex items-center justify-between gap-4">
        <div className="flex items-center gap-2.5">
          <Zap className="h-4 w-4 text-accent" />
          <span className="text-sm font-semibold tracking-tight">Warm Lambda AI</span>
          <span className="hidden sm:inline text-[10px] text-neutral-600 ml-1">Predictive Concurrency Optimizer</span>
        </div>

        <div className="flex items-center gap-2">
          {/* dataset pill */}
          <div className="hidden md:flex items-center gap-1.5 text-[10px] text-neutral-500 bg-surface-1 border border-white/[0.04] rounded-md px-2.5 py-1">
            <Database className="h-3 w-3" />
            <span className="max-w-[180px] truncate">{predData?.active_source_label || "Default workload"}</span>
            {predData?.is_custom_telemetry && (
              <button onClick={handleReset} className="ml-1 text-warn hover:text-warn/80 flex items-center gap-0.5">
                <RotateCcw className="h-2.5 w-2.5" /> reset
              </button>
            )}
          </div>

          {/* health dot */}
          <div className="flex items-center gap-1.5 text-[10px]">
            <span className={`h-1.5 w-1.5 rounded-full ${health?.status === "healthy" ? "bg-good" : "bg-warn animate-pulse"}`} />
            <span className="text-neutral-500 hidden sm:inline">{health?.status === "healthy" ? "API connected" : "Connecting…"}</span>
          </div>

          {/* disclaimer toggle */}
          <button
            onClick={() => setShowDisclaimer((p) => !p)}
            className={`text-[10px] px-2 py-1 rounded-md border transition ${
              showDisclaimer ? "bg-warn/10 border-warn/20 text-warn" : "bg-surface-2 border-white/[0.04] text-neutral-500 hover:text-neutral-400"
            }`}
          >
            Assumptions
          </button>

          {/* sidebar toggle */}
          <button
            onClick={() => setSidebarOpen((p) => !p)}
            className="p-1.5 rounded-md bg-surface-2 border border-white/[0.04] text-neutral-500 hover:text-neutral-300 transition"
            title="Toggle settings"
          >
            <Settings2 className="h-3.5 w-3.5" />
          </button>

          {/* refresh */}
          <button
            onClick={() => load(config)}
            disabled={loading}
            className="p-1.5 rounded-md bg-surface-2 border border-white/[0.04] text-neutral-500 hover:text-neutral-300 transition"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin text-accent" : ""}`} />
          </button>
          {/* theme selector */}
          <ThemeSwitcher />
        </div>
      </header>

      {/* ── disclaimer banner ── */}
      {showDisclaimer && (
        <div className="bg-warn/[0.04] border-b border-warn/10 px-6 py-3 text-[11px] text-neutral-400 leading-relaxed">
          <div className="max-w-6xl mx-auto space-y-1.5">
            <p><strong className="text-warn/90">Simulated metrics.</strong> Cold-start counts are discrete-time proxies based on sandbox shortfall — not real cloud measurements.</p>
            <p><strong className="text-accent/80">Little's Law</strong> gives time-averaged concurrency (L = λ × d). Sub-minute bursts need additional headroom from the safety factor and burst buffer.</p>
            <p><strong className="text-neutral-400">Synthetic data only.</strong> Performance on real production workloads may differ significantly. No cloud infrastructure is modified.</p>
          </div>
        </div>
      )}

      {/* ── toast ── */}
      {toast && (
        <div className="fixed bottom-4 right-4 z-50 flex items-center gap-2 px-3.5 py-2.5 rounded-lg bg-good/90 text-surface-0 text-xs font-medium shadow-lg">
          <Sparkles className="h-3.5 w-3.5" />
          <span>{toast}</span>
        </div>
      )}

      {/* ╔══════ BODY ══════╗ */}
      <div className="flex-1 flex">

        {/* ╔══════ SIDEBAR ══════╗ */}
        {sidebarOpen && (
          <aside className="w-72 shrink-0 border-r border-white/[0.04] bg-surface-0 overflow-y-auto p-4 space-y-5 text-[11px]">

            {/* Data source */}
            <SideSection title="Data Source">
              <label className="flex flex-col items-center gap-1.5 border border-dashed border-white/[0.06] rounded-lg p-3 cursor-pointer hover:border-accent/30 transition text-center">
                <Upload className="h-4 w-4 text-neutral-500" />
                <span className="text-neutral-400 font-medium">
                  {actionLoading ? "Processing…" : "Upload CSV"}
                </span>
                <span className="text-[10px] text-neutral-600">timestamp · invocations · avg_duration_ms</span>
                <input ref={fileRef} type="file" accept=".csv" onChange={handleUpload} disabled={actionLoading} className="hidden" />
              </label>

              <button
                onClick={() => setShowGenPanel((p) => !p)}
                className="w-full flex items-center justify-between px-3 py-2 rounded-lg bg-surface-2 border border-white/[0.04] text-neutral-400 hover:text-neutral-300 transition"
              >
                <span className="flex items-center gap-1.5"><Sparkles className="h-3 w-3 text-good/60" /> Generate sample</span>
                <span className="text-[9px] text-neutral-600">{showGenPanel ? "hide" : "show"}</span>
              </button>

              {showGenPanel && (
                <div className="p-3 rounded-lg bg-surface-2 border border-white/[0.04] space-y-2.5">
                  <div>
                    <label className="text-neutral-500 block mb-1">Windows</label>
                    <input type="number" min={180} max={10080} step={180} value={genParams.nMinutes}
                      onChange={(e) => setGenParams((p) => ({ ...p, nMinutes: Number(e.target.value) }))}
                      className="w-full px-2 py-1.5 rounded bg-surface-1 border border-white/[0.04] font-mono text-neutral-300"
                    />
                  </div>
                  <SliderRow label="Duration" value={genParams.baseDurationMs} displayValue={`${genParams.baseDurationMs} ms`}
                    min={50} max={1200} step={10}
                    onChange={(e) => setGenParams((p) => ({ ...p, baseDurationMs: Number(e.target.value) }))}
                  />
                  <div>
                    <label className="text-neutral-500 block mb-1">Seed</label>
                    <input type="number" min={1} max={99999} value={genParams.seed}
                      onChange={(e) => setGenParams((p) => ({ ...p, seed: Number(e.target.value) }))}
                      className="w-full px-2 py-1.5 rounded bg-surface-1 border border-white/[0.04] font-mono text-neutral-300"
                    />
                  </div>
                  <button onClick={handleGenerate} disabled={actionLoading}
                    className="w-full py-2 rounded-lg bg-accent/90 hover:bg-accent text-surface-0 font-semibold transition disabled:opacity-40">
                    {actionLoading ? "Generating…" : "Generate & Retrain"}
                  </button>
                </div>
              )}
            </SideSection>

            <div className="border-t border-white/[0.04]" />

            {/* Forecast */}
            <SideSection title="Forecast">
              <div>
                <span className="text-neutral-500 block mb-1.5">Horizon (steps ahead)</span>
                <div className="grid grid-cols-4 gap-1">
                  {[1, 3, 5, 10].map((h) => (
                    <button key={h} onClick={() => set("horizonSteps", h)}
                      className={`py-1.5 rounded font-mono text-[11px] border transition ${
                        config.horizonSteps === h
                          ? "bg-accent/15 border-accent/30 text-accent font-semibold"
                          : "bg-surface-2 border-white/[0.04] text-neutral-500 hover:text-neutral-300"
                      }`}
                    >+{h}m</button>
                  ))}
                </div>
              </div>
              <div>
                <span className="text-neutral-500 block mb-1.5">Window</span>
                <div className="grid grid-cols-2 gap-1">
                  {["1min", "5min"].map((w) => (
                    <button key={w} onClick={() => set("windowSize", w)}
                      className={`py-1.5 rounded font-mono text-[11px] border transition ${
                        config.windowSize === w
                          ? "bg-accent/15 border-accent/30 text-accent font-semibold"
                          : "bg-surface-2 border-white/[0.04] text-neutral-500 hover:text-neutral-300"
                      }`}
                    >{w}</button>
                  ))}
                </div>
              </div>
              <div>
                <span className="text-neutral-500 block mb-1.5">Model</span>
                <select value={config.modelType} onChange={(e) => set("modelType", e.target.value)}
                  className="w-full px-2 py-1.5 rounded bg-surface-2 border border-white/[0.04] text-neutral-300 text-[11px]"
                >
                  <option value="random_forest">Random Forest</option>
                  <option value="baseline_rolling_mean">Rolling Mean</option>
                  <option value="baseline_last_value">Last Observation</option>
                </select>
              </div>
            </SideSection>

            <div className="border-t border-white/[0.04]" />

            {/* Sizing */}
            <SideSection title="Sizing & Hysteresis">
              <SliderRow label="Safety factor" value={config.safetyFactor} displayValue={`${Number(config.safetyFactor).toFixed(2)}×`}
                min={1.0} max={2.5} step={0.05} onChange={(e) => set("safetyFactor", Number(e.target.value))}
              />
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label className="text-neutral-500 block mb-1">Min</label>
                  <input type="number" min={0} max={500} value={config.minConcurrency}
                    onChange={(e) => set("minConcurrency", Number(e.target.value))}
                    className="w-full px-2 py-1.5 rounded bg-surface-2 border border-white/[0.04] font-mono text-neutral-300"
                  />
                </div>
                <div>
                  <label className="text-neutral-500 block mb-1">Max</label>
                  <input type="number" min={1} max={1000} value={config.maxConcurrency}
                    onChange={(e) => set("maxConcurrency", Number(e.target.value))}
                    className="w-full px-2 py-1.5 rounded bg-surface-2 border border-white/[0.04] font-mono text-neutral-300"
                  />
                </div>
              </div>
              <label className="flex items-center justify-between cursor-pointer">
                <span className="text-neutral-400">Burst buffer</span>
                <input type="checkbox" checked={config.enableBurstAdjustment}
                  onChange={(e) => set("enableBurstAdjustment", e.target.checked)}
                  className="h-3.5 w-3.5 rounded accent-accent bg-surface-2"
                />
              </label>
              <SliderRow label="Cooldown" value={config.cooldownWindows} displayValue={`${config.cooldownWindows} win`}
                min={0} max={10} step={1} onChange={(e) => set("cooldownWindows", Number(e.target.value))}
              />
              <SliderRow label="Deadband" value={config.hysteresisDeadband} displayValue={`${config.hysteresisDeadband} unit${config.hysteresisDeadband === 1 ? "" : "s"}`}
                min={0} max={5} step={1} onChange={(e) => set("hysteresisDeadband", Number(e.target.value))}
              />
              <label className="flex items-center justify-between cursor-pointer">
                <span className="text-neutral-400">Custom fixed capacity</span>
                <input type="checkbox" checked={config.useCustomFixed}
                  onChange={(e) => set("useCustomFixed", e.target.checked)}
                  className="h-3.5 w-3.5 rounded accent-accent bg-surface-2"
                />
              </label>
              {config.useCustomFixed && (
                <SliderRow label="Fixed units" value={config.fixedConcurrency} displayValue={config.fixedConcurrency}
                  min={Math.max(0, config.minConcurrency)} max={Math.max(1, config.maxConcurrency)}
                  onChange={(e) => set("fixedConcurrency", Number(e.target.value))}
                />
              )}
              <SliderRow label="Chart range" value={config.recentLimit} displayValue={`${config.recentLimit} pts`}
                min={60} max={430} step={10} onChange={(e) => set("recentLimit", Number(e.target.value))}
              />
            </SideSection>
          </aside>
        )}

        {/* ╔══════ MAIN ══════╗ */}
        <main className="flex-1 overflow-x-hidden p-4 md:p-5 space-y-4">

          {/* error */}
          {error && (
            <div className="flex items-start justify-between gap-3 p-3 rounded-card bg-bad/[0.06] border border-bad/20 text-[12px] text-bad/90">
              <div className="flex items-start gap-2">
                <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
                <div><p className="font-medium">Error</p><p className="text-[11px] mt-0.5 text-neutral-400">{error}</p></div>
              </div>
              <button onClick={() => setError(null)} className="p-1 hover:bg-bad/10 rounded"><X className="h-3 w-3" /></button>
            </div>
          )}

          {/* fallback */}
          {predData?.fallback_used && (
            <div className="flex items-center gap-2 p-3 rounded-card bg-warn/[0.06] border border-warn/15 text-[11px] text-warn/80">
              <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
              <span><strong>Fallback:</strong> {predData.fallback_reason} — using baseline.</span>
            </div>
          )}

          {/* ── Stats Row ── */}
          <section className="grid grid-cols-2 sm:grid-cols-3 xl:grid-cols-5 gap-3">
            <Stat label="Next forecast"
              value={nextFc ? `${nextFc.predicted_invocations.toFixed(0)} inv` : "—"}
              sub={nextFc ? `now: ${nextFc.current_invocations.toFixed(0)} inv` : undefined}
            />
            <Stat label="Warm pool"
              value={nextRec ? `${nextRec.recommended_concurrency}` : "—"}
              sub={nextRec ? nextRec.scaling_action.replace("_", " ") : undefined}
              accent="text-good"
            />
            <Stat label="L_avg / Peak"
              value={nextRec ? `${nextRec.littles_law_avg_concurrency.toFixed(1)} / ${nextRec.estimated_peak_concurrency.toFixed(1)}` : "—"}
              sub={nextRec ? `λ = ${nextRec.predicted_arrival_rate_rps.toFixed(2)} req/s` : undefined}
            />
            <Stat label="Cold-start rate"
              value={predSim.cold_start_exposure_rate_pct !== undefined ? `${predSim.cold_start_exposure_rate_pct.toFixed(3)}%` : "—"}
              sub={`predictive: ${predSim.simulated_cold_start_sandboxes ?? 0} · reactive: ${reactSim.simulated_cold_start_sandboxes ?? 0}`}
            />
            <Stat label="RF test MAE"
              value={rfM.mae ? `${rfM.mae.toFixed(2)}` : "—"}
              sub={rfM.rmse ? `RMSE ${rfM.rmse.toFixed(2)} · base MAE ${baseM.mae?.toFixed(2) ?? "—"}` : undefined}
            />
          </section>

          {/* ── Tab bar ── */}
          <div className="flex items-center gap-1 border-b border-white/[0.04] pb-px">
            {tabs.map((t) => {
              const Icon = t.icon;
              const active = activeTab === t.id;
              return (
                <button key={t.id} onClick={() => setActiveTab(t.id)}
                  className={`flex items-center gap-1.5 px-3 py-2 text-[12px] font-medium border-b-2 transition ${
                    active ? "border-accent text-neutral-200" : "border-transparent text-neutral-500 hover:text-neutral-400"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {t.label}
                </button>
              );
            })}
            {loading && (
              <span className="ml-auto flex items-center gap-1.5 text-[10px] text-accent/70">
                <RefreshCw className="h-3 w-3 animate-spin" /> loading…
              </span>
            )}
          </div>

          {/* ═══════════════════════════════════════════════
              TAB: Forecast
             ═══════════════════════════════════════════════ */}
          {activeTab === "forecast" && (
            <div className="space-y-4">
              <Panel
                title="Actual vs. Predicted Demand"
                subtitle={`Strictly causal ${config.horizonSteps}-step-ahead forecasts on held-out test data`}
                badge={predData?.model_used || config.modelType}
              >
                <PlotlyChart data={demandTraces} height={340}
                  layout={{ xaxis: { title: "Time" }, yaxis: { title: "Invocations / window" } }}
                />
              </Panel>

              <Panel
                title="Concurrency Sizing"
                subtitle="Recommended warm pool vs. Little's Law average and estimated peak"
                badge={`${Number(config.safetyFactor).toFixed(2)}× safety · [${config.minConcurrency}, ${config.maxConcurrency}]`}
              >
                <PlotlyChart data={concTraces} height={340}
                  layout={{ xaxis: { title: "Time" }, yaxis: { title: "Concurrent sandboxes" } }}
                />
              </Panel>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                {/* audit card */}
                <Panel title="Recommendation Audit" subtitle="Breakdown from the latest window">
                  {nextRec ? (
                    <div className="space-y-3 text-[11px]">
                      <div className="p-2.5 rounded-lg bg-surface-2 border border-white/[0.04] font-mono text-good/80 text-[11px] leading-relaxed">
                        {nextRec.reason}
                      </div>
                      <div className="grid grid-cols-3 gap-2">
                        {[
                          ["Pool", `${nextRec.recommended_concurrency}`],
                          ["Action", nextRec.scaling_action],
                          ["λ", `${nextRec.predicted_arrival_rate_rps} rps`],
                          ["Duration", `${nextRec.avg_duration_seconds}s`],
                          ["L_avg", nextRec.littles_law_avg_concurrency],
                          ["Burst +", nextRec.burst_buffer_concurrency],
                          ["Peak est.", nextRec.estimated_peak_concurrency],
                          ["Unbounded", nextRec.unbounded_target_concurrency],
                          ["Clamped", nextRec.clamped_by_bounds],
                        ].map(([k, v]) => (
                          <div key={k} className="p-2 rounded bg-surface-2 border border-white/[0.04]">
                            <div className="text-[10px] text-neutral-600">{k}</div>
                            <div className="font-mono text-neutral-300 mt-0.5">{v}</div>
                          </div>
                        ))}
                      </div>
                    </div>
                  ) : (
                    <p className="text-neutral-600 text-[11px]">Waiting for data…</p>
                  )}
                </Panel>

                {/* what-if calculator */}
                <Panel title="What-If Calculator" subtitle="Test custom inputs against the recommendation engine">
                  <div className="grid grid-cols-3 gap-2 text-[11px] mb-3">
                    {[
                      ["Invocations", "predicted_invocations"],
                      ["Duration (ms)", "avg_duration_ms"],
                      ["Current pool", "current_concurrency"],
                      ["Low-demand streak", "low_demand_streak"],
                      ["Rolling std", "rolling_std_invocations"],
                    ].map(([label, key]) => (
                      <div key={key}>
                        <label className="text-neutral-600 block mb-1">{label}</label>
                        <input type="number" min={0} value={calcInputs[key]}
                          onChange={(e) => setCalcInputs((p) => ({ ...p, [key]: e.target.value }))}
                          className="w-full px-2 py-1.5 rounded bg-surface-2 border border-white/[0.04] font-mono text-neutral-300"
                        />
                      </div>
                    ))}
                    <div className="flex items-end">
                      <button onClick={handleCalc} disabled={calcLoading}
                        className="w-full py-1.5 rounded-lg bg-accent/80 hover:bg-accent text-surface-0 font-semibold transition disabled:opacity-40 text-[11px]">
                        {calcLoading ? "…" : "Compute"}
                      </button>
                    </div>
                  </div>
                  {calcResult && (
                    <div className="p-2.5 rounded-lg bg-surface-2 border border-white/[0.04] text-[11px]">
                      <div className="flex items-center justify-between">
                        <span className="font-mono text-good font-medium">
                          {calcResult.recommended_concurrency} units
                        </span>
                        <span className="flex items-center gap-1 text-neutral-500">
                          {scalingIcon(calcResult.scaling_action)}
                          {calcResult.scaling_action}
                        </span>
                      </div>
                      <p className="text-neutral-500 font-mono text-[10px] mt-1">{calcResult.reason}</p>
                    </div>
                  )}
                </Panel>
              </div>
            </div>
          )}

          {/* ═══════════════════════════════════════════════
              TAB: Simulator
             ═══════════════════════════════════════════════ */}
          {activeTab === "simulator" && (
            <div className="space-y-4">
              {/* comparison table */}
              <Panel
                title="Policy Comparison"
                subtitle={`Same bounds [${config.minConcurrency}, ${config.maxConcurrency}] across all strategies · ${predSim.total_invocations?.toLocaleString() || "—"} invocations over ${predSim.windows_evaluated || "—"} test windows`}
              >
                <div className="overflow-x-auto -mx-1">
                  <table className="w-full text-left text-[11px]">
                    <thead>
                      <tr className="border-b border-white/[0.04] text-neutral-500">
                        <th className="py-2 px-2 font-medium">Strategy</th>
                        <th className="py-2 px-2 font-medium">Cold sandboxes</th>
                        <th className="py-2 px-2 font-medium">Exposed inv.</th>
                        <th className="py-2 px-2 font-medium">Cold rate %</th>
                        <th className="py-2 px-2 font-medium">Windows w/ cold %</th>
                        <th className="py-2 px-2 font-medium">Avg warm</th>
                        <th className="py-2 px-2 font-medium">Avg idle</th>
                        <th className="py-2 px-2 font-medium">Utilisation %</th>
                        <th className="py-2 px-2 font-medium">Shortfall</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono">
                      {(simData?.comparison_table || []).map((row) => {
                        const best = row.policy === "predictive";
                        return (
                          <tr key={row.policy} className={`border-b border-white/[0.02] ${best ? "text-good/90" : "text-neutral-400"}`}>
                            <td className="py-2 px-2 font-sans font-semibold capitalize">{row.policy}</td>
                            <td className="py-2 px-2">{row.simulated_cold_start_sandboxes}</td>
                            <td className="py-2 px-2">{row.simulated_cold_exposed_invocations}</td>
                            <td className="py-2 px-2">{row.cold_start_exposure_rate_pct?.toFixed(3)}%</td>
                            <td className="py-2 px-2">{row.cold_start_window_rate_pct?.toFixed(2)}%</td>
                            <td className="py-2 px-2">{row.avg_warm_concurrency?.toFixed(2)}</td>
                            <td className="py-2 px-2">{row.avg_idle_warm_concurrency?.toFixed(2)}</td>
                            <td className="py-2 px-2">{row.capacity_utilization_pct?.toFixed(1)}%</td>
                            <td className="py-2 px-2">{row.total_concurrency_shortfall}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </Panel>

              <Panel title="Provisioned Capacity Timeline" subtitle="Warm concurrency vs. required peak across strategies">
                <PlotlyChart data={policyTraces} height={360}
                  layout={{ xaxis: { title: "Time" }, yaxis: { title: "Sandboxes" } }}
                />
              </Panel>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <Panel title="Cumulative Cold Starts" subtitle="Lower is better">
                  <PlotlyChart data={cumColdTraces} height={300}
                    layout={{ xaxis: { title: "Time" }, yaxis: { title: "Cumulative cold sandboxes" } }}
                  />
                </Panel>
                <Panel title="Cold-Start Rate vs. Utilisation" subtitle="The fundamental trade-off">
                  <PlotlyChart data={tradeoffTraces} height={300}
                    layout={{
                      barmode: "group", hovermode: "x unified",
                      yaxis: { title: "Cold-start rate %" },
                      yaxis2: { title: "Utilisation %", overlaying: "y", side: "right" },
                    }}
                  />
                </Panel>
              </div>
            </div>
          )}

          {/* ═══════════════════════════════════════════════
              TAB: Evaluation
             ═══════════════════════════════════════════════ */}
          {activeTab === "evaluation" && (
            <div className="space-y-4">
              <Panel title={`Test Split Forecast Accuracy (horizon +${config.horizonSteps})`}
                subtitle="Evaluated on unseen future windows with zero data leakage"
              >
                <div className="overflow-x-auto -mx-1">
                  <table className="w-full text-left text-[11px]">
                    <thead>
                      <tr className="border-b border-white/[0.04] text-neutral-500">
                        <th className="py-2 px-2 font-medium">Method</th>
                        <th className="py-2 px-2 font-medium">MAE</th>
                        <th className="py-2 px-2 font-medium">RMSE</th>
                        <th className="py-2 px-2 font-medium">vs. Baseline</th>
                      </tr>
                    </thead>
                    <tbody className="font-mono">
                      {[
                        { k: "baseline_rolling_mean", n: "Rolling Mean Baseline" },
                        { k: "baseline_last_value", n: "Last Observation Baseline" },
                        { k: "random_forest", n: "Random Forest", hl: true },
                      ].map((item) => {
                        const m = evalData?.forecast_evaluation?.overall_test_metrics?.[item.k] || {};
                        const bm = evalData?.forecast_evaluation?.overall_test_metrics?.baseline_rolling_mean?.mae || 1;
                        const rel = m.mae ? (((m.mae - bm) / bm) * 100).toFixed(1) : "0.0";
                        return (
                          <tr key={item.k} className={`border-b border-white/[0.02] ${item.hl ? "text-accent" : "text-neutral-400"}`}>
                            <td className="py-2 px-2 font-sans font-medium">{item.n}</td>
                            <td className="py-2 px-2">{m.mae?.toFixed(2) ?? "—"}</td>
                            <td className="py-2 px-2">{m.rmse?.toFixed(2) ?? "—"}</td>
                            <td className="py-2 px-2">{Number(rel) <= 0 ? `${rel}%` : `+${rel}%`}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </Panel>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                <Panel title="MAE by Traffic Regime" subtitle="Baseline vs. Random Forest across workload phases">
                  <PlotlyChart data={regimeTraces} height={300}
                    layout={{ barmode: "group", xaxis: { title: "Regime" }, yaxis: { title: "MAE" } }}
                  />
                </Panel>
                <Panel title="Feature Importance" subtitle="Gini importance from Random Forest">
                  <PlotlyChart data={fiTraces} height={300}
                    layout={{ margin: { l: 130, r: 16, t: 20, b: 40 }, xaxis: { title: "Importance" } }}
                  />
                </Panel>
              </div>

              {/* trade-off notes */}
              {evalData?.tradeoff_analysis?.length > 0 && (
                <Panel title="Trade-offs & Limitations">
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-2">
                    {evalData.tradeoff_analysis.map((note, i) => (
                      <div key={i} className="p-3 rounded-lg bg-surface-2 border border-white/[0.04] text-[11px] text-neutral-500 leading-relaxed">
                        {note}
                      </div>
                    ))}
                  </div>
                </Panel>
              )}
            </div>
          )}

        </main>
      </div>
    </div>
  );
}
