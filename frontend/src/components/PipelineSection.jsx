import { useCallback, useEffect, useRef, useState } from "react";
import { motion } from "motion/react";
import { ExternalLink, Play, RefreshCw } from "lucide-react";
import { api, AIRFLOW_UI, num, pct } from "../api.js";
import { Kpi, Pill, Section, stagger } from "./ui.jsx";

const NODES = [
  { id: "ingest", label: "Ingest", note: "UCI download", x: 9, y: 14 },
  { id: "validate", label: "Validate", note: "10 quality checks", x: 29, y: 14 },
  { id: "preprocess", label: "Preprocess", note: "clean + split", x: 50, y: 14 },
  { id: "train_model", label: "Train ×4", note: "random search", x: 71, y: 14, mapped: 4 },
  { id: "select_best", label: "Select best", note: "CV ROC-AUC", x: 91, y: 14 },
  { id: "load_star_schema", label: "Star schema", note: "statement facts", x: 29, y: 52 },
  { id: "explain", label: "Explain", note: "SHAP + permutation", x: 71, y: 52 },
  { id: "evaluate", label: "Evaluate", note: "held-out test", x: 91, y: 52 },
  { id: "publish_dashboard", label: "Publish", note: "dashboard.json", x: 29, y: 88 },
  { id: "load_ml_results", label: "Load results", note: "ML facts", x: 50, y: 88 }
];
const EDGES = [["ingest", "validate"], ["validate", "preprocess"], ["preprocess", "train_model"], ["train_model", "select_best"],
  ["preprocess", "load_star_schema"], ["select_best", "explain"], ["select_best", "evaluate"], ["explain", "load_ml_results"],
  ["evaluate", "load_ml_results"], ["load_star_schema", "load_ml_results"], ["load_ml_results", "publish_dashboard"]];
const STATE_STYLE = {
  success: "border-emerald-400/50 shadow-[inset_3px_0_0_#34d399]",
  running: "border-brand-primary shadow-[inset_3px_0_0_#ff4533,0_0_0_3px_rgba(255,69,51,0.2)]",
  queued: "border-brand-primary/60 shadow-[inset_3px_0_0_#ff4533]",
  scheduled: "border-brand-primary/60 shadow-[inset_3px_0_0_#ff4533]",
  up_for_retry: "border-amber-400/60 shadow-[inset_3px_0_0_#fbbf24]",
  failed: "border-red-500 shadow-[inset_3px_0_0_#ef4444]",
  upstream_failed: "border-red-500/60 shadow-[inset_3px_0_0_#ef4444]",
  none: "border-white/15 shadow-[inset_3px_0_0_rgba(255,255,255,0.25)]"
};
const BAR = { success: "bg-emerald-400", running: "bg-brand-primary", failed: "bg-red-500", none: "bg-white/20" };

function aggregate(states) {
  if (!states.length) return "none";
  for (const s of ["failed", "upstream_failed", "running", "up_for_retry", "queued", "scheduled"]) if (states.includes(s)) return s;
  return states.every((s) => s === "success") ? "success" : "none";
}

function DagGraph({ tasks, fallback }) {
  const box = useRef(null);
  const [size, setSize] = useState({ w: 900, h: 360 });
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setSize({ w: entry.contentRect.width, h: entry.contentRect.height }));
    if (box.current) observer.observe(box.current);
    return () => observer.disconnect();
  }, []);
  const state = (id) => (fallback ? "success" : aggregate(tasks.filter((t) => t.task_id === id).map((t) => t.state || "none")));
  const at = (id) => { const n = NODES.find((m) => m.id === id); return [(n.x / 100) * size.w, (n.y / 100) * size.h]; };
  return (
    <div ref={box} className="relative h-[360px] md:h-[330px]">
      <svg className="absolute inset-0 w-full h-full overflow-visible pointer-events-none">
        {EDGES.map(([a, b]) => {
          const [x1, y1] = at(a), [x2, y2] = at(b);
          const d = Math.abs(y1 - y2) < 2 ? `M${x1} ${y1} L${x2} ${y2}` : `M${x1} ${y1} C${x1} ${(y1 + y2) / 2} ${x2} ${(y1 + y2) / 2} ${x2} ${y2}`;
          const from = state(a), to = state(b);
          const edge = from === "success" && ["running", "queued", "scheduled"].includes(to) ? "running" : from === "success" && to === "success" ? "success" : "";
          return <path key={`${a}-${b}`} d={d} className="dag-edge" data-state={edge} />;
        })}
      </svg>
      {NODES.map((node) => {
        const s = state(node.id);
        const own = tasks.filter((t) => t.task_id === node.id);
        const seconds = own.reduce((sum, t) => sum + (t.duration || 0), 0);
        return (
          <motion.div key={node.id} layout
            className={`absolute -translate-x-1/2 -translate-y-1/2 w-[17%] min-w-[96px] max-w-[150px] rounded-lg border bg-black/75 backdrop-blur px-3 py-2 ${STATE_STYLE[s] || STATE_STYLE.none}`}
            style={{ left: `${node.x}%`, top: `${node.y}%` }}>
            <p className="text-sm font-medium truncate">{node.label}</p>
            <p className="text-[11px] text-gray-400 truncate">{!fallback && s === "success" && seconds ? `${seconds.toFixed(1)} s` : !fallback && s !== "none" ? s.replace("_", " ") : node.note}</p>
            {node.mapped ? (
              <div className="flex gap-1 mt-1.5">
                {Array.from({ length: node.mapped }, (_, i) => {
                  const ms = fallback ? "success" : own.find((t) => t.map_index === i)?.state || "none";
                  return <span key={i} className={`h-1 flex-1 rounded ${BAR[ms] || BAR.none}`} />;
                })}
              </div>
            ) : null}
          </motion.div>
        );
      })}
    </div>
  );
}

export default function PipelineSection({ data, onRunFinished }) {
  const [status, setStatus] = useState(null);
  const [airflow, setAirflow] = useState("checking");
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);
  const last = useRef(null);
  const timer = useRef(null);

  const refresh = useCallback(async () => {
    clearTimeout(timer.current);
    let delay = 20000;
    try {
      const s = await api.status();
      setStatus(s);
      setAirflow("online");
      const state = s.run?.state;
      if (["running", "queued"].includes(state)) delay = 4000;
      if (last.current && ["running", "queued"].includes(last.current) && state === "success") onRunFinished?.();
      last.current = state;
    } catch {
      setAirflow("offline");
    }
    timer.current = setTimeout(refresh, delay);
  }, [onRunFinished]);
  useEffect(() => { refresh(); return () => clearTimeout(timer.current); }, [refresh]);

  async function trigger() {
    setBusy(true);
    setMessage("");
    try {
      const run = await api.run();
      setMessage(`Triggered ${run.dag_run_id}`);
      last.current = "queued";
      setTimeout(refresh, 1500);
    } catch (e) {
      setMessage(`Could not trigger the DAG: ${e.message}`);
    } finally {
      setBusy(false);
    }
  }

  const run = status?.run;
  const active = ["running", "queued"].includes(run?.state);
  const w = data?.winner;
  const d = data?.dataset;
  const checks = d ? Object.values(d.quality_checks) : [];

  return (
    <Section id="pipeline" eyebrow="Part A · Docker + Apache Airflow" title="Pipeline Control"
      intro="The Airflow DAG apex_credit_risk_pipeline. Tasks light up as the scheduler runs them; the four model searches run as mapped tasks."
      right={
        <div className="flex flex-wrap items-center gap-2">
          <Pill tone={airflow === "online" ? "good" : airflow === "offline" ? "bad" : "default"}>
            ● Airflow {airflow === "online" ? `online${run ? ` · ${run.state}` : ""}` : airflow === "offline" ? "offline · showing last published run" : "checking…"}
          </Pill>
          <motion.a href={AIRFLOW_UI} target="_blank" rel="noreferrer" className="text-sm rounded-full border border-white/15 bg-black/30 px-4 py-2 inline-flex items-center gap-2" whileHover={{ scale: 1.04 }}>
            Airflow UI <ExternalLink size={14} />
          </motion.a>
          <motion.button onClick={refresh} className="rounded-full border border-white/15 bg-black/30 w-9 h-9 grid place-items-center" whileHover={{ scale: 1.06 }} aria-label="Refresh status">
            <RefreshCw size={15} />
          </motion.button>
          <motion.button onClick={trigger} disabled={busy || active || airflow !== "online"}
            className="bg-white text-black rounded-full font-medium px-5 py-2 inline-flex items-center gap-2 disabled:opacity-50"
            whileHover={{ scale: 1.04 }} whileTap={{ scale: 0.96 }}>
            <Play size={15} fill="black" /> {active ? "Running…" : "Run pipeline"}
          </motion.button>
        </div>
      }>
      <div className="bg-black/30 border border-white/10 rounded-xl p-4 md:p-6">
        <div className="overflow-x-auto"><div className="min-w-[820px] px-2">
          <DagGraph tasks={status?.tasks || []} fallback={airflow !== "online" && Boolean(data)} />
        </div></div>
        <div className="flex flex-wrap gap-x-6 gap-y-1 text-xs text-gray-400 mt-2">
          <span>Run: <span className="text-gray-200">{run?.dag_run_id || data?.run_key || "–"}</span></span>
          {run?.start_date ? <span>Started: <span className="text-gray-200">{new Date(run.start_date).toLocaleString()}</span></span> : null}
          {message ? <span className="text-brand-primary">{message}</span> : null}
          <span className="ml-auto flex gap-3"><span className="text-emerald-300">■ success</span><span className="text-brand-primary">■ running</span><span className="text-red-400">■ failed</span></span>
        </div>
      </div>

      <motion.div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mt-6" variants={stagger(0.05)} initial="hidden" whileInView="show" viewport={{ once: true }}>
        <Kpi label="Test ROC-AUC" value={num(w?.roc_auc)} note={w ? `${w.label} · CV ${num(data.leaderboard.find((l) => l.model === w.model)?.cv_roc_auc)}` : "run the DAG"} accent />
        <Kpi label="PR-AUC" value={num(w?.pr_auc)} note={data ? `no-skill baseline ${num(data.prevalence)}` : ""} />
        <Kpi label="Defaulters caught (recall)" value={pct(w?.recall)} note={w ? `precision ${pct(w.precision)} at threshold ${num(w.threshold, 2)}` : ""} />
        <Kpi label="F1 score" value={num(w?.f1)} note={w ? `vs ${num(w.at_0_5?.f1)} at the default 0.5 threshold` : ""} />
      </motion.div>

      {d ? (
        <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-px mt-4 rounded-xl overflow-hidden border border-white/10 bg-white/10 text-sm">
          {[["Raw rows", d.raw_rows.toLocaleString(), `${d.raw_columns} columns · ${d.source.replace("_", " ")}`],
            ["Clean rows", d.clean_rows.toLocaleString(), `${d.raw_rows - d.clean_rows} duplicates removed`],
            ["Train / test", `${d.n_train.toLocaleString()} / ${d.n_test.toLocaleString()}`, "stratified 80/20"],
            ["Features", `${d.n_engineered_features} → ${d.n_encoded_features}`, "engineered → encoded"],
            ["Default rate", pct(d.default_rate), "class imbalance"],
            ["Quality gate", `${checks.filter(Boolean).length}/${checks.length}`, "checks passed"]].map(([k, v, n]) => (
            <div key={k} className="bg-black/60 p-4">
              <p className="text-xs uppercase tracking-wider text-gray-400">{k}</p>
              <p className="text-xl mt-1 tabular-nums">{v}</p>
              <p className="text-xs text-gray-500 mt-0.5">{n}</p>
            </div>
          ))}
        </div>
      ) : null}
    </Section>
  );
}
