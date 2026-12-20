import { useEffect, useRef, useState } from "react";
import { motion } from "motion/react";
import { Database } from "lucide-react";
import { num } from "../api.js";
import { Empty, Pill, Section } from "./ui.jsx";

const TABLES = {
  dim_month: { x: 9, y: 16, note: "Apr–Sep 2005 (the dim_date)" },
  dim_repayment_status: { x: 9, y: 62, note: "-2 … 9 status codes" },
  fact_statement: { x: 30, y: 38, fact: true, note: "grain: client × month" },
  fact_credit_account: { x: 30, y: 86, fact: true, note: "grain: account + outcome" },
  dim_client: { x: 51, y: 16, note: "demographics, age band" },
  dim_limit_band: { x: 51, y: 62, note: "credit-limit bands" },
  fact_risk_score: { x: 72, y: 26, fact: true, note: "grain: run × test client" },
  fact_model_evaluation: { x: 72, y: 60, fact: true, note: "grain: run × model" },
  fact_feature_importance: { x: 72, y: 92, fact: true, note: "grain: run × method × feature" },
  dim_pipeline_run: { x: 92, y: 40, note: "one Airflow DAG run" },
  dim_ml_model: { x: 92, y: 80, note: "candidate models" }
};
const LINKS = [["fact_statement", "dim_month"], ["fact_statement", "dim_repayment_status"], ["fact_statement", "dim_client"],
  ["fact_statement", "dim_limit_band"], ["fact_credit_account", "dim_client"], ["fact_credit_account", "dim_limit_band"],
  ["fact_risk_score", "dim_client"], ["fact_risk_score", "dim_limit_band"], ["fact_risk_score", "dim_pipeline_run"],
  ["fact_model_evaluation", "dim_pipeline_run"], ["fact_model_evaluation", "dim_ml_model"],
  ["fact_feature_importance", "dim_pipeline_run"], ["fact_feature_importance", "dim_ml_model"]];
const VIEWS = ["v_statements", "v_monthly_portfolio", "v_default_by_segment", "v_risk_tiers", "v_model_leaderboard"];

export default function WarehouseSection({ warehouse }) {
  const box = useRef(null);
  const [size, setSize] = useState({ w: 1000, h: 520 });
  useEffect(() => {
    const observer = new ResizeObserver(([e]) => setSize({ w: e.contentRect.width, h: e.contentRect.height }));
    if (box.current) observer.observe(box.current);
    return () => observer.disconnect();
  }, []);
  const counts = warehouse?.counts || {};
  const at = (name) => [(TABLES[name].x / 100) * size.w, (TABLES[name].y / 100) * size.h];

  return (
    <Section id="warehouse" eyebrow="Supabase · star schema" title="Data Warehouse"
      intro="APEX Finance's dim_/fact_ warehouse pattern, rebuilt for credit risk. The Airflow DAG loads the statement star in parallel with training, then appends each run's evaluation, risk scores and feature importance."
      right={warehouse ? (
        <div className="flex flex-wrap gap-2 items-center">
          <Pill tone={warehouse.backend?.startsWith("Supabase") ? "brand" : "default"}><Database size={12} /> {warehouse.backend}</Pill>
          {warehouse.schema ? <Pill>schema {warehouse.schema}</Pill> : null}
        </div>
      ) : null}>
      {!warehouse ? <Empty>Warehouse not reachable yet.</Empty> : (
        <>
          <div ref={box} className="relative h-[540px] hidden md:block bg-black/30 border border-white/10 rounded-xl">
            <svg className="absolute inset-0 w-full h-full pointer-events-none">
              {LINKS.map(([a, b]) => {
                const [x1, y1] = at(a), [x2, y2] = at(b);
                return <path key={a + b} d={`M${x1} ${y1} C${(x1 + x2) / 2} ${y1} ${(x1 + x2) / 2} ${y2} ${x2} ${y2}`} fill="none"
                  stroke={TABLES[a].fact ? "rgba(255,69,51,0.35)" : "rgba(255,255,255,0.2)"} strokeWidth="1.4" />;
              })}
            </svg>
            {Object.entries(TABLES).map(([name, t]) => (
              <motion.div key={name} whileHover={{ scale: 1.05 }}
                className={`absolute -translate-x-1/2 -translate-y-1/2 w-[170px] rounded-lg border px-3 py-2 bg-black/85 ${t.fact ? "border-brand-primary/50" : "border-white/15"}`}
                style={{ left: `${t.x}%`, top: `${t.y}%` }}>
                <p className={`text-[10px] uppercase tracking-widest ${t.fact ? "text-brand-primary" : "text-sky-300"}`}>{t.fact ? "fact" : "dimension"}</p>
                <p className="text-sm font-medium truncate">{name}</p>
                <p className="text-[11px] text-gray-400 truncate">{t.note}</p>
                <p className="text-xs text-gray-200 tabular-nums mt-0.5">{(counts[name] ?? 0).toLocaleString()} rows</p>
              </motion.div>
            ))}
          </div>
          <div className="md:hidden grid grid-cols-1 gap-2">
            {Object.entries(TABLES).map(([name, t]) => (
              <div key={name} className="flex justify-between bg-black/30 border border-white/10 rounded-md px-3 py-2 text-sm">
                <span>{name}</span><span className="text-gray-400 tabular-nums">{(counts[name] ?? 0).toLocaleString()}</span>
              </div>
            ))}
          </div>
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mt-6">
            <div className="bg-black/30 border border-white/10 rounded-xl p-5">
              <h3 className="text-xl mb-2">Analytics views</h3>
              <p className="text-sm text-gray-400 mb-3">Mirroring APEX's v_transactions / v_analytics_* views; the AI Analyst queries these.</p>
              <div className="flex flex-wrap gap-2">{VIEWS.map((v) => <Pill key={v}>{v}</Pill>)}</div>
            </div>
            <div className="bg-black/30 border border-white/10 rounded-xl p-5">
              <h3 className="text-xl mb-2">Pipeline runs</h3>
              {warehouse.runs?.length ? (
                <table className="min-w-full text-xs tabular-nums">
                  <thead className="text-gray-400 uppercase tracking-wider"><tr className="border-b border-white/10">
                    <th className="text-left py-2">Run</th><th className="text-left py-2">Winner</th><th className="text-right py-2">ROC-AUC</th><th className="text-right py-2">F1</th></tr></thead>
                  <tbody>{warehouse.runs.map((r) => (
                    <tr key={r.run_key} className="border-b border-white/5"><td className="py-2 pr-2 truncate max-w-[220px]">{r.run_key}</td>
                      <td className="py-2">{r.model}</td><td className="py-2 text-right">{num(r.test_roc_auc)}</td><td className="py-2 text-right">{num(r.test_f1)}</td></tr>
                  ))}</tbody>
                </table>
              ) : <p className="text-sm text-gray-400">No runs loaded yet.</p>}
            </div>
          </div>
        </>
      )}
    </Section>
  );
}
