import { useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Bar, BarChart, CartesianGrid, Cell, ErrorBar, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BRAND, MUTED, money, num, pct, plotUrl } from "../api.js";
import Contributions from "./Contributions.jsx";
import { ChartTip, Empty, Panel, Pill, Section, axisProps } from "./ui.jsx";

const CASE_TITLES = { caught_defaulter: "Caught defaulter", missed_defaulter: "Missed defaulter", reliable_payer: "Reliable payer" };
const FIGURES = [["roc_curves", "ROC curves"], ["pr_curves", "Precision–recall"], ["confusion_matrix", "Confusion matrix"],
  ["calibration", "Calibration"], ["model_comparison", "Model comparison"], ["score_distribution", "Score distribution"],
  ["error_by_status", "Error by repayment status"], ["shap_beeswarm", "SHAP beeswarm"], ["shap_bar", "SHAP importance"],
  ["shap_dependence_1", "SHAP dependence #1"], ["shap_dependence_2", "SHAP dependence #2"], ["permutation_importance", "Permutation importance"],
  ["shap_waterfall_caught_defaulter", "Waterfall: caught defaulter"], ["shap_waterfall_missed_defaulter", "Waterfall: missed defaulter"],
  ["shap_waterfall_reliable_payer", "Waterfall: reliable payer"]];

export default function ExplainSection({ data }) {
  const [zoom, setZoom] = useState(null);
  if (!data) return <Section id="explain" eyebrow="Part C" title="Interpretability"><Empty>No results yet.</Empty></Section>;
  const shapRows = data.global_shap.slice(0, 12).map((r, i) => ({ ...r, color: i < 3 ? BRAND : MUTED }));
  const perm = data.permutation_importance.slice(0, 12).map((r, i) => ({ ...r, importance_mean: Math.max(r.importance_mean, 0), color: i < 3 ? BRAND : MUTED }));
  const unit = data.shap_unit;

  return (
    <Section id="explain" eyebrow="Part C · Model interpretability" title="Why the model decides"
      intro={`Global and local explanations of the winning ${data.winner.label}: SHAP values (${unit} of default) on 1,000 held-out clients, plus permutation importance measured as the ROC-AUC lost when one raw column is shuffled.`}>
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Panel title="Global SHAP importance" subtitle={`Mean |SHAP|: average push on a client's predicted risk (${unit}).`}>
          <ResponsiveContainer width="100%" height={380}>
            <BarChart data={shapRows} layout="vertical" margin={{ top: 0, right: 30, left: 10, bottom: 0 }}>
              <CartesianGrid horizontal={false} />
              <XAxis type="number" {...axisProps} tickFormatter={(v) => num(v, 2)} />
              <YAxis type="category" dataKey="feature" {...axisProps} width={150} tick={{ fontSize: 11 }} />
              <Tooltip cursor={{ fill: "rgba(255,255,255,0.05)" }} content={<ChartTip title={(p) => p[0].payload.feature}
                rows={(p) => [["Mean |SHAP|", num(p[0].value, 4)], ["Meaning", data.glossary[p[0].payload.feature] || "–"]]} />} />
              <Bar dataKey="mean_abs_shap" radius={[0, 4, 4, 0]} maxBarSize={16}>{shapRows.map((r) => <Cell key={r.feature} fill={r.color} />)}</Bar>
            </BarChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title="Permutation importance" subtitle="Drop in test ROC-AUC when the raw column is shuffled (5 repeats, ± 1 sd).">
          <ResponsiveContainer width="100%" height={380}>
            <BarChart data={perm} layout="vertical" margin={{ top: 0, right: 30, left: 10, bottom: 0 }}>
              <CartesianGrid horizontal={false} />
              <XAxis type="number" {...axisProps} tickFormatter={(v) => num(v, 3)} />
              <YAxis type="category" dataKey="feature" {...axisProps} width={110} tick={{ fontSize: 11 }} />
              <Tooltip cursor={{ fill: "rgba(255,255,255,0.05)" }} content={<ChartTip title={(p) => p[0].payload.feature}
                rows={(p) => [["AUC drop", `${num(p[0].payload.importance_mean, 4)} ± ${num(p[0].payload.importance_std, 4)}`]]} />} />
              <Bar dataKey="importance_mean" radius={[0, 4, 4, 0]} maxBarSize={16}>
                {perm.map((r) => <Cell key={r.feature} fill={r.color} />)}
                <ErrorBar dataKey="importance_std" width={4} stroke="rgba(255,255,255,0.6)" direction="x" />
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Panel>
      </div>

      <h3 className="text-2xl mt-8 mb-4">Local explanations</h3>
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        {data.local_explanations.map((c) => (
          <Panel key={c.case} title={CASE_TITLES[c.case] || c.case}
            subtitle={`Client #${c.client_id} · age ${c.age} · limit ${money(c.credit_limit)}`}>
            <div className="flex flex-wrap gap-2 mb-3">
              <Pill tone={c.actual ? "bad" : "good"}>actual: {c.actual ? "defaulted" : "paid"}</Pill>
              <Pill tone="brand">predicted risk {pct(c.probability)}</Pill>
              <Pill>average client {pct(c.base_probability)}</Pill>
            </div>
            <Contributions items={c.contributions.slice(0, 7)} unit={c.unit} />
          </Panel>
        ))}
      </div>

      <h3 className="text-2xl mt-8 mb-4">Report figures <span className="text-sm text-gray-400">written by the evaluate and explain tasks</span></h3>
      <div className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-5 gap-3">
        {FIGURES.map(([name, label]) => (
          <motion.button key={name} onClick={() => setZoom([name, label])} className="text-left rounded-lg overflow-hidden border border-white/10 bg-white"
            whileHover={{ scale: 1.03 }}>
            <img src={plotUrl(name, data.generated_at)} alt={label} loading="lazy" className="w-full h-32 object-contain bg-white" />
            <p className="text-xs px-3 py-2 bg-black/80 text-gray-200">{label}</p>
          </motion.button>
        ))}
      </div>
      <AnimatePresence>
        {zoom && (
          <motion.div className="fixed inset-0 z-[80] bg-black/85 backdrop-blur-sm grid place-items-center p-4" onClick={() => setZoom(null)}
            initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0 }}>
            <motion.img src={plotUrl(zoom[0], data.generated_at)} alt={zoom[1]} className="max-h-[88vh] max-w-[92vw] rounded-lg bg-white p-3"
              initial={{ scale: 0.92 }} animate={{ scale: 1 }} />
          </motion.div>
        )}
      </AnimatePresence>
    </Section>
  );
}
