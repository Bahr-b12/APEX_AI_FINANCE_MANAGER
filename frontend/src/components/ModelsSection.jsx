import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BLUE, BRAND, MUTED, SERIES, money, num, pct } from "../api.js";
import { ChartTip, Empty, Panel, Pill, Section, axisProps } from "./ui.jsx";

const SEGMENTS = { latest_status: "Sep status", education: "Education", age_band: "Age band", limit_band: "Credit limit", marriage: "Marriage" };

function CurveChart({ curves, kind, winner, reference }) {
  const entries = Object.entries(curves);
  return (
    <ResponsiveContainer width="100%" height={300}>
      <LineChart margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
        <CartesianGrid />
        <XAxis type="number" dataKey="x" domain={[0, 1]} {...axisProps} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v) => v.toFixed(1)}
          label={{ value: kind === "roc" ? "False positive rate" : "Recall", position: "insideBottom", offset: -4, fill: "rgba(255,255,255,0.5)", fontSize: 11 }} />
        <YAxis type="number" domain={[0, 1]} {...axisProps} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v) => v.toFixed(1)} />
        <Tooltip content={<ChartTip title={(p) => `${kind === "roc" ? "FPR" : "Recall"} ${num(p[0].payload.x, 2)}`}
          rows={(p) => p.map((s) => [s.name, num(s.value, 3), s.color])} />} />
        <Legend />
        {reference}
        {entries.map(([model, c], i) => (
          <Line key={model} data={c[kind]} dataKey="y" name={c.label} type="monotone" dot={false} isAnimationActive={false}
            stroke={model === winner ? SERIES[0] : SERIES[(i % 3) + 1]} strokeWidth={model === winner ? 2.6 : 1.5}
            strokeOpacity={model === winner ? 1 : 0.85} />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

export default function ModelsSection({ data }) {
  const [segment, setSegment] = useState("latest_status");
  if (!data) return <Section id="models" eyebrow="Part C" title="Model Comparison"><Empty>No results yet. Run the DAG.</Empty></Section>;
  const w = data.winner;
  const rows = [...data.leaderboard].sort((a, b) => b.cv_roc_auc - a.cv_roc_auc);
  const cm = w.confusion_matrix;
  const total = cm.tn + cm.fp + cm.fn + cm.tp;
  const auc = rows.map((r) => ({ label: r.label, cv: r.cv_roc_auc, test: r.test_roc_auc, winner: r.model === w.model }));
  const seg = data.error_by_segment[segment] || [];

  return (
    <Section id="models" eyebrow="Part C · Multi-model training & tuning" title="Model Comparison"
      intro={`Logistic regression baseline vs three ensembles, each tuned with RandomizedSearchCV (${data.pipeline.search_iter} candidates × ${data.pipeline.cv_folds}-fold stratified CV). Winner: ${data.pipeline.selection_rule}.`}>
      <div className="overflow-x-auto bg-black/30 border border-white/10 rounded-xl">
        <table className="min-w-full text-sm tabular-nums">
          <thead className="text-xs uppercase tracking-wider text-gray-400">
            <tr className="border-b border-white/10">
              {["Model", "Family", "CV ROC-AUC", "Test ROC-AUC", "Test PR-AUC", "F1", "Precision", "Recall", "Brier", "Search"].map((h, i) => (
                <th key={h} className={`px-4 py-3 ${i < 2 ? "text-left" : "text-right"}`}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.model} className={`border-b border-white/5 ${r.model === w.model ? "bg-brand-primary/10" : ""}`}>
                <td className="px-4 py-3 text-left whitespace-nowrap">{r.label} {r.model === w.model ? <Pill tone="brand">★ winner</Pill> : null} {r.is_baseline ? <Pill>baseline</Pill> : null}</td>
                <td className="px-4 py-3 text-left text-gray-400">{r.family}</td>
                <td className="px-4 py-3 text-right">{num(r.cv_roc_auc)} <span className="text-gray-500">± {num(r.cv_roc_auc_std)}</span></td>
                <td className="px-4 py-3 text-right">{num(r.test_roc_auc)}</td>
                <td className="px-4 py-3 text-right">{num(r.test_pr_auc)}</td>
                <td className="px-4 py-3 text-right">{num(r.test_f1)}</td>
                <td className="px-4 py-3 text-right">{pct(r.test_precision)}</td>
                <td className="px-4 py-3 text-right">{pct(r.test_recall)}</td>
                <td className="px-4 py-3 text-right">{num(r.test_brier)}</td>
                <td className="px-4 py-3 text-right text-gray-400">{Math.round(r.search_seconds)} s</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="text-xs text-gray-500 px-4 py-2">The winner is scored at its tuned threshold ({num(w.threshold, 2)}); the others at 0.5. ROC-AUC and PR-AUC do not depend on the threshold.</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mt-6">
        <Panel title="ROC curves" subtitle="Held-out test set. The dashed diagonal is a coin flip.">
          <CurveChart curves={data.curves} kind="roc" winner={w.model}
            reference={<ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="rgba(255,255,255,0.3)" strokeDasharray="4 4" />} />
        </Panel>
        <Panel title="Precision–recall curves" subtitle={`The dashed line is the no-skill level: the ${pct(data.prevalence)} default rate.`}>
          <CurveChart curves={data.curves} kind="pr" winner={w.model}
            reference={<ReferenceLine y={data.prevalence} stroke="rgba(255,255,255,0.3)" strokeDasharray="4 4" />} />
        </Panel>
        <Panel title="Cross-validated vs held-out ROC-AUC" subtitle="A small gap means the search did not overfit its folds.">
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={auc} layout="vertical" margin={{ top: 0, right: 30, left: 30, bottom: 0 }} barGap={2}>
              <CartesianGrid horizontal={false} />
              <XAxis type="number" domain={[0.6, "auto"]} {...axisProps} tickFormatter={(v) => v.toFixed(2)} />
              <YAxis type="category" dataKey="label" {...axisProps} width={120} />
              <Tooltip cursor={{ fill: "rgba(255,255,255,0.05)" }} content={<ChartTip rows={(p) => p.map((s) => [s.name, num(s.value), s.color])} />} />
              <Legend />
              <Bar dataKey="cv" name="CV ROC-AUC" fill={BLUE} radius={[0, 4, 4, 0]} maxBarSize={14} />
              <Bar dataKey="test" name="Test ROC-AUC" fill={BRAND} radius={[0, 4, 4, 0]} maxBarSize={14} />
            </BarChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title="Confusion matrix" subtitle={`${w.label} at threshold ${num(w.threshold, 2)} on ${total.toLocaleString()} held-out clients.`}>
          <div className="grid grid-cols-[auto_1fr_1fr] gap-2 text-sm">
            <span />
            <span className="text-center text-gray-400 text-xs uppercase tracking-wider">Predicted: pays</span>
            <span className="text-center text-gray-400 text-xs uppercase tracking-wider">Predicted: defaults</span>
            {[["Actual: pays", [["True negatives", cm.tn, false], ["False alarms", cm.fp, true]]],
              ["Actual: defaults", [["Missed defaulters", cm.fn, true], ["Caught defaulters", cm.tp, false]]]].map(([rowLabel, cells]) => (
              <div key={rowLabel} className="contents">
                <span className="self-center text-gray-400 text-xs uppercase tracking-wider pr-2">{rowLabel}</span>
                {cells.map(([label, value, bad]) => (
                  <div key={label} className={`rounded-lg p-4 text-center border ${bad ? "border-white/10 bg-white/5" : "border-brand-primary/30 bg-brand-primary/10"}`}>
                    <p className="text-2xl tabular-nums">{value.toLocaleString()}</p>
                    <p className="text-xs text-gray-400">{label} · {pct(value / total)}</p>
                  </div>
                ))}
              </div>
            ))}
          </div>
        </Panel>
        <Panel title="Score distribution" subtitle="Predicted default probability for clients who paid vs defaulted.">
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={data.score_distribution} margin={{ top: 8, right: 8, left: 0, bottom: 0 }} barGap={0} barCategoryGap={2}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="bin" {...axisProps} interval={3} tick={{ fontSize: 10 }} />
              <YAxis {...axisProps} />
              <Tooltip cursor={{ fill: "rgba(255,255,255,0.05)" }} content={<ChartTip rows={(p) => p.map((s) => [s.name, s.value.toLocaleString(), s.color])} />} />
              <Legend />
              <Bar dataKey="paid" name="Paid" stackId="a" fill={BLUE} />
              <Bar dataKey="defaulted" name="Defaulted" stackId="a" fill={BRAND} radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title="Calibration" subtitle={`Do predicted probabilities match observed default rates? Brier score ${num(w.brier)}.`}>
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={data.calibration} margin={{ top: 8, right: 12, left: 0, bottom: 8 }}>
              <CartesianGrid />
              <XAxis type="number" dataKey="x" domain={[0, 1]} {...axisProps} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v) => v.toFixed(1)} />
              <YAxis type="number" domain={[0, 1]} {...axisProps} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tickFormatter={(v) => v.toFixed(1)} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="rgba(255,255,255,0.3)" strokeDasharray="4 4" />
              <Tooltip content={<ChartTip title={(p) => `Predicted ${pct(p[0].payload.x)}`} rows={(p) => [["Observed", pct(p[0].value)]]} />} />
              <Line dataKey="y" name="Observed default rate" stroke={BRAND} strokeWidth={2} dot={{ r: 3.5 }} />
            </LineChart>
          </ResponsiveContainer>
        </Panel>
      </div>

      <div id="errors" className="grid grid-cols-1 lg:grid-cols-2 gap-6 mt-6">
        <Panel title="Error analysis by segment" subtitle="Recall: share of defaulters caught. False-positive rate: share of good payers flagged.">
          <div className="flex flex-wrap gap-2 mb-3">
            {Object.entries(SEGMENTS).map(([key, label]) => (
              <button key={key} onClick={() => setSegment(key)}
                className={`text-xs px-3 py-1.5 rounded-full border ${segment === key ? "border-brand-primary/50 bg-brand-primary/10 text-brand-primary" : "border-white/10 bg-black/30 text-gray-300"}`}>{label}</button>
            ))}
          </div>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={seg} margin={{ top: 8, right: 8, left: 0, bottom: 0 }} barGap={2}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="segment" {...axisProps} interval={0} tick={{ fontSize: 10 }} />
              <YAxis {...axisProps} domain={[0, 1]} tickFormatter={(v) => pct(v, 0)} />
              <Tooltip cursor={{ fill: "rgba(255,255,255,0.05)" }} content={<ChartTip rows={(p) => [...p.map((s) => [s.name, pct(s.value), s.color]), ["Clients", p[0].payload.n.toLocaleString()], ["Default rate", pct(p[0].payload.default_rate)]]} />} />
              <Legend />
              <Bar dataKey="recall" name="Recall" fill={BRAND} radius={[4, 4, 0, 0]} maxBarSize={26} />
              <Bar dataKey="false_positive_rate" name="False-positive rate" fill={MUTED} radius={[4, 4, 0, 0]} maxBarSize={26} />
            </BarChart>
          </ResponsiveContainer>
        </Panel>
        <Panel title="Missed defaulters" subtitle="Defaulters the model scored as safest. Most paid on time in September, so the default came without warning in the data.">
          <div className="overflow-x-auto">
            <table className="min-w-full text-xs tabular-nums">
              <thead className="text-gray-400 uppercase tracking-wider"><tr className="border-b border-white/10">
                {["Client", "Limit", "Age", "Sep status", "P(default)"].map((h, i) => <th key={h} className={`py-2 px-2 ${i ? "text-right" : "text-left"}`}>{h}</th>)}
              </tr></thead>
              <tbody>
                {data.missed_defaulters.map((r) => (
                  <tr key={r.client_id} className="border-b border-white/5">
                    <td className="py-2 px-2">#{r.client_id}</td><td className="py-2 px-2 text-right">{money(r.credit_limit)}</td>
                    <td className="py-2 px-2 text-right">{r.age}</td><td className="py-2 px-2 text-right">{r.latest_status}</td>
                    <td className="py-2 px-2 text-right text-brand-primary">{pct(r.probability)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Panel>
      </div>
    </Section>
  );
}
