import { useEffect, useRef, useState } from "react";
import { motion } from "motion/react";
import { api, money, num, pct } from "../api.js";
import Contributions from "./Contributions.jsx";
import { Empty, Panel, Pill, Section } from "./ui.jsx";

const MONTHS = ["Sep", "Aug", "Jul", "Jun", "May", "Apr"];
const STATUS = [[-2, "No use"], [-1, "Paid in full"], [0, "Revolving"], [1, "1 mo late"], [2, "2 mo late"], [3, "3 mo late"], [4, "4+ mo late"]];
const TIER_TONE = { Low: "good", Guarded: "default", Elevated: "brand", High: "bad" };

const PRESETS = {
  "Steady revolver": { credit_limit: 120000, sex: 2, education: 2, marriage: 2, age: 32, pay_status: [0, 0, 0, 0, 0, 0],
    bill_amt: [42000, 40000, 38500, 36000, 34000, 32000], pay_amt: [2000, 2000, 1800, 1800, 1600, 1600] },
  "Pays in full": { credit_limit: 300000, sex: 1, education: 1, marriage: 1, age: 41, pay_status: [-1, -1, -1, -1, -1, -1],
    bill_amt: [8500, 12000, 6400, 9100, 7300, 5000], pay_amt: [12000, 6400, 9100, 7300, 5000, 4200] },
  "Sliding behind": { credit_limit: 50000, sex: 1, education: 3, marriage: 2, age: 26, pay_status: [2, 2, 2, 0, 0, 0],
    bill_amt: [49500, 48200, 46900, 44000, 41000, 39000], pay_amt: [0, 0, 1500, 2000, 2000, 1800] },
  "Maxed out": { credit_limit: 30000, sex: 2, education: 2, marriage: 1, age: 48, pay_status: [1, 0, 0, 0, 0, 0],
    bill_amt: [29800, 29500, 29100, 28800, 28000, 27500], pay_amt: [0, 1100, 1100, 1000, 1000, 1000] }
};

const field = "w-full bg-[#1c1c1c] border border-white/10 rounded-md px-3 py-2 text-white text-sm";

export default function ScorerSection({ data }) {
  const [client, setClient] = useState(PRESETS["Steady revolver"]);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const timer = useRef(null);

  useEffect(() => {
    clearTimeout(timer.current);
    timer.current = setTimeout(async () => {
      setBusy(true);
      try {
        setResult(await api.predict(client));
        setError("");
      } catch (e) {
        setError(e.message);
      } finally {
        setBusy(false);
      }
    }, 250);
    return () => clearTimeout(timer.current);
  }, [client]);

  const set = (key, value) => setClient((c) => ({ ...c, [key]: value }));
  const setMonth = (key, i, value) => setClient((c) => ({ ...c, [key]: c[key].map((v, j) => (j === i ? value : v)) }));

  return (
    <Section id="scorer" eyebrow="Live model · what-if" title="Risk Scorer"
      intro="Describe a card holder's last six statements and the winning model returns the probability that they default next month, with the reasons behind it.">
      <div className="grid grid-cols-1 xl:grid-cols-[1.15fr_1fr] gap-6">
        <Panel title="Client profile" subtitle="Start from a preset, then change any value.">
          <div className="flex flex-wrap gap-2 mb-4">
            {Object.keys(PRESETS).map((name) => (
              <motion.button key={name} onClick={() => setClient(PRESETS[name])} className="text-xs px-3 py-1.5 rounded-full border border-white/10 bg-black/30"
                whileHover={{ scale: 1.05, backgroundColor: "rgba(255,255,255,0.08)" }} whileTap={{ scale: 0.96 }}>{name}</motion.button>
            ))}
          </div>
          <div className="grid grid-cols-2 md:grid-cols-3 gap-3">
            <label className="col-span-2 md:col-span-3 text-sm text-gray-400">Credit limit <span className="text-white tabular-nums">{money(client.credit_limit)}</span>
              <input type="range" min="10000" max="800000" step="10000" value={client.credit_limit} onChange={(e) => set("credit_limit", Number(e.target.value))} className="w-full mt-1" />
            </label>
            <label className="text-sm text-gray-400">Age
              <input type="number" min="21" max="79" value={client.age} onChange={(e) => set("age", Number(e.target.value))} className={`${field} mt-1`} />
            </label>
            <label className="text-sm text-gray-400">Sex
              <select value={client.sex} onChange={(e) => set("sex", Number(e.target.value))} className={`${field} mt-1`}>
                <option value={1}>Male</option><option value={2}>Female</option>
              </select>
            </label>
            <label className="text-sm text-gray-400">Education
              <select value={client.education} onChange={(e) => set("education", Number(e.target.value))} className={`${field} mt-1`}>
                <option value={1}>Graduate school</option><option value={2}>University</option><option value={3}>High school</option><option value={4}>Other</option>
              </select>
            </label>
            <label className="text-sm text-gray-400">Marital status
              <select value={client.marriage} onChange={(e) => set("marriage", Number(e.target.value))} className={`${field} mt-1`}>
                <option value={1}>Married</option><option value={2}>Single</option><option value={3}>Other</option>
              </select>
            </label>
          </div>
          <div className="overflow-x-auto mt-5">
            <table className="min-w-full text-sm">
              <thead className="text-xs uppercase tracking-wider text-gray-400">
                <tr><th className="text-left py-2 pr-2">2005</th>{MONTHS.map((m) => <th key={m} className="py-2 px-1 text-left font-medium">{m}</th>)}</tr>
              </thead>
              <tbody>
                <tr><td className="pr-2 text-gray-400 whitespace-nowrap">Status</td>{client.pay_status.map((v, i) => (
                  <td key={i} className="p-1"><select value={v} onChange={(e) => setMonth("pay_status", i, Number(e.target.value))} className={`${field} px-1 min-w-[92px]`}>
                    {STATUS.map(([code, label]) => <option key={code} value={code}>{label}</option>)}</select></td>))}</tr>
                <tr><td className="pr-2 text-gray-400 whitespace-nowrap">Bill</td>{client.bill_amt.map((v, i) => (
                  <td key={i} className="p-1"><input type="number" step="500" value={v} onChange={(e) => setMonth("bill_amt", i, Number(e.target.value))} className={`${field} px-2 min-w-[92px]`} /></td>))}</tr>
                <tr><td className="pr-2 text-gray-400 whitespace-nowrap">Paid</td>{client.pay_amt.map((v, i) => (
                  <td key={i} className="p-1"><input type="number" min="0" step="500" value={v} onChange={(e) => setMonth("pay_amt", i, Math.max(0, Number(e.target.value)))} className={`${field} px-2 min-w-[92px]`} /></td>))}</tr>
              </tbody>
            </table>
            <p className="text-xs text-gray-500 mt-2">“Paid” in a month settles the previous month's bill, as in the UCI data. Amounts in NT$.</p>
          </div>
        </Panel>

        <Panel title="Prediction" subtitle={data ? `${data.winner.label}, decision threshold ${num(result?.threshold ?? data.winner.threshold, 2)}` : ""}>
          {error ? <Empty>{error}</Empty> : !result ? <Empty>Scoring…</Empty> : (
            <motion.div key={Math.round(result.probability * 1000)} initial={{ opacity: 0.4 }} animate={{ opacity: 1 }}>
              <div className="flex items-end justify-between gap-4">
                <div>
                  <p className="text-sm text-gray-400">Probability of default next month</p>
                  <p className="font-display text-7xl leading-none mt-2 tabular-nums">{pct(result.probability, 1)}</p>
                </div>
                <div className="text-right space-y-2">
                  <Pill tone={TIER_TONE[result.risk_tier]}>{result.risk_tier} risk</Pill>
                  <p className={`text-sm ${result.predicted_default ? "text-red-300" : "text-emerald-300"}`}>{result.predicted_default ? "Flag for review" : "Approve"}</p>
                </div>
              </div>
              <div className="relative h-2 rounded-full bg-white/10 mt-5 overflow-hidden">
                <motion.div className="absolute inset-y-0 left-0 bg-brand-primary rounded-full" animate={{ width: `${result.probability * 100}%` }} transition={{ type: "spring", stiffness: 120, damping: 20 }} />
              </div>
              <div className="relative h-4 text-[10px] text-gray-400">
                <span className="absolute -translate-x-1/2" style={{ left: `${result.threshold * 100}%` }}>▲ threshold</span>
              </div>
              <p className="text-sm text-gray-400 mt-3">An average client scores {pct(result.base_probability)}. The bars show what moves this client away from that{busy ? " (updating…)" : ""}.</p>
              <div className="mt-3"><Contributions items={result.contributions.slice(0, 8)} unit={result.unit} /></div>
            </motion.div>
          )}
        </Panel>
      </div>
    </Section>
  );
}
