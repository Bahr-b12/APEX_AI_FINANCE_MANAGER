import { useMemo, useState } from "react";
import { motion } from "motion/react";
import { Bar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BLUE, BRAND, MUTED, SERIES, money, pct } from "../api.js";
import { ChartTip, Empty, Kpi, Panel, Section, axisProps, stagger } from "./ui.jsx";

const DIMENSIONS = { sep_status: "September repayment status", education: "Education", age_band: "Age band",
  limit_band: "Credit-limit band", marriage: "Marital status" };
const TIER_COLORS = { Low: "#00a888", Guarded: "#338ced", Elevated: "#d28e05", High: "#ff5a47" };

export default function AnalyticsSection({ warehouse }) {
  const [dimension, setDimension] = useState("sep_status");
  const segments = useMemo(() => (warehouse?.default_by_segment || [])
    .filter((r) => r.dimension === dimension)
    .sort((a, b) => b.default_rate - a.default_rate), [warehouse, dimension]);
  const monthly = warehouse?.monthly_portfolio || [];
  const overall = useMemo(() => {
    const rows = (warehouse?.default_by_segment || []).filter((r) => r.dimension === "education");
    const clients = rows.reduce((s, r) => s + r.clients, 0);
    return { clients, rate: clients ? rows.reduce((s, r) => s + r.default_rate * r.clients, 0) / clients : null };
  }, [warehouse]);
  const peak = segments[0];

  if (!warehouse) {
    return <Section id="analytics" eyebrow="Supabase star schema" title="Portfolio Analytics"><Empty>Warehouse not reachable yet. Run the DAG, then refresh.</Empty></Section>;
  }
  return (
    <Section id="analytics" eyebrow={`Warehouse-backed · ${warehouse.backend}`} title="Portfolio Analytics"
      intro="Every chart here is a SQL query over the star schema (fact_statement, fact_credit_account and their dimensions), the same pattern as the APEX Finance dashboard.">
      <motion.div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-6" variants={stagger(0.05)} initial="hidden" whileInView="show" viewport={{ once: true }}>
        <Kpi label="Clients" value={overall.clients.toLocaleString()} note="fact_credit_account rows" />
        <Kpi label="Monthly statements" value={(warehouse.counts?.fact_statement || 0).toLocaleString()} note="6 per client, Apr–Sep 2005" />
        <Kpi label="Next-month default rate" value={pct(overall.rate)} note="October 2005 outcome" accent />
        <motion.div className="bg-black/30 rounded-xl p-5 border border-white/5">
          <label className="text-gray-400 text-sm" htmlFor="dimension">Segment by</label>
          <select id="dimension" value={dimension} onChange={(e) => setDimension(e.target.value)}
            className="w-full mt-2 bg-[#1c1c1c] border border-white/10 rounded-sm px-3 py-2 text-white">
            {Object.entries(DIMENSIONS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select>
        </motion.div>
      </motion.div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <Panel title={`Default rate by ${DIMENSIONS[dimension].toLowerCase()}`} wide
          subtitle={peak ? `Highest: ${peak.segment}, where ${pct(peak.default_rate)} of ${peak.clients.toLocaleString()} clients defaulted.` : ""}>
          <ResponsiveContainer width="100%" height={Math.max(220, 40 + segments.length * 30)}>
            <BarChart data={segments} layout="vertical" margin={{ top: 0, right: 40, left: 20, bottom: 0 }}>
              <CartesianGrid horizontal={false} />
              <XAxis type="number" {...axisProps} tickFormatter={(v) => pct(v, 0)} />
              <YAxis type="category" dataKey="segment" {...axisProps} width={120} tick={{ fontSize: 11 }} />
              <Tooltip cursor={{ fill: "rgba(255,255,255,0.05)" }} content={<ChartTip rows={(p) => [["Default rate", pct(p[0].payload.default_rate)], ["Clients", p[0].payload.clients.toLocaleString()]]} />} />
              <Bar dataKey="default_rate" radius={[0, 4, 4, 0]} maxBarSize={20} label={{ position: "right", fill: "rgba(255,255,255,0.7)", fontSize: 11, formatter: (v) => pct(v, 0) }}>
                {segments.map((r, i) => <Cell key={r.segment} fill={i === 0 ? BRAND : MUTED} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Panel>

        <Panel title="Utilisation and delinquency by month" subtitle="Average bill ÷ credit limit, and the share of statements paid late.">
          <ResponsiveContainer width="100%" height={260}>
            <LineChart data={monthly} margin={{ top: 10, right: 16, left: 0, bottom: 0 }}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="month_label" {...axisProps} />
              <YAxis {...axisProps} tickFormatter={(v) => pct(v, 0)} />
              <Tooltip content={<ChartTip rows={(p) => p.map((s) => [s.name, pct(s.value), s.color])} />} />
              <Legend iconType="plainline" />
              <Line type="monotone" dataKey="avg_utilization" name="Avg utilisation" stroke={SERIES[1]} strokeWidth={2} dot={{ r: 3 }} />
              <Line type="monotone" dataKey="delinquency_rate" name="Late-payment rate" stroke={SERIES[0]} strokeWidth={2} dot={{ r: 3 }} />
            </LineChart>
          </ResponsiveContainer>
        </Panel>

        <Panel title="Average bill vs payment" subtitle="Clients pay back a small fraction of each statement (NT$).">
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={monthly} margin={{ top: 10, right: 10, left: 10, bottom: 0 }} barGap={2}>
              <CartesianGrid vertical={false} />
              <XAxis dataKey="month_label" {...axisProps} />
              <YAxis {...axisProps} tickFormatter={(v) => `${Math.round(v / 1000)}k`} />
              <Tooltip cursor={{ fill: "rgba(255,255,255,0.05)" }} content={<ChartTip rows={(p) => p.map((s) => [s.name, money(s.value), s.color])} />} />
              <Legend />
              <Bar dataKey="avg_bill" name="Avg bill" fill={BLUE} radius={[4, 4, 0, 0]} maxBarSize={28} />
              <Bar dataKey="avg_paid" name="Avg payment" fill={SERIES[2]} radius={[4, 4, 0, 0]} maxBarSize={28} />
            </BarChart>
          </ResponsiveContainer>
        </Panel>

        <Panel title="September repayment status" subtitle="How the 30k accounts stood one month before the outcome.">
          <ResponsiveContainer width="100%" height={280}>
            <BarChart data={warehouse.status_mix || []} layout="vertical" margin={{ top: 0, right: 24, left: 30, bottom: 0 }}>
              <CartesianGrid horizontal={false} />
              <XAxis type="number" {...axisProps} />
              <YAxis type="category" dataKey="status_label" {...axisProps} width={110} tick={{ fontSize: 11 }} />
              <Tooltip cursor={{ fill: "rgba(255,255,255,0.05)" }} content={<ChartTip rows={(p) => [["Accounts", p[0].value.toLocaleString()]]} />} />
              <Bar dataKey="statements" fill={BLUE} radius={[0, 4, 4, 0]} maxBarSize={18} />
            </BarChart>
          </ResponsiveContainer>
        </Panel>

        <Panel title="Risk tiers (latest run)" subtitle="Held-out clients by predicted risk; tooltip shows the default rate actually observed in each tier.">
          {warehouse.risk_tiers?.length ? (
            <div className="grid grid-cols-1 sm:grid-cols-2 items-center">
              <ResponsiveContainer width="100%" height={240}>
                <PieChart>
                  <Pie data={warehouse.risk_tiers} dataKey="clients" nameKey="risk_tier" innerRadius="58%" outerRadius="92%" paddingAngle={2} stroke="none">
                    {warehouse.risk_tiers.map((t) => <Cell key={t.risk_tier} fill={TIER_COLORS[t.risk_tier]} />)}
                  </Pie>
                  <Tooltip content={<ChartTip title={(p) => p[0].name} rows={(p) => [["Clients", p[0].value.toLocaleString()], ["Observed default rate", pct(p[0].payload.observed_default_rate)]]} />} />
                </PieChart>
              </ResponsiveContainer>
              <ul className="space-y-2 text-sm">
                {warehouse.risk_tiers.map((t) => (
                  <li key={t.risk_tier} className="flex items-center justify-between gap-3">
                    <span className="flex items-center gap-2"><i className="w-3 h-3 rounded-sm inline-block" style={{ background: TIER_COLORS[t.risk_tier] }} />{t.risk_tier}</span>
                    <span className="text-gray-400 tabular-nums">{t.clients.toLocaleString()} · <span className="text-white">{pct(t.observed_default_rate)}</span> defaulted</span>
                  </li>
                ))}
              </ul>
            </div>
          ) : <Empty>No scored run yet.</Empty>}
        </Panel>
      </div>
    </Section>
  );
}
