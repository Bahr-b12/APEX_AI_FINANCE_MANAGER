import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { BLUE, BRAND, num } from "../api.js";
import { ChartTip, axisProps } from "./ui.jsx";

/** Local SHAP explanation as diverging bars: red pushes towards default, blue towards repayment. */
export default function Contributions({ items, unit = "log-odds", height }) {
  const rows = items.map((c) => ({ ...c, label: c.feature.length > 26 ? `${c.feature.slice(0, 25)}…` : c.feature }));
  // Symmetric domain around zero so bar length reads as effect size in either direction.
  const extent = Math.max(...rows.map((r) => Math.abs(r.shap)), 1e-6) * 1.1;
  return (
    <div>
      <ResponsiveContainer width="100%" height={height || 34 + rows.length * 28}>
        <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 24, left: 8, bottom: 4 }}>
          <CartesianGrid horizontal={false} />
          <XAxis type="number" domain={[-extent, extent]} {...axisProps} tickFormatter={(v) => num(v, unit === "probability" ? 2 : 1)} />
          <YAxis type="category" dataKey="label" {...axisProps} width={150} tick={{ fontSize: 11 }} />
          <ReferenceLine x={0} stroke="rgba(255,255,255,0.4)" />
          <Tooltip cursor={{ fill: "rgba(255,255,255,0.05)" }}
            content={<ChartTip title={(p) => p[0].payload.feature} rows={(p) => [
              [p[0].payload.shap >= 0 ? "Raises default risk by" : "Lowers default risk by", `${num(Math.abs(p[0].payload.shap), 3)} ${unit}`],
              ...(p[0].payload.value != null ? [["Feature value (scaled)", String(p[0].payload.value)]] : [])]} />} />
          <Bar dataKey="shap" radius={4} maxBarSize={16}>
            {rows.map((r) => <Cell key={r.feature} fill={r.shap >= 0 ? BRAND : BLUE} />)}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
      <div className="flex justify-between text-xs text-gray-400 px-2">
        <span><i className="inline-block w-2.5 h-2.5 rounded-sm mr-1.5" style={{ background: BLUE }} />towards repayment</span>
        <span>towards default<i className="inline-block w-2.5 h-2.5 rounded-sm ml-1.5" style={{ background: BRAND }} /></span>
      </div>
    </div>
  );
}
