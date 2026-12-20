import { motion } from "motion/react";

// Shared animation variants (from APEX Finance).
export const fadeUp = { hidden: { opacity: 0, y: 32, filter: "blur(8px)" }, show: { opacity: 1, y: 0, filter: "blur(0px)", transition: { duration: 0.75, ease: [0.25, 0.46, 0.45, 0.94] } } };
export const stagger = (delay = 0) => ({ hidden: {}, show: { transition: { staggerChildren: 0.1, delayChildren: delay } } });
export const slideDown = { hidden: { opacity: 0, y: -24, filter: "blur(6px)" }, show: { opacity: 1, y: 0, filter: "blur(0px)", transition: { duration: 0.6, ease: "easeOut" } } };
export const scaleIn = { hidden: { opacity: 0, scale: 0.88 }, show: { opacity: 1, scale: 1, transition: { duration: 0.55, ease: [0.34, 1.56, 0.64, 1] } } };

export function Section({ id, eyebrow, title, intro, children, right }) {
  return (
    <motion.section id={id} className="px-4 sm:px-6 md:px-12 pb-16 scroll-mt-6"
      initial={{ opacity: 0, y: 48 }} whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, amount: 0.05 }} transition={{ duration: 0.7, ease: "easeOut" }}>
      <div className="liquid-glass rounded-2xl p-6 md:p-8">
        <div className="flex flex-col lg:flex-row lg:items-end justify-between gap-4 mb-6">
          <div>
            {eyebrow ? <p className="text-xs tracking-[0.2em] uppercase text-brand-primary mb-2">{eyebrow}</p> : null}
            <h2 className="text-3xl md:text-4xl">{title}</h2>
            {intro ? <p className="text-text-secondary mt-2 max-w-3xl">{intro}</p> : null}
          </div>
          {right}
        </div>
        {children}
      </div>
    </motion.section>
  );
}

export function Panel({ title, subtitle, children, wide, className = "" }) {
  return (
    <motion.div
      className={`bg-black/30 border border-white/10 rounded-xl p-5 md:p-6 min-w-0 ${wide ? "lg:col-span-2" : ""} ${className}`}
      initial={{ opacity: 0, y: 28, scale: 0.97 }} whileInView={{ opacity: 1, y: 0, scale: 1 }}
      viewport={{ once: true, amount: 0.15 }} transition={{ duration: 0.55, ease: [0.25, 0.46, 0.45, 0.94] }}
      whileHover={{ borderColor: "rgba(255,255,255,0.18)" }}>
      {title ? <h3 className="text-xl">{title}</h3> : null}
      {subtitle ? <p className="text-sm text-text-secondary mt-1 mb-3">{subtitle}</p> : <div className="mb-3" />}
      {children}
    </motion.div>
  );
}

export function Kpi({ label, value, note, accent }) {
  return (
    <motion.div variants={scaleIn} className="bg-black/30 rounded-xl p-5 border border-white/5"
      whileHover={{ scale: 1.03, backgroundColor: "rgba(255,255,255,0.06)" }}
      transition={{ type: "spring", stiffness: 300, damping: 20 }}>
      <p className="text-gray-400 text-sm">{label}</p>
      <p className={`text-3xl mt-2 tabular-nums ${accent ? "text-brand-primary" : ""}`}>{value}</p>
      {note ? <p className="text-xs text-gray-500 mt-1">{note}</p> : null}
    </motion.div>
  );
}

export function Pill({ children, tone = "default" }) {
  const tones = {
    default: "border-white/10 bg-white/5 text-gray-300",
    brand: "border-brand-primary/40 bg-brand-primary/10 text-brand-primary",
    good: "border-emerald-400/30 bg-emerald-400/10 text-emerald-300",
    bad: "border-red-400/30 bg-red-400/10 text-red-300"
  };
  return <span className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-full border text-xs ${tones[tone]}`}>{children}</span>;
}

export function Empty({ children }) {
  return <div className="text-sm text-gray-400 border border-dashed border-white/15 rounded-md p-4 bg-black/30">{children}</div>;
}

/** Recharts tooltip in the APEX glass style. rows: (payload) => [[label, value, color?]] */
export function ChartTip({ active, payload, label, title, rows }) {
  if (!active || !payload?.length) return null;
  const lines = rows ? rows(payload, label) : payload.map((p) => [p.name, p.value, p.color]);
  return (
    <div className="rounded-lg border border-white/15 bg-black/90 px-3 py-2 text-xs shadow-xl min-w-[150px]">
      {(title ? title(payload, label) : label) != null ? <p className="font-medium text-white mb-1">{title ? title(payload, label) : label}</p> : null}
      {lines.map(([name, value, color], i) => (
        <div key={i} className="flex items-center justify-between gap-4 text-gray-300">
          <span className="flex items-center gap-2">{color ? <i className="w-2.5 h-2.5 rounded-sm inline-block" style={{ background: color }} /> : null}{name}</span>
          <span className="tabular-nums text-white">{value}</span>
        </div>
      ))}
    </div>
  );
}

export const axisProps = { tickLine: false, axisLine: { stroke: "rgba(255,255,255,0.2)" } };
