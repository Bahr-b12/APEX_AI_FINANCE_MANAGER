import { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion, useScroll, useTransform } from "motion/react";
import { Menu, X, Star, Workflow, ShieldCheck, Database, Play } from "lucide-react";
import { api } from "./api.js";
import { fadeUp, slideDown, stagger } from "./components/ui.jsx";
import PipelineSection from "./components/PipelineSection.jsx";
import AnalyticsSection from "./components/AnalyticsSection.jsx";
import ModelsSection from "./components/ModelsSection.jsx";
import ExplainSection from "./components/ExplainSection.jsx";
import ScorerSection from "./components/ScorerSection.jsx";
import AnalystSection from "./components/AnalystSection.jsx";
import WarehouseSection from "./components/WarehouseSection.jsx";

const VIDEO_URL = "/233320_tiny.mp4";
const NAV = [["Pipeline", "#pipeline"], ["Analytics", "#analytics"], ["Models", "#models"], ["Explain", "#explain"],
  ["Risk Scorer", "#scorer"], ["AI Analyst", "#ai-chat"], ["Warehouse", "#warehouse"]];

export default function App() {
  const [menuOpen, setMenuOpen] = useState(false);
  const [data, setData] = useState(null);
  const [warehouse, setWarehouse] = useState(null);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    try {
      const dashboard = await api.dashboard();
      setData(dashboard);
      setWarehouse(dashboard.warehouse && !dashboard.warehouse.error ? dashboard.warehouse : null);
      setError("");
    } catch (e) {
      setError(e.message);
    }
    api.warehouse().then(setWarehouse).catch(() => {});
  }, []);
  useEffect(() => { load(); }, [load]);

  const { scrollY } = useScroll();
  const videoBlur = useTransform(scrollY, [0, 400], ["blur(0px)", "blur(20px)"]);
  const maskOpacity = useTransform(scrollY, [0, 400], [0.15, 0.7]);

  return (
    <div className="relative bg-black text-white min-h-screen">
      <motion.video className="fixed inset-0 w-full h-full object-cover z-0" src={VIDEO_URL} autoPlay muted loop playsInline
        initial={{ opacity: 0, scale: 1.08 }} animate={{ opacity: 1, scale: 1 }} transition={{ duration: 2, ease: "easeOut" }}
        style={{ filter: videoBlur }} />
      <motion.div className="fixed inset-0 z-[1] pointer-events-none bg-black" style={{ opacity: maskOpacity }} />
      <div className="fixed inset-0 z-[1] pointer-events-none bottom-blur-mask" />

      <div className="relative z-10 min-h-screen font-secondary">
        <motion.header className="relative z-50" variants={slideDown} initial="hidden" animate="show">
          <nav className="flex justify-between items-center px-4 sm:px-6 md:px-12 py-4 md:py-6">
            <motion.a href="#" className="text-xl md:text-2xl font-semibold tracking-tight" whileHover={{ scale: 1.06 }}>
              APEX <span className="text-brand-primary">ML</span>
            </motion.a>
            <motion.div className="hidden lg:flex items-center gap-7 text-sm" variants={stagger(0.05)} initial="hidden" animate="show">
              {NAV.map(([label, href]) => (
                <motion.a key={label} variants={fadeUp} href={href} className="text-white/85 hover:text-white transition-colors" whileHover={{ y: -2 }}>{label}</motion.a>
              ))}
            </motion.div>
            <motion.a href="#scorer" className="hidden sm:flex liquid-glass rounded-full px-5 py-2 items-center gap-2 text-sm"
              whileHover={{ scale: 1.04 }} whileTap={{ scale: 0.96 }}>
              Score a client <ShieldCheck size={16} />
            </motion.a>
            <motion.button onClick={() => setMenuOpen((v) => !v)} aria-label="Menu"
              className="lg:hidden liquid-glass rounded-full w-10 h-10 flex items-center justify-center" whileTap={{ scale: 0.92 }}>
              {menuOpen ? <X size={18} /> : <Menu size={18} />}
            </motion.button>
          </nav>
          <AnimatePresence>
            {menuOpen && (
              <motion.div className="lg:hidden absolute left-0 right-0 top-[72px] z-40 bg-gray-900/95 backdrop-blur-lg border-y border-gray-800"
                initial={{ opacity: 0, y: -12 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0, y: -12 }}>
                <div className="px-4 py-4 flex flex-col gap-1">
                  {NAV.map(([label, href]) => (
                    <a key={label} href={href} onClick={() => setMenuOpen(false)} className="py-3 px-3 rounded-lg hover:bg-gray-800/50">{label}</a>
                  ))}
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </motion.header>

        {/* ── HERO ── */}
        <section className="min-h-[92vh] flex flex-col items-center justify-center text-center px-4 sm:px-6 md:px-12 pb-20">
          <motion.div className="flex flex-col items-center max-w-4xl mx-auto" variants={stagger(0.35)} initial="hidden" animate="show">
            <motion.div variants={fadeUp} className="inline-flex flex-wrap justify-center items-center gap-4 sm:gap-6 mb-8 text-xs sm:text-sm liquid-glass px-6 py-3 rounded-full">
              {[[<Workflow key="w" size={16} />, "Airflow-Orchestrated"], [<Star key="s" size={16} fill="white" />, "Explainable AI"],
                [<Database key="d" size={16} />, "Supabase Star Schema"]].map(([icon, label]) => (
                <span key={label} className="flex items-center gap-2 whitespace-nowrap">{icon} {label}</span>
              ))}
            </motion.div>
            <motion.h1 variants={fadeUp} className="text-4xl sm:text-6xl md:text-7xl lg:text-[5rem] leading-[1.1] font-bold tracking-tight mb-6">
              Predict Default. <span className="font-display text-brand-primary">Lend Smarter.</span>
            </motion.h1>
            <motion.p variants={fadeUp} className="text-lg sm:text-xl text-gray-300 mb-10 max-w-2xl mx-auto">
              APEX ML scores credit-card clients for next-month default. Airflow retrains four models on 30,000 real
              accounts, explains every prediction with SHAP and loads the results into a warehouse you can query in plain language.
            </motion.p>
            <motion.div variants={fadeUp} className="flex flex-col sm:flex-row justify-center items-center gap-4">
              <motion.a href="#pipeline" className="bg-white text-black rounded-full font-medium px-8 py-3.5 inline-flex items-center gap-2"
                whileHover={{ scale: 1.04, backgroundColor: "#e5e5e5" }} whileTap={{ scale: 0.97 }}>
                <Play size={18} fill="black" /> View Pipeline
              </motion.a>
              <motion.a href="#ai-chat" className="rounded-full font-medium liquid-glass bg-white/5 px-8 py-3.5"
                whileHover={{ scale: 1.04, backgroundColor: "rgba(255,255,255,0.1)" }} whileTap={{ scale: 0.97 }}>
                Ask APEX AI
              </motion.a>
            </motion.div>
            {error ? <motion.p variants={fadeUp} className="mt-8 text-sm text-red-300 liquid-glass rounded-full px-5 py-2">{error}</motion.p> : null}
          </motion.div>
        </section>

        <PipelineSection data={data} onRunFinished={load} />
        <AnalyticsSection warehouse={warehouse} />
        <ModelsSection data={data} />
        <ExplainSection data={data} />
        <ScorerSection data={data} />
        <AnalystSection />
        <WarehouseSection warehouse={warehouse} />

        <footer className="px-4 sm:px-6 md:px-12 pb-10 text-sm text-gray-400 flex flex-col md:flex-row justify-between gap-3">
          <p>APEX ML, adapted from <a className="underline hover:text-white" href="https://github.com/Bahr-b12/APEX_AI_FINANCE_MANAGER" target="_blank" rel="noreferrer">APEX AI Finance Manager</a>.</p>
          <p>Data: Yeh &amp; Lien (2009), “Default of Credit Card Clients”, UCI Machine Learning Repository.</p>
        </footer>
      </div>
    </div>
  );
}
