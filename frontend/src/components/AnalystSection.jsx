import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { api } from "../api.js";
import { fadeUp, stagger } from "./ui.jsx";

const QUICK = ["Which education level defaults the most?", "How did utilisation trend by month?", "Which model won the latest run?",
  "Show the risk tiers", "Who are the riskiest clients?", "What drives the predictions?"];

function ResultTable({ rows }) {
  if (!rows?.length) return <p className="p-3 text-xs text-gray-400">No rows returned.</p>;
  const keys = Object.keys(rows[0]);
  return (
    <div className="overflow-auto max-h-56">
      <table className="min-w-full text-xs">
        <thead className="bg-black/30"><tr>{keys.map((k) => <th key={k} className="text-left px-3 py-2 border-b border-white/10">{k}</th>)}</tr></thead>
        <tbody>{rows.map((r, i) => <tr key={i} className="border-b border-white/10">{keys.map((k) => <td key={k} className="px-3 py-2 text-gray-300 tabular-nums">{String(r[k] ?? "")}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

/** Ported from APEX Finance's "APEX AI Analyst" chat, now over the credit-risk warehouse. */
export default function AnalystSection() {
  const [input, setInput] = useState("");
  const [chat, setChat] = useState([]);
  const [sending, setSending] = useState(false);
  const scroll = useRef(null);
  useEffect(() => { if (scroll.current) scroll.current.scrollTop = scroll.current.scrollHeight; }, [chat, sending]);

  async function ask(question = input) {
    if (!question.trim()) return;
    setSending(true);
    setInput("");
    const askedAt = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    try {
      const data = await api.ask(question);
      setChat((c) => [...c, { q: question, askedAt, ...data }]);
    } catch (e) {
      setChat((c) => [...c, { q: question, askedAt, answer: `Error: ${e.message}`, sql: "", rows: [], rowCount: 0 }]);
    } finally {
      setSending(false);
    }
  }

  async function runSql(index) {
    const message = chat[index];
    setChat((c) => c.map((m, i) => (i === index ? { ...m, running: true, sqlError: "", sqlResult: null } : m)));
    try {
      const result = await api.execSql(message.sql);
      setChat((c) => c.map((m, i) => (i === index ? { ...m, running: false, sqlResult: result } : m)));
    } catch (e) {
      setChat((c) => c.map((m, i) => (i === index ? { ...m, running: false, sqlError: e.message } : m)));
    }
  }

  return (
    <motion.section id="ai-chat" className="px-4 sm:px-6 md:px-12 pb-20 scroll-mt-6"
      initial={{ opacity: 0, y: 56 }} whileInView={{ opacity: 1, y: 0 }} viewport={{ once: true, amount: 0.1 }} transition={{ duration: 0.7 }}>
      <div className="liquid-glass rounded-2xl overflow-hidden">
        <div className="p-6 md:p-8 border-b border-white/10">
          <p className="text-xs tracking-[0.2em] uppercase text-brand-primary mb-2">Warehouse-backed</p>
          <h3 className="text-2xl md:text-3xl">APEX AI Analyst</h3>
          <p className="text-gray-400 mt-2">Ask about the portfolio or the models in plain language. Known questions run vetted SQL; others are drafted by Groq when a GROQ_API_KEY is configured, and every query is checked to be read-only.</p>
          <motion.div className="mt-4 flex flex-wrap gap-2" variants={stagger(0.08)} initial="hidden" whileInView="show" viewport={{ once: true }}>
            {QUICK.map((p) => (
              <motion.button key={p} variants={fadeUp} onClick={() => ask(p)} className="text-xs px-3 py-1.5 rounded-full border border-white/10 bg-black/30"
                whileHover={{ scale: 1.05, backgroundColor: "rgba(255,255,255,0.08)" }} whileTap={{ scale: 0.96 }}>{p}</motion.button>
            ))}
          </motion.div>
        </div>
        <div ref={scroll} className="p-6 md:p-8 space-y-4 max-h-[540px] overflow-auto">
          {!chat.length && !sending ? (
            <div className="text-sm text-gray-400 border border-dashed border-white/15 rounded-md p-4 bg-black/30">
              Try “What is the default rate for clients two months late?” or “Compare the models”.
            </div>
          ) : null}
          <AnimatePresence initial={false}>
            {chat.map((m, i) => (
              <motion.div key={i} className="space-y-3" initial={{ opacity: 0, y: 20 }} animate={{ opacity: 1, y: 0 }}>
                <div className="ml-auto max-w-[90%] sm:max-w-[80%] bg-white text-black rounded-2xl rounded-br-sm px-4 py-3">
                  <p className="text-xs opacity-70 mb-1">You • {m.askedAt}</p>
                  <p>{m.q}</p>
                </div>
                <div className="max-w-[95%] sm:max-w-[88%] bg-black/40 border border-white/10 rounded-2xl rounded-bl-sm p-4">
                  <p className="text-sm text-gray-400 mb-2">APEX AI</p>
                  <p className="whitespace-pre-line">{m.answer}</p>
                  <div className="mt-3 flex flex-wrap items-center gap-2 text-xs">
                    <span className="px-2 py-1 rounded-full border border-white/10 bg-white/5 text-gray-300">Rows: {m.rowCount ?? 0}</span>
                    {m.source ? <span className="px-2 py-1 rounded-full border border-white/10 bg-white/5 text-gray-300">{m.source}</span> : null}
                  </div>
                  {m.rows?.length ? <div className="mt-3 border border-white/10 rounded-md overflow-hidden bg-black/40"><ResultTable rows={m.rows.slice(0, 10)} /></div> : null}
                  {m.sql ? (
                    <details className="mt-3">
                      <summary className="cursor-pointer text-xs text-white/90 hover:underline">View generated SQL</summary>
                      <pre className="mt-2 p-3 rounded-md bg-black/60 border border-white/10 text-xs overflow-auto whitespace-pre-wrap">{m.sql}</pre>
                      <div className="mt-2 flex items-center gap-2">
                        <motion.button onClick={() => runSql(i)} disabled={m.running} className="text-xs px-3 py-1.5 rounded border border-white/15 bg-black/30 disabled:opacity-50" whileHover={{ scale: 1.04 }}>
                          {m.running ? "Running..." : "Run SQL"}
                        </motion.button>
                        <span className="text-xs text-gray-400">Executes read-only in the warehouse</span>
                      </div>
                      {m.sqlError ? <p className="mt-2 text-xs text-red-400">{m.sqlError}</p> : null}
                      {m.sqlResult ? (
                        <div className="mt-3 border border-white/10 rounded-md overflow-hidden bg-black/40">
                          <div className="px-3 py-2 text-xs bg-black/40 border-b border-white/10 flex justify-between"><span>Execution result</span><span>{m.sqlResult.rowCount} rows</span></div>
                          <ResultTable rows={m.sqlResult.rows.slice(0, 10)} />
                        </div>
                      ) : null}
                    </details>
                  ) : null}
                </div>
              </motion.div>
            ))}
          </AnimatePresence>
          {sending ? (
            <div className="max-w-[75%] bg-black/40 border border-white/10 rounded-2xl rounded-bl-sm p-4">
              <p className="text-sm text-gray-400 mb-2">APEX AI</p>
              <div className="flex items-center gap-2">{[0, 120, 240].map((d) => (
                <motion.span key={d} className="w-2 h-2 rounded-full bg-gray-300" animate={{ scale: [1, 1.4, 1], opacity: [0.5, 1, 0.5] }} transition={{ duration: 0.9, repeat: Infinity, delay: d / 1000 }} />
              ))}</div>
            </div>
          ) : null}
        </div>
        <div className="p-4 sm:p-5 border-t border-white/10 bg-black/30">
          <div className="flex gap-3">
            <input value={input} onChange={(e) => setInput(e.target.value)} onKeyDown={(e) => e.key === "Enter" && ask()}
              className="flex-1 bg-black/60 border border-white/15 rounded-md px-4 py-3 text-white focus:outline-none focus:ring-2 focus:ring-white/30"
              placeholder="Ask APEX AI, e.g. 'Which credit-limit band defaults most?'" />
            <motion.button onClick={() => ask()} disabled={sending || !input.trim()} className="bg-white text-black px-6 py-3 rounded-md font-medium disabled:opacity-50"
              whileHover={{ scale: 1.04 }} whileTap={{ scale: 0.95 }}>{sending ? "Thinking..." : "Ask"}</motion.button>
          </div>
        </div>
      </div>
    </motion.section>
  );
}
