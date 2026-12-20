// FastAPI client. Same origin: Vite proxies /api in dev, nginx proxies it in Docker.
async function request(path, options = {}) {
  const response = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail || `${response.status} ${response.statusText}`);
  return body;
}

export const api = {
  health: () => request("/api/health"),
  dashboard: () => request("/api/dashboard"),
  warehouse: () => request("/api/warehouse"),
  status: () => request("/api/pipeline/status"),
  run: () => request("/api/pipeline/run", { method: "POST" }),
  predict: (client) => request("/api/predict", { method: "POST", body: JSON.stringify(client) }),
  ask: (question) => request("/api/ai-query", { method: "POST", body: JSON.stringify({ question }) }),
  execSql: (sql) => request("/api/ai-sql-exec", { method: "POST", body: JSON.stringify({ sql }) })
};

export const AIRFLOW_UI = `${window.location.protocol}//${window.location.hostname}:8080`;
export const plotUrl = (name, stamp = "") => `/api/plots/${name}.png${stamp ? `?v=${encodeURIComponent(stamp)}` : ""}`;

export const pct = (v, digits = 1) => (v == null || Number.isNaN(v) ? "–" : `${(v * 100).toFixed(digits)}%`);
export const num = (v, digits = 3) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(digits));
export const money = (v) => (v == null ? "–" : `NT$${Math.round(v).toLocaleString()}`);

// Validated categorical order on the #111 surface (dataviz validator: all checks pass).
export const SERIES = ["#ff5a47", "#338ced", "#00a888", "#d28e05"];
export const BRAND = "#ff4533";
export const MUTED = "rgba(255,255,255,0.22)";
export const BLUE = "#338ced";
