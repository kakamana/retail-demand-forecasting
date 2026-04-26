"use client";

import { useEffect, useState } from "react";

const API = process.env.NEXT_PUBLIC_API ?? "http://localhost:8000";

type HistoryPoint = { date: string; actual: number };
type ForecastPoint = { date: string; forecast: number; lower: number; upper: number };
type ForecastResponse = {
  sku: string;
  store: string;
  history: HistoryPoint[];
  forecast: ForecastPoint[];
};

export default function Home() {
  const [skus, setSkus] = useState<string[]>([]);
  const [stores, setStores] = useState<string[]>([]);
  const [sku, setSku] = useState("S-001");
  const [store, setStore] = useState("T-01");
  const [h, setH] = useState(14);
  const [out, setOut] = useState<ForecastResponse | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    fetch(`${API}/skus`).then((r) => r.json()).then((s) => {
      setSkus(s); if (s.length) setSku(s[0]);
    }).catch(() => {});
    fetch(`${API}/stores`).then((r) => r.json()).then((s) => {
      setStores(s); if (s.length) setStore(s[0]);
    }).catch(() => {});
  }, []);

  async function run() {
    setLoading(true);
    try {
      const res = await fetch(`${API}/forecast/${sku}/${store}?h=${h}`);
      setOut(await res.json());
    } finally {
      setLoading(false);
    }
  }

  return (
    <main className="min-h-screen p-8 max-w-4xl mx-auto">
      <h1 className="text-3xl font-bold">Retail Demand Forecast</h1>
      <p className="opacity-70 mb-6">
        Pick a SKU x store, choose a horizon, see the forecast with the 90% interval band on top of the recent history.
      </p>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 rounded-2xl border p-4">
        <Select label="SKU" v={sku} options={skus} onChange={setSku} />
        <Select label="Store" v={store} options={stores} onChange={setStore} />
        <label className="flex flex-col text-sm">
          <span className="opacity-70 mb-1">Horizon (days)</span>
          <input type="number" min={1} max={28} value={h}
            onChange={(e) => setH(Number(e.target.value))} className="rounded-md border px-2 py-1" />
        </label>
      </div>

      <button
        onClick={run} disabled={loading}
        className="mt-4 rounded-xl px-4 py-2 bg-black text-white disabled:opacity-50"
      >
        {loading ? "Forecasting..." : "Run forecast"}
      </button>

      {out && (
        <div className="mt-6 rounded-2xl border p-4">
          <div className="text-xs uppercase opacity-60 mb-2">{out.sku} - {out.store}</div>
          <ForecastChart history={out.history} forecast={out.forecast} />
          <table className="mt-4 w-full text-xs">
            <thead><tr className="text-left opacity-60"><th>date</th><th>forecast</th><th>lower</th><th>upper</th></tr></thead>
            <tbody>
              {out.forecast.map((p) => (
                <tr key={p.date}>
                  <td>{p.date}</td>
                  <td>{p.forecast.toFixed(1)}</td>
                  <td>{p.lower.toFixed(1)}</td>
                  <td>{p.upper.toFixed(1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </main>
  );
}

function Select({
  label, v, options, onChange,
}: { label: string; v: string; options: string[]; onChange: (s: string) => void }) {
  return (
    <label className="flex flex-col text-sm">
      <span className="opacity-70 mb-1">{label}</span>
      <select value={v} onChange={(e) => onChange(e.target.value)} className="rounded-md border px-2 py-1">
        {options.map((o) => <option key={o} value={o}>{o}</option>)}
      </select>
    </label>
  );
}

function ForecastChart({
  history, forecast,
}: { history: HistoryPoint[]; forecast: ForecastPoint[] }) {
  const W = 700; const H = 240; const PAD = 30;
  const allDates = [...history.map((p) => p.date), ...forecast.map((p) => p.date)];
  const allY = [
    ...history.map((p) => p.actual),
    ...forecast.map((p) => p.upper),
  ];
  const yMax = Math.max(1, ...allY) * 1.1;
  const yMin = 0;
  const sx = (i: number) => PAD + (i / (allDates.length - 1)) * (W - 2 * PAD);
  const sy = (y: number) => H - PAD - ((y - yMin) / (yMax - yMin)) * (H - 2 * PAD);

  // history line
  const histPath = history.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(i).toFixed(2)} ${sy(p.actual).toFixed(2)}`).join(" ");

  // forecast line + band
  const fcStart = history.length;
  const fcLine = forecast.map((p, k) => {
    const i = fcStart + k;
    return `${k === 0 ? "M" : "L"} ${sx(i).toFixed(2)} ${sy(p.forecast).toFixed(2)}`;
  }).join(" ");

  const upper = forecast.map((p, k) => {
    const i = fcStart + k;
    return `${k === 0 ? "M" : "L"} ${sx(i).toFixed(2)} ${sy(p.upper).toFixed(2)}`;
  }).join(" ");
  const lowerRev = [...forecast].reverse().map((p, k) => {
    const i = fcStart + (forecast.length - 1 - k);
    return `L ${sx(i).toFixed(2)} ${sy(p.lower).toFixed(2)}`;
  }).join(" ");
  const band = `${upper} ${lowerRev} Z`;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
      <rect x={0} y={0} width={W} height={H} fill="white" />
      <line x1={sx(fcStart - 0.5)} y1={PAD} x2={sx(fcStart - 0.5)} y2={H - PAD} stroke="#94a3b8" strokeDasharray="4 4" />
      <path d={band} fill="rgba(220, 38, 38, 0.15)" stroke="none" />
      <path d={histPath} fill="none" stroke="#0f172a" strokeWidth={1.5} />
      <path d={fcLine} fill="none" stroke="#dc2626" strokeWidth={1.5} />
      <text x={sx(fcStart - 0.5) + 4} y={PAD + 12} fill="#475569" fontSize="11">forecast</text>
      <text x={2} y={PAD + 4} fill="#475569" fontSize="10">{yMax.toFixed(0)}</text>
      <text x={2} y={H - PAD} fill="#475569" fontSize="10">0</text>
    </svg>
  );
}
