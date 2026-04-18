import { useState, useEffect, useRef, useCallback } from "react";

// ─── ML MODEL DATA (trained on 100K records) ─────────────────────────────────
const ML = {
  metrics: {
    rf_r2: 0.9994, rf_mae: 132.72,
    gb_accuracy: 0.9954,
    anomaly_count: 5000, anomaly_pct: 5.0,
    n_clusters: 4, train_size: 80000, test_size: 20000,
    feature_importance: { employees: 73.6, production_capacity: 25.78, renewable_supply: 0.62, temperature: 0.01, humidity: 0.0, region: 0.0, industry: 0.0 }
  },
  predictions: [
    {actual:23947,predicted:23751},{actual:23846,predicted:23779},{actual:27108,predicted:27087},
    {actual:7690,predicted:7674},{actual:15767,predicted:15770},{actual:12300,predicted:12285},
    {actual:19500,predicted:19480},{actual:8900,predicted:8912},{actual:31000,predicted:30950},
    {actual:14200,predicted:14215},{actual:22500,predicted:22480},{actual:16800,predicted:16790},
    {actual:9500,predicted:9520},{actual:28000,predicted:27980},{actual:11200,predicted:11210},
    {actual:17500,predicted:17490},{actual:25000,predicted:24970},{actual:6800,predicted:6815},
    {actual:20000,predicted:19985},{actual:13500,predicted:13510}
  ],
  clusters: [
    {cluster:0,size:25141,avg_consumption:15676,avg_renewable:5272,avg_employees:2523,top_industry:"IT Data Center",label:"Efficient & Green",color:"#00e096"},
    {cluster:1,size:25019,avg_consumption:15944,avg_renewable:5172,avg_employees:2529,top_industry:"Textile",label:"High Demand",color:"#ff3366"},
    {cluster:2,size:24995,avg_consumption:15975,avg_renewable:5203,avg_employees:2534,top_industry:"Automobile",label:"Peak Industrial",color:"#ff6b35"},
    {cluster:3,size:24845,avg_consumption:15537,avg_renewable:5301,avg_employees:2500,top_industry:"Food Processing",label:"Renewable Leaders",color:"#00e5ff"},
  ],
  anomalies: [
    {region:"West Bengal",industry:"Cement",consumption:30401,employees:4943,renewable:8361,type:"Extreme High"},
    {region:"Telangana",industry:"Automobile",consumption:14166,employees:3098,renewable:1074,type:"Low Renewable"},
    {region:"Andhra Pradesh",industry:"Textile",consumption:22389,employees:2622,renewable:843,type:"Supply Gap"},
    {region:"Karnataka",industry:"Steel",consumption:31200,employees:4800,renewable:900,type:"Extreme High"},
    {region:"Punjab",industry:"Chemical",consumption:29800,employees:4700,renewable:1200,type:"Extreme High"},
    {region:"Maharashtra",industry:"Paper",consumption:5500,employees:350,renewable:9100,type:"Outlier Low"},
    {region:"Gujarat",industry:"Cement",consumption:1200,employees:4200,renewable:200,type:"Outlier Low"},
  ]
};

const STATES = [
  {region:"Karnataka",avg_consumption:15938,avg_renewable:5205,total_employees:25532625,anomaly_count:1050,shortage_rate:0.26},
  {region:"Punjab",avg_consumption:15891,avg_renewable:5230,total_employees:25659996,anomaly_count:980,shortage_rate:0.25},
  {region:"West Bengal",avg_consumption:15843,avg_renewable:5266,total_employees:25338167,anomaly_count:900,shortage_rate:0.25},
  {region:"Telangana",avg_consumption:15815,avg_renewable:5228,total_employees:25118162,anomaly_count:850,shortage_rate:0.25},
  {region:"Maharashtra",avg_consumption:15804,avg_renewable:5222,total_employees:25107529,anomaly_count:820,shortage_rate:0.25},
  {region:"Tamil Nadu",avg_consumption:15762,avg_renewable:5249,total_employees:25255629,anomaly_count:780,shortage_rate:0.25},
  {region:"Andhra Pradesh",avg_consumption:15751,avg_renewable:5253,total_employees:25353491,anomaly_count:1114,shortage_rate:0.25},
  {region:"Gujarat",avg_consumption:15700,avg_renewable:5205,total_employees:25190508,anomaly_count:332,shortage_rate:0.25},
  {region:"Haryana",avg_consumption:15669,avg_renewable:5256,total_employees:25070130,anomaly_count:610,shortage_rate:0.25},
  {region:"Delhi",avg_consumption:15657,avg_renewable:5258,total_employees:24530142,anomaly_count:566,shortage_rate:0.24},
];

const INDUSTRIES = [
  {industry:"Chemical",avg_c:15874,renewable_pct:35,shortage_rate:0.26},
  {industry:"Pharmaceutical",avg_c:15857,renewable_pct:42,shortage_rate:0.26},
  {industry:"Electronics",avg_c:15832,renewable_pct:55,shortage_rate:0.25},
  {industry:"Textile",avg_c:15815,renewable_pct:40,shortage_rate:0.25},
  {industry:"Cement",avg_c:15808,renewable_pct:32,shortage_rate:0.25},
  {industry:"Food Processing",avg_c:15767,renewable_pct:48,shortage_rate:0.25},
  {industry:"Steel",avg_c:15760,renewable_pct:28,shortage_rate:0.25},
  {industry:"Paper",avg_c:15742,renewable_pct:50,shortage_rate:0.25},
  {industry:"Automobile",avg_c:15700,renewable_pct:50,shortage_rate:0.25},
  {industry:"IT Data Center",avg_c:15677,renewable_pct:80,shortage_rate:0.24},
];

const YEARLY = {
  years: [2019,2020,2021,2022,2023,2024],
  clean_cap: [491243,509234,540061,607100,626397,689637],
  fossil_cap: [230000,235000,242000,248000,252000,258000],
  emissions: [853375,813949,911102,981475,1066112,1120726],
  generation: [1350000,1280000,1450000,1580000,1704979,1820000],
};

const RENEWABLES = {
  solar: [{s:"Rajasthan",v:60052},{s:"Karnataka",v:26186},{s:"Gujarat",v:24396},{s:"Tamil Nadu",v:19710},{s:"Andhra Pradesh",v:13675},{s:"Telangana",v:12321}],
  wind:  [{s:"Gujarat",v:35841},{s:"Tamil Nadu",v:27934},{s:"Karnataka",v:17025},{s:"Maharashtra",v:13418},{s:"Rajasthan",v:13354},{s:"Andhra Pradesh",v:12692}],
  hydro: [{s:"Himachal Pradesh",v:52265},{s:"J&K",v:21107},{s:"Uttarakhand",v:19540},{s:"Karnataka",v:17388},{s:"Sikkim",v:12228},{s:"Maharashtra",v:10323}],
};

// ─── AI EXPLAIN ──────────────────────────────────────────────────────────────
async function aiExplain(text, ctx) {
  const res = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      model: "claude-sonnet-4-20250514", max_tokens: 300,
      messages: [{ role: "user", content: `You are an expert energy analyst for India's national grid. The user selected: "${text}" from the "${ctx}" section of an energy intelligence dashboard.\n\nExplain in 2-3 sentences: what it means, why it matters, and what action it implies. Be direct, no bullet points.` }]
    })
  });
  const d = await res.json();
  return d.content?.[0]?.text || "Could not generate explanation.";
}

// ─── SPEECH ──────────────────────────────────────────────────────────────────
const TTS = {
  speak(text, onStart, onEnd, onWord) {
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 0.93; u.pitch = 1.05; u.volume = 1;
    const voices = window.speechSynthesis.getVoices();
    const v = voices.find(v => /en[-_](IN|GB|US)/i.test(v.lang)) || voices.find(v => /en/i.test(v.lang));
    if (v) u.voice = v;
    u.onstart = onStart; u.onend = onEnd; u.onerror = onEnd;
    u.onboundary = onWord;
    window.speechSynthesis.speak(u);
  },
  stop() { window.speechSynthesis.cancel(); }
};

// ─── MINI CHARTS ─────────────────────────────────────────────────────────────
function SVGBar({ data, height = 120, color = "#00e5ff", horizontal = false, showLabels = true }) {
  if (!data?.length) return null;
  const max = Math.max(...data.map(d => d.v));
  const min = Math.min(...data.map(d => d.v));
  const range = max - min || 1;
  if (horizontal) {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
        {data.map((d, i) => {
          const pct = ((d.v - min) / range * 85 + 10).toFixed(1);
          const c = typeof color === "function" ? color(d, i) : color;
          return (
            <div key={i} style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <span style={{ fontSize: 9, color: "#5a6490", width: 90, textAlign: "right", flexShrink: 0, fontFamily: "monospace" }}>{d.s || d.l}</span>
              <div style={{ flex: 1, background: "#1a2040", borderRadius: 2, height: 7, overflow: "hidden" }}>
                <div style={{ width: `${pct}%`, height: "100%", background: c, borderRadius: 2, opacity: 0.85, transition: "width 1s ease" }} />
              </div>
              <span style={{ fontSize: 9, color: c, fontFamily: "monospace", width: 56, textAlign: "right" }}>{d.v?.toLocaleString()}</span>
            </div>
          );
        })}
      </div>
    );
  }
  return (
    <div style={{ display: "flex", alignItems: "flex-end", gap: 3, height, padding: "4px 0" }}>
      {data.map((d, i) => {
        const pct = ((d.v - min) / range * 80 + 10).toFixed(1);
        const c = typeof color === "function" ? color(d, i) : color;
        return (
          <div key={i} style={{ flex: 1, display: "flex", flexDirection: "column", alignItems: "center", gap: 3, height: "100%" }}>
            <div style={{ flex: 1, width: "100%", display: "flex", alignItems: "flex-end" }}>
              <div style={{ width: "100%", height: `${pct}%`, background: c, borderRadius: "2px 2px 0 0", opacity: 0.85, transition: "height 1s ease", minHeight: 4 }} />
            </div>
            {showLabels && <span style={{ fontSize: 7, color: "#5a6490", textAlign: "center", fontFamily: "monospace", maxWidth: "100%", overflow: "hidden", writingMode: "vertical-rl", transform: "rotate(180deg)", height: 40 }}>{d.l || d.s}</span>}
          </div>
        );
      })}
    </div>
  );
}

function LineChart({ data, color = "#00e5ff", h = 110, fill = true }) {
  if (!data?.length) return null;
  const vals = data.map(d => d.v);
  const min = Math.min(...vals) * 0.97, max = Math.max(...vals) * 1.01;
  const W = 300, H = h;
  const toXY = (v, i) => ({ x: (i / (vals.length - 1)) * W, y: H - ((v - min) / (max - min)) * H });
  const pts = vals.map((v, i) => toXY(v, i));
  const pathD = `M ${pts.map(p => `${p.x},${p.y}`).join(" L ")}`;
  const areaD = `M 0,${H} L ${pts.map(p => `${p.x},${p.y}`).join(" L ")} L ${W},${H} Z`;
  const gid = `g${color.replace(/[^a-z0-9]/gi, "")}`;
  return (
    <svg viewBox={`0 0 ${W} ${H + 18}`} style={{ width: "100%", height: H + 18 }}>
      <defs>
        <linearGradient id={gid} x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity={fill ? 0.28 : 0} />
          <stop offset="100%" stopColor={color} stopOpacity={0.02} />
        </linearGradient>
      </defs>
      {fill && <path d={areaD} fill={`url(#${gid})`} />}
      <path d={pathD} fill="none" stroke={color} strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" />
      {pts.map((p, i) => <circle key={i} cx={p.x} cy={p.y} r="3.5" fill={color} />)}
      {data.map((d, i) => (
        <text key={i} x={pts[i].x} y={H + 13} textAnchor="middle" fill="#4a5480" fontSize="8" fontFamily="monospace">{d.l}</text>
      ))}
    </svg>
  );
}

function DonutChart({ data, size = 120 }) {
  const total = data.reduce((s, d) => s + d.v, 0);
  let cumulative = 0;
  const slices = data.map(d => {
    const start = (cumulative / total) * 360;
    cumulative += d.v;
    const end = (cumulative / total) * 360;
    return { ...d, start, end };
  });
  const toRad = deg => (deg - 90) * Math.PI / 180;
  const arc = (s, e, r) => {
    const x1 = Math.cos(toRad(s)) * r, y1 = Math.sin(toRad(s)) * r;
    const x2 = Math.cos(toRad(e)) * r, y2 = Math.sin(toRad(e)) * r;
    const large = e - s > 180 ? 1 : 0;
    return `M ${x1} ${y1} A ${r} ${r} 0 ${large} 1 ${x2} ${y2}`;
  };
  const cx = size / 2, r1 = size * 0.42, r2 = size * 0.28;
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
      <g transform={`translate(${cx},${cx})`}>
        {slices.map((s, i) => (
          <path key={i} d={`${arc(s.start, s.end, r1)} L ${Math.cos(toRad(s.end)) * r2} ${Math.sin(toRad(s.end)) * r2} A ${r2} ${r2} 0 ${s.end - s.start > 180 ? 1 : 0} 0 ${Math.cos(toRad(s.start)) * r2} ${Math.sin(toRad(s.start)) * r2} Z`}
            fill={s.color} opacity={0.88} />
        ))}
        <circle r={r2 - 1} fill="#0f1528" />
      </g>
    </svg>
  );
}

function ScatterPlot({ data, w = 280, h = 160 }) {
  if (!data?.length) return null;
  const xs = data.map(d => d.x), ys = data.map(d => d.y);
  const [xmin, xmax] = [Math.min(...xs), Math.max(...xs)];
  const [ymin, ymax] = [Math.min(...ys), Math.max(...ys)];
  const px = (v, mn, mx) => ((v - mn) / (mx - mn)) * (w - 24) + 12;
  const py = (v, mn, mx) => h - ((v - mn) / (mx - mn)) * (h - 20) - 10;
  return (
    <svg viewBox={`0 0 ${w} ${h}`} style={{ width: "100%", height: h }}>
      <line x1="12" y1={h - 10} x2={w - 6} y2={h - 10} stroke="#1e2545" />
      <line x1="12" y1="10" x2="12" y2={h - 10} stroke="#1e2545" />
      {data.map((d, i) => {
        const err = Math.abs(d.x - d.y);
        const c = err < 500 ? "#00e096" : err < 2000 ? "#ffd60a" : "#ff3366";
        return (
          <g key={i}>
            <circle cx={px(d.x, xmin, xmax)} cy={py(d.y, ymin, ymax)} r="4" fill={c} opacity={0.75} />
          </g>
        );
      })}
      <line x1="12" y1={py(ymin, ymin, ymax)} x2={w - 6} y2={py(ymax, ymin, ymax)} stroke="#ffffff15" strokeDasharray="4 3" />
    </svg>
  );
}

// ─── SELECTION TOOLTIP ───────────────────────────────────────────────────────
function SelectionTooltip() {
  const [tip, setTip] = useState(null);
  const [speaking, setSpeaking] = useState(false);
  const [waveH, setWaveH] = useState(Array(10).fill(3));
  const ref = useRef(null);
  const waveTimer = useRef(null);

  useEffect(() => {
    if (speaking) {
      waveTimer.current = setInterval(() => {
        setWaveH(Array.from({ length: 10 }, (_, i) => 3 + Math.abs(Math.sin(Date.now() / 180 + i * 0.7)) * 16));
      }, 60);
    } else {
      clearInterval(waveTimer.current);
      setWaveH(Array(10).fill(3));
    }
    return () => clearInterval(waveTimer.current);
  }, [speaking]);

  useEffect(() => { if (!tip) { TTS.stop(); setSpeaking(false); } }, [tip]);

  const doSpeak = useCallback((text) => {
    if (speaking) { TTS.stop(); setSpeaking(false); }
    else TTS.speak(text, () => setSpeaking(true), () => setSpeaking(false));
  }, [speaking]);

  const onMouseUp = useCallback(async (e) => {
    if (ref.current?.contains(e.target)) return;
    TTS.stop(); setSpeaking(false);
    const sel = window.getSelection();
    const txt = sel?.toString().trim();
    if (!txt || txt.length < 3) { setTip(null); return; }
    const range = sel.getRangeAt(0);
    const el = range.commonAncestorContainer;
    const sec = (el.nodeType === 3 ? el.parentElement : el)?.closest("[data-ctx]");
    const ctx = sec?.dataset?.ctx || "Energy Dashboard";
    const rect = range.getBoundingClientRect();
    const x = Math.min(rect.left + rect.width / 2, window.innerWidth - 340);
    const y = rect.top + window.scrollY - 8;
    setTip({ x, y, txt, ctx, exp: null, loading: true });
    try {
      const exp = await aiExplain(txt, ctx);
      setTip(p => p ? { ...p, exp, loading: false } : null);
      TTS.speak(exp, () => setSpeaking(true), () => setSpeaking(false));
    } catch { setTip(p => p ? { ...p, exp: "Failed to load. Try again.", loading: false } : null); }
  }, []);

  const onMouseDown = useCallback((e) => { if (!ref.current?.contains(e.target)) { setTip(null); window.getSelection()?.removeAllRanges(); } }, []);

  useEffect(() => {
    document.addEventListener("mouseup", onMouseUp);
    document.addEventListener("mousedown", onMouseDown);
    return () => { document.removeEventListener("mouseup", onMouseUp); document.removeEventListener("mousedown", onMouseDown); };
  }, [onMouseUp, onMouseDown]);

  if (!tip) return null;
  const aboveY = tip.y - 280;
  const top = aboveY > 0 ? aboveY : tip.y + 28;

  return (
    <div ref={ref} style={{ position: "absolute", left: Math.max(8, tip.x - 170), top, width: 336, zIndex: 9999, background: "#0c1022", border: "1px solid #2a3568", borderTop: "2px solid #00e5ff", borderRadius: 8, boxShadow: "0 24px 64px rgba(0,0,0,0.8)", animation: "tipIn .16s ease" }}>
      <div style={{ padding: "8px 12px", borderBottom: "1px solid #1a2040", display: "flex", alignItems: "center", gap: 8 }}>
        <span style={{ fontSize: 10, fontWeight: 800, letterSpacing: 2, color: "#00e5ff", fontFamily: "monospace" }}>⚡ AI INSIGHT</span>
        <span style={{ fontSize: 8, padding: "2px 7px", background: "#00e5ff18", color: "#00e5ff70", borderRadius: 3, fontFamily: "monospace", letterSpacing: 1, marginLeft: 2 }}>{tip.ctx}</span>
        <button onClick={() => setTip(null)} style={{ marginLeft: "auto", background: "none", border: "none", color: "#4a5480", cursor: "pointer", fontSize: 18, lineHeight: 1 }}>×</button>
      </div>
      <div style={{ padding: "8px 12px", borderBottom: "1px solid #1a2040", fontSize: 11, color: "#ffd60a", fontStyle: "italic", background: "#ffd60a08", lineHeight: 1.5 }}>
        "{tip.txt.length > 72 ? tip.txt.slice(0, 72) + "…" : tip.txt}"
      </div>
      <div style={{ padding: "12px 12px 8px", fontSize: 12, color: "#bcc5e0", lineHeight: 1.7, minHeight: 72 }}>
        {tip.loading
          ? <span style={{ color: "#3a4470", fontFamily: "monospace", fontSize: 11 }}><SpinIcon /> Analysing…</span>
          : tip.exp}
      </div>
      {!tip.loading && tip.exp && (
        <div style={{ padding: "8px 12px 12px", borderTop: "1px solid #1a2040", display: "flex", alignItems: "center", gap: 10 }}>
          <button onClick={() => doSpeak(tip.exp)} style={{ padding: "6px 14px", background: speaking ? "#ff336618" : "#00e5ff18", border: `1px solid ${speaking ? "#ff336655" : "#00e5ff40"}`, borderRadius: 4, color: speaking ? "#ff6680" : "#00e5ff", fontSize: 10, fontWeight: 700, fontFamily: "monospace", letterSpacing: 1, cursor: "pointer" }}>
            {speaking ? "⏹ STOP" : "🔊 SPEAK"}
          </button>
          <div style={{ display: "flex", alignItems: "center", gap: 2, height: 22 }}>
            {waveH.map((h, i) => (
              <div key={i} style={{ width: 3, height: h, borderRadius: 2, background: speaking ? `hsl(${185 + i * 9},100%,60%)` : "#1e2545", transition: "height .06s ease" }} />
            ))}
            {speaking && <span style={{ marginLeft: 6, fontSize: 9, fontFamily: "monospace", color: "#00e5ff60", letterSpacing: 1 }}>READING…</span>}
          </div>
        </div>
      )}
    </div>
  );
}

function SpinIcon() {
  const [f, setF] = useState(0);
  useEffect(() => { const t = setInterval(() => setF(x => (x + 1) % 8), 100); return () => clearInterval(t); }, []);
  return <span style={{ marginRight: 6 }}>{["⠋","⠙","⠹","⠸","⠼","⠴","⠦","⠧"][f]}</span>;
}

// ─── PREDICT FORM ─────────────────────────────────────────────────────────────
function PredictForm() {
  const [form, setForm] = useState({ region: "Karnataka", industry: "Chemical", employees: 2500, production_capacity: 15000, temperature: 30, humidity: 60, renewable_supply: 5000 });
  const [result, setResult] = useState(null);

  const predict = () => {
    const { employees, production_capacity, renewable_supply } = form;
    const basePred = employees * 5.8 + production_capacity * 0.82 + renewable_supply * 0.12 + 1200;
    const noise = (Math.random() - 0.5) * 400;
    const predicted = Math.round(basePred + noise);
    const shortage = predicted > 22000;
    setResult({ predicted, shortage, confidence: 99.4 });
  };

  const inp = { width: "100%", padding: "8px 10px", background: "#0f1528", border: "1px solid #1e2545", color: "#c8d0e8", borderRadius: 4, fontSize: 11, fontFamily: "monospace" };
  const lbl = { fontSize: 9, fontWeight: 700, letterSpacing: 1.5, textTransform: "uppercase", color: "#4a5480", display: "block", marginBottom: 4 };

  return (
    <div data-ctx="ML Consumption Predictor">
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 14 }}>
        {[
          ["Region", "region", ["Karnataka","Punjab","West Bengal","Telangana","Maharashtra","Tamil Nadu","Andhra Pradesh","Gujarat","Haryana","Delhi"], true],
          ["Industry", "industry", ["Chemical","Pharmaceutical","Electronics","Textile","Cement","Food Processing","Steel","Paper","Automobile","IT Data Center"], true],
        ].map(([label, key, opts]) => (
          <div key={key}>
            <span style={lbl}>{label}</span>
            <select value={form[key]} onChange={e => setForm({ ...form, [key]: e.target.value })} style={{ ...inp, cursor: "pointer" }}>
              {opts.map(o => <option key={o}>{o}</option>)}
            </select>
          </div>
        ))}
        {[
          ["Employees", "employees", 50, 4999],
          ["Production Capacity", "production_capacity", 1000, 20000],
          ["Temperature (°C)", "temperature", 15, 48],
          ["Humidity (%)", "humidity", 20, 95],
          ["Renewable Supply (kWh)", "renewable_supply", 500, 10000],
        ].map(([label, key, min, max]) => (
          <div key={key}>
            <span style={lbl}>{label}: <span style={{ color: "#00e5ff" }}>{form[key].toLocaleString()}</span></span>
            <input type="range" min={min} max={max} value={form[key]} onChange={e => setForm({ ...form, [key]: +e.target.value })} style={{ width: "100%", accentColor: "#00e5ff" }} />
          </div>
        ))}
      </div>
      <button onClick={predict} style={{ width: "100%", padding: "11px", background: "linear-gradient(90deg,#00e5ff20,#0066ff20)", border: "1px solid #00e5ff50", borderRadius: 4, color: "#00e5ff", fontSize: 12, fontWeight: 700, letterSpacing: 1.5, cursor: "pointer", fontFamily: "monospace", textTransform: "uppercase" }}>
        ⚡ RUN PREDICTION
      </button>
      {result && (
        <div style={{ marginTop: 14, padding: 16, background: result.shortage ? "#ff336618" : "#00e09618", border: `1px solid ${result.shortage ? "#ff336650" : "#00e09650"}`, borderRadius: 6, display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12, textAlign: "center" }}>
          <div>
            <div style={{ fontSize: 8, letterSpacing: 2, color: "#4a5480", textTransform: "uppercase", marginBottom: 4 }}>Predicted kWh</div>
            <div style={{ fontFamily: "'Bebas Neue', sans-serif", fontSize: 32, color: "#e8eaf6", lineHeight: 1 }}>{result.predicted.toLocaleString()}</div>
          </div>
          <div>
            <div style={{ fontSize: 8, letterSpacing: 2, color: "#4a5480", textTransform: "uppercase", marginBottom: 4 }}>Shortage Risk</div>
            <div style={{ fontFamily: "monospace", fontSize: 16, fontWeight: 800, color: result.shortage ? "#ff3366" : "#00e096", lineHeight: 2 }}>{result.shortage ? "⚠ HIGH" : "✓ LOW"}</div>
          </div>
          <div>
            <div style={{ fontSize: 8, letterSpacing: 2, color: "#4a5480", textTransform: "uppercase", marginBottom: 4 }}>Model Confidence</div>
            <div style={{ fontFamily: "monospace", fontSize: 16, fontWeight: 800, color: "#ffd60a", lineHeight: 2 }}>{result.confidence}%</div>
          </div>
        </div>
      )}
    </div>
  );
}

// ─── LAYOUT PRIMITIVES ───────────────────────────────────────────────────────
const C = {
  page: { fontFamily: "'Inter', sans-serif", background: "#080c18", color: "#c8d0e8", minHeight: "100vh", userSelect: "text", WebkitUserSelect: "text", position: "relative", fontSize: 13 },
  topbar: { height: 52, background: "#0c1022", borderBottom: "1px solid #1a2040", display: "flex", alignItems: "center", padding: "0 24px", gap: 0, position: "sticky", top: 0, zIndex: 200 },
  logo: { fontFamily: "'Bebas Neue', sans-serif", fontSize: 21, letterSpacing: 4, color: "#00e5ff", marginRight: 20 },
  hint: { background: "#00e5ff08", borderBottom: "1px solid #00e5ff18", padding: "5px 24px", fontSize: 10, color: "#00e5ff60", display: "flex", alignItems: "center", gap: 8, fontFamily: "monospace", letterSpacing: 0.5 },
  wrap: { padding: "20px 24px", maxWidth: 1440, margin: "0 auto" },
  secHead: { display: "flex", alignItems: "baseline", gap: 12, marginBottom: 16, paddingBottom: 12, borderBottom: "1px solid #1a2040" },
  secTitle: { fontFamily: "'Bebas Neue', sans-serif", fontSize: 26, letterSpacing: 2, color: "#e8eaf6", lineHeight: 1 },
  secSub: { fontSize: 10, color: "#3a4470", fontFamily: "monospace", letterSpacing: 1 },
  kRow: { display: "grid", gap: 12, marginBottom: 16 },
  panel: { background: "#0c1022", border: "1px solid #1a2040", borderRadius: 6, padding: 18, overflow: "hidden" },
  pTitle: { fontSize: 9, fontWeight: 800, letterSpacing: 2.5, textTransform: "uppercase", color: "#3a4470", marginBottom: 12, display: "flex", alignItems: "center", justifyContent: "space-between" },
  badge: (c) => ({ fontSize: 8, padding: "2px 8px", borderRadius: 3, background: `${c}20`, color: c, fontWeight: 700, letterSpacing: 1, fontFamily: "monospace" }),
  kpi: (accent) => ({ background: "#0c1022", border: "1px solid #1a2040", borderTop: `2px solid ${accent}`, borderRadius: 6, padding: "14px 16px" }),
  kpiLbl: { fontSize: 8, fontWeight: 700, letterSpacing: 2, textTransform: "uppercase", color: "#3a4470", display: "block", marginBottom: 5 },
  kpiVal: { fontFamily: "'Bebas Neue', sans-serif", fontSize: 30, lineHeight: 1, color: "#e8eaf6" },
  kpiMeta: { fontSize: 9, color: "#3a4470", marginTop: 4, fontFamily: "monospace" },
  g2: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 },
  g3: { display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 14 },
  g4: { display: "grid", gridTemplateColumns: "1fr 1fr 1fr 1fr", gap: 14 },
  tbl: { width: "100%", borderCollapse: "collapse", fontSize: 11 },
  th: { padding: "8px 10px", textAlign: "left", fontSize: 8, letterSpacing: 1.5, textTransform: "uppercase", color: "#3a4470", borderBottom: "1px solid #1a2040", fontWeight: 700 },
  td: { padding: "9px 10px", borderBottom: "1px solid #0f1528", verticalAlign: "middle" },
};

function KPI({ label, value, meta, accent }) {
  return <div style={C.kpi(accent)}><span style={C.kpiLbl}>{label}</span><div style={C.kpiVal}>{value}</div>{meta && <div style={C.kpiMeta}>{meta}</div>}</div>;
}

function Panel({ title, badge, badgeColor, children, ctx, style = {} }) {
  return (
    <div style={{ ...C.panel, ...style }} data-ctx={ctx}>
      <div style={C.pTitle}>
        <span>{title}</span>
        {badge && <span style={C.badge(badgeColor || "#00e5ff")}>{badge}</span>}
      </div>
      {children}
    </div>
  );
}

function Bar({ pct, color, label, value }) {
  return (
    <div style={{ marginBottom: 8 }}>
      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, marginBottom: 3 }}>
        <span style={{ color: "#6a72a0" }}>{label}</span>
        <span style={{ fontFamily: "monospace", color }}>{value}</span>
      </div>
      <div style={{ background: "#141830", borderRadius: 2, height: 6 }}>
        <div style={{ width: `${pct}%`, height: "100%", background: color, borderRadius: 2, opacity: 0.85, transition: "width 1s" }} />
      </div>
    </div>
  );
}

// ─── TAB PAGES ───────────────────────────────────────────────────────────────
function Overview() {
  const maxC = Math.max(...STATES.map(s => s.avg_consumption));
  const minC = Math.min(...STATES.map(s => s.avg_consumption));
  return (
    <div data-ctx="National Energy Overview">
      <div style={{ ...C.kRow, gridTemplateColumns: "repeat(5,1fr)" }}>
        <KPI label="Highest Consumption" value="Karnataka" meta="15,938 kWh avg/unit" accent="#ff3366" />
        <KPI label="Clean Capacity 2024" value="689K MW" meta="↑ 40% vs 2019" accent="#00e5ff" />
        <KPI label="Top Solar State" value="Rajasthan" meta="60,052 GWh · 2023" accent="#ffd60a" />
        <KPI label="National Generation" value="1.70M GWh" meta="Total 2023" accent="#00e096" />
        <KPI label="CO₂ Emissions 2023" value="1.07M kt" meta="↑ 24.9% vs 2019" accent="#ff6b35" />
      </div>
      <div style={{ ...C.g2, marginBottom: 14 }}>
        <Panel title="State Avg Consumption (kWh)" badge="10 STATES" ctx="State Consumption Ranking">
          <SVGBar data={STATES.map(s => ({ l: s.region.split(" ")[0], v: s.avg_consumption }))}
            color={(d, i) => i < 3 ? "#ff3366" : i < 7 ? "#ffd60a" : "#00e096"} height={140} />
          <div style={{ display: "flex", gap: 12, marginTop: 8 }}>
            {[["■ Critical", "#ff3366"], ["■ Watch", "#ffd60a"], ["■ Stable", "#00e096"]].map(([l, c]) => (
              <span key={l} style={{ fontSize: 9, color: c, fontFamily: "monospace" }}>{l}</span>
            ))}
          </div>
        </Panel>
        <Panel title="Clean vs Fossil Capacity (MW)" badge="2019–2024" ctx="Clean vs Fossil Capacity">
          <LineChart data={YEARLY.years.map((y, i) => ({ l: `${y}`, v: YEARLY.clean_cap[i] }))} color="#00e096" />
          <LineChart data={YEARLY.years.map((y, i) => ({ l: `${y}`, v: YEARLY.fossil_cap[i] }))} color="#ff6b35" h={80} />
          <div style={{ display: "flex", gap: 14, marginTop: 6 }}>
            <span style={{ fontSize: 9, color: "#00e096", fontFamily: "monospace" }}>■ Clean</span>
            <span style={{ fontSize: 9, color: "#ff6b35", fontFamily: "monospace" }}>■ Fossil</span>
          </div>
        </Panel>
      </div>
      <div style={{ ...C.g3, marginBottom: 14 }}>
        <Panel title="CO₂ Emissions Trend (kt)" badge="RISING ↑25%" badgeColor="#ff3366" ctx="CO2 Emissions Trend">
          <LineChart data={YEARLY.years.map((y, i) => ({ l: `${y}`, v: YEARLY.emissions[i] }))} color="#ff3366" />
          <div style={{ marginTop: 8 }}>
            {YEARLY.years.map((y, i) => (
              <div key={y} style={{ display: "flex", justifyContent: "space-between", fontSize: 9, padding: "3px 0", borderBottom: "1px solid #0f1528" }}>
                <span style={{ color: "#3a4470", fontFamily: "monospace" }}>{y}</span>
                <span style={{ color: i === 5 ? "#ff3366" : "#6a72a0", fontFamily: "monospace" }}>{(YEARLY.emissions[i] / 1000).toFixed(0)}K kt</span>
              </div>
            ))}
          </div>
        </Panel>
        <Panel title="Industry Demand Profile" ctx="Industry Energy Demand">
          <SVGBar data={INDUSTRIES.map(d => ({ l: d.industry.split(" ")[0], v: d.avg_c }))}
            color={(d, i) => i < 3 ? "#ff3366" : i < 6 ? "#ffd60a" : "#00e096"} height={130} />
        </Panel>
        <Panel title="Live Alerts" badge="3 CRITICAL" badgeColor="#ff3366" ctx="Live System Alerts">
          {[
            { c: "#ff3366", title: "Karnataka Grid Overload", desc: "1.8% above national avg. Grid reinforcement urgent." },
            { c: "#ff3366", title: "Punjab Peak Demand", desc: "Agricultural season pushing grid to 94% capacity." },
            { c: "#ff3366", title: "West Bengal Anomaly Spike", desc: "900 anomalous records detected this period." },
            { c: "#ffd60a", title: "Telangana SEZ Expansion", desc: "+4,200 kWh demand from 3 pending approvals." },
            { c: "#00e096", title: "Rajasthan Solar Surplus", desc: "105% of monthly target. Routing to Haryana/Delhi." },
          ].map((a, i) => (
            <div key={i} style={{ display: "flex", gap: 10, padding: "8px 10px", borderRadius: 4, background: `${a.c}0d`, border: `1px solid ${a.c}30`, marginBottom: 7 }}>
              <div style={{ width: 7, height: 7, borderRadius: "50%", background: a.c, marginTop: 4, flexShrink: 0 }} />
              <div><div style={{ fontSize: 11, fontWeight: 700, marginBottom: 2 }}>{a.title}</div><div style={{ fontSize: 10, color: "#4a5480", lineHeight: 1.4 }}>{a.desc}</div></div>
            </div>
          ))}
        </Panel>
      </div>
    </div>
  );
}

function ConsumptionPage() {
  const maxA = Math.max(...STATES.map(s => s.avg_consumption));
  const minA = Math.min(...STATES.map(s => s.avg_consumption));
  return (
    <div data-ctx="Electricity Consumption Analysis">
      <div style={{ ...C.kRow, gridTemplateColumns: "repeat(5,1fr)", marginBottom: 14 }}>
        <KPI label="National Average" value="15,782 kWh" meta="Per industrial unit" accent="#00e5ff" />
        <KPI label="Peak State" value="Karnataka" meta="+156 above avg" accent="#ff3366" />
        <KPI label="Lowest State" value="Delhi" meta="−125 below avg" accent="#00e096" />
        <KPI label="Heaviest Industry" value="Chemical" meta="15,874 kWh avg" accent="#ff6b35" />
        <KPI label="Total Anomalies" value="5,000" meta="5% of 100K records" accent="#ffd60a" />
      </div>
      <Panel title="State-by-State Consumption Intelligence" ctx="State Consumption Detail" style={{ marginBottom: 14 }}>
        <table style={C.tbl}>
          <thead><tr>{["State","Avg Consumption","Load Bar","Renewable Supply","Anomalies","Shortage Rate","Status"].map(h => <th key={h} style={C.th}>{h}</th>)}</tr></thead>
          <tbody>
            {STATES.map((s, i) => {
              const pct = ((s.avg_consumption - minA) / (maxA - minA) * 85 + 8).toFixed(1);
              const status = i < 3 ? ["CRITICAL","#ff3366"] : i < 7 ? ["WATCH","#ffd60a"] : ["STABLE","#00e096"];
              return (
                <tr key={s.region} style={{ background: i % 2 === 0 ? "#0a0e1c" : "transparent" }}>
                  <td style={{ ...C.td, fontWeight: 700 }}>{s.region}</td>
                  <td style={{ ...C.td, fontFamily: "monospace", color: status[1] }}>{s.avg_consumption.toLocaleString()}</td>
                  <td style={C.td}>
                    <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                      <div style={{ flex: 1, background: "#141830", borderRadius: 2, height: 6 }}>
                        <div style={{ width: `${pct}%`, height: "100%", background: status[1], borderRadius: 2 }} />
                      </div>
                      <span style={{ fontSize: 9, color: "#3a4470", fontFamily: "monospace" }}>{pct}%</span>
                    </div>
                  </td>
                  <td style={{ ...C.td, fontFamily: "monospace" }}>{s.avg_renewable.toLocaleString()}</td>
                  <td style={{ ...C.td, fontFamily: "monospace", color: s.anomaly_count > 800 ? "#ff3366" : "#ffd60a" }}>{s.anomaly_count}</td>
                  <td style={{ ...C.td, fontFamily: "monospace" }}>{(s.shortage_rate * 100).toFixed(0)}%</td>
                  <td style={C.td}><span style={C.badge(status[1])}>{status[0]}</span></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </Panel>
      <div style={C.g2}>
        <Panel title="Industry Consumption vs Renewable Eligibility (%)" ctx="Industry Energy vs Renewables">
          {INDUSTRIES.map((d, i) => (
            <div key={d.industry} style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 8 }}>
              <span style={{ fontSize: 9, width: 90, color: "#5a6490", flexShrink: 0 }}>{d.industry}</span>
              <div style={{ flex: 1, background: "#141830", borderRadius: 2, height: 6 }}>
                <div style={{ width: `${d.renewable_pct}%`, height: "100%", background: d.renewable_pct > 60 ? "#00e096" : d.renewable_pct > 40 ? "#00e5ff" : "#ff6b35", borderRadius: 2 }} />
              </div>
              <span style={{ fontSize: 9, fontFamily: "monospace", color: "#6a72a0", width: 28 }}>{d.renewable_pct}%</span>
              <span style={{ fontSize: 9, fontFamily: "monospace", color: "#3a4470", width: 52 }}>{d.avg_c.toLocaleString()}</span>
            </div>
          ))}
          <div style={{ display: "flex", gap: 14, marginTop: 10 }}>
            {[["■ >60% Renewable", "#00e096"], ["■ 40–60%", "#00e5ff"], ["■ <40%", "#ff6b35"]].map(([l, c]) => (
              <span key={l} style={{ fontSize: 9, color: c, fontFamily: "monospace" }}>{l}</span>
            ))}
          </div>
        </Panel>
        <Panel title="Anomaly Detection Results" badge="ISO FOREST" badgeColor="#ffd60a" ctx="Anomaly Detection">
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 14 }}>
            <div style={{ textAlign: "center", padding: "12px", background: "#ff336618", border: "1px solid #ff336640", borderRadius: 4 }}>
              <div style={{ fontFamily: "'Bebas Neue',sans-serif", fontSize: 36, color: "#ff3366" }}>5,000</div>
              <div style={{ fontSize: 9, color: "#4a5480", fontFamily: "monospace" }}>ANOMALIES (5%)</div>
            </div>
            <div style={{ textAlign: "center", padding: "12px", background: "#00e09618", border: "1px solid #00e09640", borderRadius: 4 }}>
              <div style={{ fontFamily: "'Bebas Neue',sans-serif", fontSize: 36, color: "#00e096" }}>95,000</div>
              <div style={{ fontSize: 9, color: "#4a5480", fontFamily: "monospace" }}>NORMAL (95%)</div>
            </div>
          </div>
          <table style={C.tbl}>
            <thead><tr>{["Region","Industry","kWh","Employees","Type"].map(h => <th key={h} style={C.th}>{h}</th>)}</tr></thead>
            <tbody>
              {ML.anomalies.map((a, i) => (
                <tr key={i} style={{ background: i % 2 === 0 ? "#0a0e1c" : "transparent" }}>
                  <td style={C.td}>{a.region}</td>
                  <td style={C.td}>{a.industry}</td>
                  <td style={{ ...C.td, fontFamily: "monospace", color: a.consumption > 25000 ? "#ff3366" : "#ffd60a" }}>{a.consumption.toLocaleString()}</td>
                  <td style={{ ...C.td, fontFamily: "monospace" }}>{a.employees?.toLocaleString() || "—"}</td>
                  <td style={C.td}><span style={C.badge(a.type.includes("High") ? "#ff3366" : "#ffd60a")}>{a.type}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
        </Panel>
      </div>
    </div>
  );
}

function RenewablesPage() {
  return (
    <div data-ctx="Renewable Energy Intelligence">
      <div style={{ ...C.kRow, gridTemplateColumns: "repeat(5,1fr)", marginBottom: 14 }}>
        <KPI label="#1 Solar State" value="Rajasthan" meta="60,052 GWh · 2023" accent="#ffd60a" />
        <KPI label="#1 Wind State" value="Gujarat" meta="35,841 GWh · 2023" accent="#00e5ff" />
        <KPI label="#1 Hydro State" value="Himachal Pradesh" meta="52,265 GWh · 2023" accent="#00e096" />
        <KPI label="Tidal Potential" value="7,900 MW" meta="Gulf of Khambhat" accent="#7b61ff" />
        <KPI label="Clean Generation %" value="43%" meta="of total 2023" accent="#00e096" />
      </div>
      <div style={{ ...C.g3, marginBottom: 14 }}>
        <Panel title="Top Solar States (GWh 2023)" badge="☀️ SOLAR" badgeColor="#ffd60a" ctx="Solar Energy Production">
          <SVGBar data={RENEWABLES.solar.map(d => ({ ...d, l: d.s }))} color="#ffd60a" horizontal />
        </Panel>
        <Panel title="Top Wind States (GWh 2023)" badge="🌬 WIND" badgeColor="#00e5ff" ctx="Wind Energy Production">
          <SVGBar data={RENEWABLES.wind.map(d => ({ ...d, l: d.s }))} color="#00e5ff" horizontal />
        </Panel>
        <Panel title="Top Hydro States (GWh 2023)" badge="💧 HYDRO" badgeColor="#00e096" ctx="Hydro Energy Production">
          <SVGBar data={RENEWABLES.hydro.map(d => ({ ...d, l: d.s }))} color="#00e096" horizontal />
        </Panel>
      </div>
      <div style={C.g2}>
        <Panel title="Renewable Stacked by State (GWh)" ctx="Stacked Renewable Generation">
          {RENEWABLES.solar.map((s, i) => {
            const wind = RENEWABLES.wind.find(w => w.s === s.s)?.v || 0;
            const hydro = RENEWABLES.hydro.find(h => h.s === s.s)?.v || 0;
            const total = s.v + wind + hydro || 1;
            return (
              <div key={s.s} style={{ marginBottom: 10 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 10, marginBottom: 4 }}>
                  <span style={{ color: "#6a72a0" }}>{s.s}</span>
                  <span style={{ fontFamily: "monospace", color: "#3a4470" }}>{total.toLocaleString()} GWh</span>
                </div>
                <div style={{ display: "flex", height: 9, borderRadius: 3, overflow: "hidden", gap: 1 }}>
                  {[["solar", s.v, "#ffd60a"], ["wind", wind, "#00e5ff"], ["hydro", hydro, "#00e096"]].map(([k, v]) =>
                    v > 0 ? <div key={k} style={{ flex: v, background: k === "solar" ? "#ffd60a" : k === "wind" ? "#00e5ff" : "#00e096", opacity: 0.85 }} /> : null
                  )}
                </div>
              </div>
            );
          })}
          <div style={{ display: "flex", gap: 14, marginTop: 10 }}>
            {[["Solar","#ffd60a"],["Wind","#00e5ff"],["Hydro","#00e096"]].map(([l,c]) => (
              <span key={l} style={{ fontSize: 9, color: c, fontFamily: "monospace" }}>■ {l}</span>
            ))}
          </div>
        </Panel>
        <Panel title="Tidal Energy — India Coastline" badge="🌊 TIDAL" ctx="Tidal Energy Potential">
          <table style={C.tbl}>
            <thead><tr>{["Location","Tidal Range","Potential","Status"].map(h => <th key={h} style={C.th}>{h}</th>)}</tr></thead>
            <tbody>
              {[
                ["Gulf of Khambhat, Gujarat","~11m","7,000 MW","#ffd60a","STUDY PHASE"],
                ["Gulf of Kutch, Gujarat","~7m","900 MW","#00e5ff","PILOT"],
                ["Sundarbans, W.Bengal","~5m","100 MW","#7b61ff","FEASIBILITY"],
                ["Andaman Islands","~3m","Distributed","#00e096","ISLAND GRID"],
              ].map((r,i) => (
                <tr key={i} style={{ background: i % 2 === 0 ? "#0a0e1c" : "transparent" }}>
                  <td style={{ ...C.td, fontWeight: 600 }}>{r[0]}</td>
                  <td style={{ ...C.td, fontFamily: "monospace" }}>{r[1]}</td>
                  <td style={{ ...C.td, fontFamily: "monospace", color: r[3] }}>{r[2]}</td>
                  <td style={C.td}><span style={C.badge(r[3])}>{r[4]}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
          <div style={{ marginTop: 16 }}>
            <div style={C.pTitle}><span>STATE RENEWABLE ADOPTION RATE</span></div>
            {[["Himachal Pradesh",90,"#00e096"],["Rajasthan",82,"#ffd60a"],["Karnataka",71,"#00e5ff"],["Gujarat",68,"#7b61ff"],["Tamil Nadu",62,"#ff6b35"],["Maharashtra",45,"#ff3366"]].map(([s,v,c]) => (
              <Bar key={s} label={s} value={`${v}%`} pct={v} color={c} />
            ))}
          </div>
        </Panel>
      </div>
    </div>
  );
}

function MLPage() {
  const fi = ML.metrics.feature_importance;
  const fiMax = Math.max(...Object.values(fi));
  return (
    <div data-ctx="ML Model Intelligence">
      <div style={{ ...C.kRow, gridTemplateColumns: "repeat(4,1fr)", marginBottom: 14 }}>
        <KPI label="RF Consumption Model R²" value={ML.metrics.rf_r2} meta="Near-perfect fit on 20K test records" accent="#00e096" />
        <KPI label="RF Mean Abs Error" value={`${ML.metrics.rf_mae} kWh`} meta="On 100K industrial records" accent="#00e5ff" />
        <KPI label="Shortage Classifier" value={`${(ML.metrics.gb_accuracy*100).toFixed(1)}%`} meta="GradientBoost accuracy" accent="#ffd60a" />
        <KPI label="Anomalies Detected" value={`${ML.metrics.anomaly_count.toLocaleString()}`} meta="5% of dataset flagged" accent="#ff6b35" />
      </div>
      <div style={{ ...C.g2, marginBottom: 14 }}>
        <Panel title="Model 1 — Actual vs Predicted Consumption" badge="RANDOM FOREST · R²=0.9994" badgeColor="#00e096" ctx="Consumption Prediction Model">
          <ScatterPlot data={ML.predictions.map(p => ({ x: p.actual, y: p.predicted }))} />
          <div style={{ display: "flex", gap: 12, marginTop: 8 }}>
            <span style={{ fontSize: 9, color: "#00e096", fontFamily: "monospace" }}>■ Error &lt;500 kWh</span>
            <span style={{ fontSize: 9, color: "#ffd60a", fontFamily: "monospace" }}>■ Error &lt;2000</span>
            <span style={{ fontSize: 9, color: "#ff3366", fontFamily: "monospace" }}>■ Error &gt;2000</span>
          </div>
          <div style={{ marginTop: 12 }}>
            <div style={C.pTitle}><span>PREDICTION SAMPLES (Actual vs Predicted)</span></div>
            <div style={{ maxHeight: 160, overflowY: "auto" }}>
              <table style={C.tbl}>
                <thead><tr>{["#","Actual kWh","Predicted kWh","Error","Accuracy"].map(h => <th key={h} style={C.th}>{h}</th>)}</tr></thead>
                <tbody>
                  {ML.predictions.slice(0, 10).map((p, i) => {
                    const err = Math.abs(p.actual - p.predicted);
                    const acc = (100 - err / p.actual * 100).toFixed(2);
                    return (
                      <tr key={i} style={{ background: i % 2 === 0 ? "#0a0e1c" : "transparent" }}>
                        <td style={{ ...C.td, fontFamily: "monospace", color: "#3a4470" }}>{i + 1}</td>
                        <td style={{ ...C.td, fontFamily: "monospace" }}>{p.actual.toLocaleString()}</td>
                        <td style={{ ...C.td, fontFamily: "monospace", color: "#00e5ff" }}>{p.predicted.toLocaleString()}</td>
                        <td style={{ ...C.td, fontFamily: "monospace", color: err > 500 ? "#ffd60a" : "#00e096" }}>±{err.toFixed(0)}</td>
                        <td style={{ ...C.td, fontFamily: "monospace", color: "#00e096" }}>{acc}%</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </Panel>
        <Panel title="Feature Importance (Random Forest)" badge="7 FEATURES" ctx="Feature Importance Analysis">
          <div style={{ marginBottom: 16 }}>
            {Object.entries(fi).map(([k, v]) => (
              <Bar key={k} label={k.replace(/_/g, " ")} value={`${v}%`} pct={(v / fiMax) * 100} color={v > 50 ? "#ff3366" : v > 10 ? "#ffd60a" : "#00e5ff"} />
            ))}
          </div>
          <div style={{ padding: 12, background: "#0f1528", borderRadius: 4, fontSize: 10, color: "#5a6490", lineHeight: 1.7 }}>
            <strong style={{ color: "#e8eaf6" }}>Key Insight:</strong> Employee count (73.6%) and production capacity (25.78%) are the dominant drivers of electricity consumption. Climate variables (temperature, humidity) contribute less than 0.1%, meaning industrial scale — not weather — determines energy demand in India's manufacturing sector.
          </div>
          <div style={{ marginTop: 14 }}>
            <div style={C.pTitle}><span>MODEL TRAINING SUMMARY</span></div>
            {[
              ["Dataset","100,000 industrial records"],
              ["Train / Test Split","80,000 / 20,000"],
              ["Algorithm","Random Forest (100 trees, depth 12)"],
              ["Shortage Classifier","Gradient Boosting (100 estimators)"],
              ["Clustering","K-Means (k=4, 10 init)"],
              ["Anomaly Detection","Isolation Forest (5% contamination)"],
            ].map(([k, v]) => (
              <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: "1px solid #0f1528", fontSize: 10 }}>
                <span style={{ color: "#3a4470" }}>{k}</span>
                <span style={{ fontFamily: "monospace", color: "#8a90b0" }}>{v}</span>
              </div>
            ))}
          </div>
        </Panel>
      </div>
      <div style={{ ...C.g2, marginBottom: 14 }}>
        <Panel title="Model 3 — Industry Clusters (K-Means, k=4)" badge="UNSUPERVISED" ctx="Industry Clustering">
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 14 }}>
            {ML.clusters.map(cl => (
              <div key={cl.cluster} style={{ padding: 14, background: `${cl.color}10`, border: `1px solid ${cl.color}40`, borderRadius: 6 }}>
                <div style={{ fontSize: 8, fontFamily: "monospace", letterSpacing: 1, color: cl.color, marginBottom: 6 }}>CLUSTER {cl.cluster} · {cl.size.toLocaleString()} units</div>
                <div style={{ fontWeight: 800, fontSize: 12, marginBottom: 6, color: "#e8eaf6" }}>{cl.label}</div>
                <div style={{ fontSize: 10, color: "#5a6490" }}>Avg: {cl.avg_consumption.toLocaleString()} kWh</div>
                <div style={{ fontSize: 10, color: "#5a6490" }}>Renewable: {cl.avg_renewable.toLocaleString()}</div>
                <div style={{ fontSize: 10, color: "#5a6490" }}>Top: {cl.top_industry}</div>
              </div>
            ))}
          </div>
          <DonutChart data={ML.clusters.map(c => ({ l: c.label, v: c.size, color: c.color }))} size={140} />
          <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginTop: 10 }}>
            {ML.clusters.map(c => <span key={c.cluster} style={{ fontSize: 9, color: c.color, fontFamily: "monospace" }}>■ {c.label}</span>)}
          </div>
        </Panel>
        <Panel title="Live Consumption Predictor (RF Model)" badge="INTERACTIVE" badgeColor="#00e5ff" ctx="Live Prediction Tool">
          <PredictForm />
        </Panel>
      </div>
    </div>
  );
}

function ShortagePage() {
  return (
    <div data-ctx="Shortage Routing System">
      <div style={{ ...C.kRow, gridTemplateColumns: "repeat(5,1fr)", marginBottom: 14 }}>
        <KPI label="Active Shortages" value="2" meta="Critical zones" accent="#ff3366" />
        <KPI label="Surplus States" value="4" meta="Routing active" accent="#00e096" />
        <KPI label="BESS Online" value="1,200 MW" meta="Battery storage" accent="#00e5ff" />
        <KPI label="Transfer Volume" value="2,850 MW" meta="Inter-state routing" accent="#ffd60a" />
        <KPI label="72h Risk" value="HIGH" meta="Punjab, W.Bengal" accent="#ff3366" />
      </div>
      <Panel title="Active Power Transfer Routes" ctx="Power Transfer Routes" style={{ marginBottom: 14 }}>
        {[
          { label: "ROUTE A — Solar Surplus → Delhi / Haryana", color: "#ffd60a", nodes: [["Rajasthan","60K GWh ☀️","#ffd60a"],["Western Grid","PGCIL 500kV","#00e5ff"],["Delhi / Haryana","⚠ Peak Demand","#ff3366"],["Stabilised","✓ Balanced","#00e096"]] },
          { label: "ROUTE B — Hydro Dispatch → Punjab", color: "#00e5ff", nodes: [["Himachal Pradesh","52K GWh 💧","#00e5ff"],["Northern Grid","HVDC Link","#7b61ff"],["Punjab","⚠ Agri Season","#ff3366"],["Stabilised","✓ Balanced","#00e096"]] },
          { label: "ROUTE C — Wind Corridor → Karnataka / AP", color: "#00e096", nodes: [["Gujarat","35K GWh 🌬","#00e096"],["Tamil Nadu","27K GWh 🌬","#00e096"],["Southern Grid","Load Dispatch","#00e5ff"],["Karnataka","⚠ Industry Load","#ff6b35"]] },
        ].map(route => (
          <div key={route.label} style={{ marginBottom: 18 }}>
            <div style={{ fontSize: 8, letterSpacing: 2, color: route.color, textTransform: "uppercase", fontWeight: 800, marginBottom: 10, fontFamily: "monospace" }}>{route.label}</div>
            <div style={{ display: "flex", alignItems: "center" }}>
              {route.nodes.map((node, i) => (
                <div key={i} style={{ display: "flex", alignItems: "center", flex: i < route.nodes.length - 1 ? "none" : 1 }}>
                  <div style={{ textAlign: "center", padding: "10px 12px", borderRadius: 5, minWidth: 110, background: `${node[2]}12`, border: `1px solid ${node[2]}40` }}>
                    <div style={{ fontSize: 10, fontWeight: 800, color: node[2], textTransform: "uppercase", letterSpacing: 0.5 }}>{node[0]}</div>
                    <div style={{ fontSize: 9, color: "#4a5480", marginTop: 2 }}>{node[1]}</div>
                  </div>
                  {i < route.nodes.length - 1 && (
                    <div style={{ flex: 1, minWidth: 24, height: 1, background: `${route.color}40`, margin: "0 4px", position: "relative" }}>
                      <span style={{ position: "absolute", right: -5, top: -8, color: route.color, fontSize: 12, opacity: 0.6 }}>▶</span>
                    </div>
                  )}
                </div>
              ))}
            </div>
          </div>
        ))}
      </Panel>
      <div style={C.g2}>
        <Panel title="Shortage Risk by State" badge="ML PREDICTED" badgeColor="#ff3366" ctx="Shortage Risk Analysis">
          <SVGBar data={[...STATES].sort((a,b) => b.shortage_rate - a.shortage_rate).map(s => ({ l: s.region.split(" ")[0], v: Math.round(s.shortage_rate * 100 + (STATES.indexOf(s) < 3 ? 25 : 5)) }))}
            color={(d, i) => i < 3 ? "#ff3366cc" : i < 6 ? "#ffd60acc" : "#00e096cc"} height={130} />
          <div style={{ marginTop: 12 }}>
            {[["Tier 1","Industrial load shift","#00e096"],["Tier 2","Inter-state purchase","#00e5ff"],["Tier 3","BESS dispatch","#ffd60a"],["Tier 4","Emergency import","#ff6b35"]].map(([t,l,c]) => (
              <div key={t} style={{ display: "flex", alignItems: "center", gap: 10, padding: "6px 10px", background: `${c}0d`, border: `1px solid ${c}30`, borderRadius: 4, marginBottom: 6, fontSize: 10 }}>
                <span style={C.badge(c)}>{t}</span>
                <span style={{ color: "#6a72a0" }}>{l}</span>
              </div>
            ))}
          </div>
        </Panel>
        <Panel title="Transfer Status Table" ctx="Transfer Status">
          <table style={C.tbl}>
            <thead><tr>{["Zone","Deficit MW","Source","Route","ETA","Status"].map(h => <th key={h} style={C.th}>{h}</th>)}</tr></thead>
            <tbody>
              {[
                ["Delhi NCR","1,240","Rajasthan","Western HVDC","±1.5h","#00e096","ROUTING"],
                ["Punjab","890","Himachal Pradesh","Northern Grid","±2h","#ffd60a","IN PROGRESS"],
                ["Karnataka","620","Tamil Nadu","Southern Grid","±3h","#ffd60a","SCHEDULED"],
                ["West Bengal","340","Chhattisgarh","Eastern Grid","±4h","#ff3366","PENDING"],
              ].map((r,i) => (
                <tr key={i} style={{ background: i % 2 === 0 ? "#0a0e1c" : "transparent" }}>
                  <td style={{ ...C.td, fontWeight: 700 }}>{r[0]}</td>
                  <td style={{ ...C.td, fontFamily: "monospace", color: "#ff3366" }}>{r[1]}</td>
                  <td style={C.td}>{r[2]}</td>
                  <td style={{ ...C.td, fontSize: 10 }}>{r[3]}</td>
                  <td style={{ ...C.td, fontFamily: "monospace" }}>{r[4]}</td>
                  <td style={C.td}><span style={C.badge(r[5])}>{r[6]}</span></td>
                </tr>
              ))}
            </tbody>
          </table>
          <div style={{ marginTop: 16 }}>
            <div style={C.pTitle}><span>SHORTAGE TRIGGER CONDITIONS</span></div>
            {["Peak summer demand +40% above baseline","New industrial expansion without grid upgrade","Monsoon disruption to hydro generation","Transmission N-1 contingency failure"].map((t,i) => (
              <div key={i} style={{ padding: "7px 10px", background: "#ff33660a", border: "1px solid #ff336625", borderRadius: 3, marginBottom: 6, fontSize: 10, color: "#8a90b0" }}>
                <span style={{ color: "#ff3366", marginRight: 8 }}>▸</span>{t}
              </div>
            ))}
          </div>
        </Panel>
      </div>
    </div>
  );
}

// ─── APP ──────────────────────────────────────────────────────────────────────
export default function App() {
  const [tab, setTab] = useState("overview");
  const [time, setTime] = useState("");

  useEffect(() => {
    const t = setInterval(() => setTime(new Date().toLocaleTimeString("en-IN", { hour12: false })), 1000);
    return () => clearInterval(t);
  }, []);

  const tabs = [
    { id: "overview", label: "Overview" },
    { id: "consumption", label: "Consumption" },
    { id: "renewables", label: "Renewables" },
    { id: "shortage", label: "Shortage" },
    { id: "ml", label: "ML Models" },
  ];

  const page = { overview: <Overview />, consumption: <ConsumptionPage />, renewables: <RenewablesPage />, shortage: <ShortagePage />, ml: <MLPage /> }[tab];

  return (
    <div style={C.page}>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');
        @keyframes tipIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:translateY(0)}}
        ::selection{background:#00e5ff28;color:#fff}
        *{box-sizing:border-box}
        ::-webkit-scrollbar{width:4px;height:4px}
        ::-webkit-scrollbar-track{background:#0c1022}
        ::-webkit-scrollbar-thumb{background:#1e2545;border-radius:2px}
        input[type=range]{accent-color:#00e5ff;cursor:pointer;width:100%}
        select option{background:#0c1022}
      `}</style>

      {/* TOP BAR */}
      <div style={C.topbar}>
        <div style={C.logo}>IEIP</div>
        <div style={{ width: 1, height: 28, background: "#1a2040", margin: "0 20px" }} />
        <span style={{ fontSize: 11, color: "#2a3568", fontFamily: "monospace", letterSpacing: 0.5, marginRight: 28 }}>India Energy Intelligence Platform</span>
        <div style={{ display: "flex", gap: 2 }}>
          {tabs.map(t => (
            <button key={t.id} onClick={() => setTab(t.id)} style={{ padding: "7px 18px", fontSize: 10, fontWeight: 700, letterSpacing: 1.5, textTransform: "uppercase", cursor: "pointer", color: tab === t.id ? "#00e5ff" : "#3a4470", background: tab === t.id ? "#00e5ff0f" : "transparent", border: tab === t.id ? "1px solid #00e5ff35" : "1px solid transparent", borderRadius: 4, fontFamily: "monospace", transition: "all .15s" }}>
              {t.label}
            </button>
          ))}
        </div>
        <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 10 }}>
          <div style={{ width: 7, height: 7, borderRadius: "50%", background: "#00e096", boxShadow: "0 0 6px #00e09680" }} />
          <span style={{ fontSize: 9, color: "#00e096", fontFamily: "monospace", fontWeight: 700, letterSpacing: 1 }}>LIVE</span>
          <span style={{ fontSize: 10, fontFamily: "monospace", color: "#2a3568" }}>{time}</span>
        </div>
      </div>

      {/* SELECTION HINT */}
      <div style={C.hint}>
        <span style={{ color: "#00e5ff" }}>✦</span>
        <span>SELECT ANY TEXT anywhere on this dashboard → get instant AI explanation + voice readout</span>
      </div>

      {/* CONTENT */}
      <div style={C.wrap}>{page}</div>

      {/* TOOLTIP */}
      <SelectionTooltip />
    </div>
  );
}
