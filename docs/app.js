// Learning to Hedge: every interactive figure on the page.
// Chapters 01-03 simulate a Black-Scholes market in the browser; chapters 06-08 draw precomputed runs
// from data.js (make_site.py) and bench.js (make_bench.py).
(() => {
  "use strict";
  const DATA = window.SITE_DATA, BENCH = window.BENCH || [];
  const NS = "http://www.w3.org/2000/svg";
  const $ = (s) => document.querySelector(s);
  const svg = (tag, attrs = {}, parent, text) => { const e = document.createElementNS(NS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; if (parent) parent.appendChild(e); return e; };
  const h = (tag, attrs = {}, parent, text) => { const e = document.createElement(tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text !== undefined) e.textContent = text; if (parent) parent.appendChild(e); return e; };
  const lin = (d0, d1, r0, r1) => (v) => r0 + (v - d0) * (r1 - r0) / (d1 - d0);
  const logs = (d0, d1, r0, r1) => { const a = Math.log10(d0), b = Math.log10(d1); return (v) => r0 + (Math.log10(v) - a) * (r1 - r0) / (b - a); };
  const money = (v, d = 2) => (v < 0 ? "−" : "") + "$" + Math.abs(v).toFixed(d);
  const signed = (v, d = 2) => (v < 0 ? "−" : "+") + "$" + Math.abs(v).toFixed(d);
  const num = (v, d = 2) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
  const P = (pts) => pts.map((p, i) => (i ? "L" : "M") + p[0].toFixed(1) + "," + p[1].toFixed(1)).join("");
  const stairs = (ys, sx, sy) => P(ys.map((y, t) => [[sx(t), sy(y)], [sx(t + 1), sy(y)]]).flat());
  const erf = (x) => { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + 0.3275911 * x); return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x)); };
  const ncdf = (x) => 0.5 * (1 + erf(x / Math.SQRT2)), npdf = (x) => Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI);
  const ticks = (lo, hi, n = 5) => {
    const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const step = [1, 2, 2.5, 5, 10].map((s) => s * mag).reduce((a, b) => (Math.abs((hi - lo) / b - n) < Math.abs((hi - lo) / a - n) ? b : a));
    const out = []; for (let t = Math.ceil(lo / step - 1e-9) * step; t <= hi + 1e-9; t += step) out.push(+t.toFixed(10));
    return out;
  };

  // one color and one name per method, everywhere
  const COLOR = { delta: "var(--delta)", ww: "var(--ww)", dp: "var(--dp)", mpc: "var(--mpc)", learned: "var(--nn)", mlp: "var(--mlp)", garch: "var(--nn)" };
  const NAME = { delta: "Daily delta", ww: "Whalley–Wilmott", dp: "Exact DP", mpc: "MPC band", learned: "Learned band", mlp: "Learned MLP", garch: "Band (GARCH)" };
  const REAL = { delta_daily: "delta", ww: "ww", dp: "dp", mpc_band: "mpc", deep_band: "learned", deep_mlp: "mlp", deep_band_garch: "garch" };

  // ---------------------------------------------------------------- chart frame and controls
  function plot(host, o) {
    host.replaceChildren();
    const W = Math.max(240, host.clientWidth), H = o.h, m = Object.assign({ t: 22, r: 12, b: o.xl ? 42 : 24, l: 46 }, o.m || {});
    const s = svg("svg", { viewBox: `0 0 ${W} ${H}`, width: W, height: H, role: "img", "aria-label": o.aria || "" }, host);
    const x0 = m.l, x1 = W - m.r, y0 = H - m.b, y1 = m.t;
    const sx = (o.xlog ? logs : lin)(o.x[0], o.x[1], x0, x1), sy = (o.ylog ? logs : lin)(o.y[0], o.y[1], y0, y1);
    for (const t of o.yt || []) { svg("line", { x1: x0, x2: x1, y1: sy(t), y2: sy(t), class: "g" }, s); svg("text", { x: x0 - 8, y: sy(t) + 4, "text-anchor": "end", class: "tk" }, s, (o.yf || String)(t)); }
    svg("line", { x1: x0, x2: x1, y1: y0, y2: y0, class: "ax" }, s);
    for (const t of o.xt || []) svg("text", { x: sx(t), y: y0 + 16, "text-anchor": "middle", class: "tk" }, s, (o.xf || String)(t));
    if (o.xl) svg("text", { x: (x0 + x1) / 2, y: H - 6, "text-anchor": "middle", class: "lb" }, s, o.xl);
    if (o.yl) svg("text", { x: x0, y: 12, class: "lb" }, s, o.yl);
    return { s, sx, sy, x0, x1, y0, y1, W, H };
  }
  const draws = [];
  const live = (fn) => { draws.push(fn); fn(); return fn; };
  let rt; addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(() => draws.forEach((f) => f()), 150); });
  function seg(host, options, value, onPick) {
    host.replaceChildren(); host.setAttribute("role", "group");
    const bs = options.map((o) => { const b = h("button", { type: "button", "aria-pressed": String(o.value === value) }, host, o.label);
      b.addEventListener("click", () => { bs.forEach((x) => x.setAttribute("aria-pressed", String(x === b))); onPick(o.value); }); return b; });
  }
  function chips(host, keys, on, onChange) {
    host.replaceChildren();
    for (const k of keys) { const b = h("button", { type: "button", "aria-pressed": String(on.has(k)), style: `--c: ${COLOR[k]}` }, host); h("i", {}, b); b.append(NAME[k]);
      b.addEventListener("click", () => { on.has(k) ? on.delete(k) : on.add(k); b.setAttribute("aria-pressed", String(on.has(k))); onChange(); }); }
  }
  const legend = (host, items) => { host.replaceChildren(); for (const [cls, color, label] of items) { const li = h("li", {}, host); h("i", { class: cls, style: `--c: ${color}` }, li); li.append(label); } };
  const sw = (td, key, label) => { h("span", { class: "sw", style: `--c: ${COLOR[key]}` }, td); td.append(label || NAME[key]); };
  const table = (host, head, rows) => { host.replaceChildren(); const tr = h("tr", {}, h("thead", {}, host)); head.forEach((t) => h("th", {}, tr, t)); const body = h("tbody", {}, host);
    for (const r of rows) { const row = h("tr", r.hl ? { class: "hl" } : {}, body); r.cells.forEach((c, i) => { const td = h("td", {}, row); if (i === 0 && r.key) sw(td, r.key, c); else td.textContent = c; }); } };

  // ---------------------------------------------------------------- the option and the market of chapters 01-03
  const K = 100, N = 21, DT = 1 / 252, SIG = 0.2;
  const bs = (S, tau, vol) => { if (tau <= 0) return { v: Math.max(S - K, 0), d: S > K ? 1 : 0, g: 0 };
    const sd = vol * Math.sqrt(tau), d1 = (Math.log(S / K) + 0.5 * sd * sd) / sd; return { v: S * ncdf(d1) - K * ncdf(d1 - sd), d: ncdf(d1), g: npdf(d1) / (S * sd) }; };
  const PREMIUM = bs(K, N * DT, SIG).v;
  const rng = (seed) => { let a = seed >>> 0; const u = () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
    return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u()); };
  const path = (z) => { const S = [K]; for (let t = 0; t < N; t++) S.push(S[t] * Math.exp(-0.5 * SIG * SIG * DT + SIG * Math.sqrt(DT) * z())); return S; };
  const deltas = (S) => S.slice(0, N).map((s, t) => bs(s, (N - t) * DT, SIG).d);
  // Eqs. (1)-(2) with r = 0: start with the premium and no shares, pay lam per dollar traded
  const run = (S, dl, mode, w, lam, keep) => {
    let q = 0, c = PREMIUM, cost = 0, tr = 0; const pos = keep ? [] : null;
    for (let t = 0; t < N; t++) {
      const d = dl[t], u = mode === "none" ? 0 : mode === "delta" ? d : Math.min(Math.max(q, Math.max(0, d - w)), Math.min(1, d + w)), dq = u - q;
      if (Math.abs(dq) > 1e-9) { tr++; const k = lam * Math.abs(dq) * S[t]; cost += k; c -= dq * S[t] + k; }
      q = u; if (keep) pos.push(q);
    }
    const k = lam * Math.abs(q) * S[N]; cost += k;
    return { pos, pnl: c + q * S[N] - k - Math.max(S[N] - K, 0), cost, tr };
  };
  const bandArea = (f, dl, w, upto = N) => { const top = [], bot = []; for (let t = 0; t < upto; t++) { const a = Math.min(1, dl[t] + w), b = Math.max(0, dl[t] - w); top.push([f.sx(t), f.sy(a)], [f.sx(t + 1), f.sy(a)]); bot.push([f.sx(t), f.sy(b)], [f.sx(t + 1), f.sy(b)]); }
    if (top.length) svg("path", { d: P([...top, ...bot.reverse()]) + "Z", fill: "var(--mpc)", "fill-opacity": 0.14 }, f.s); };
  const tradeDots = (f, pos, color) => pos.forEach((q, t) => { if (Math.abs(q - (t ? pos[t - 1] : 0)) > 1e-9) svg("circle", { cx: f.sx(t), cy: f.sy(q), r: 4, fill: color, stroke: "#fff", "stroke-width": 1.5 }, f.s); });

  // ---------------------------------------------------------------- hero: a band hedging a random month, live
  if ($("#live-plot")) {
    const W = 0.06, still = matchMedia("(prefers-reduced-motion: reduce)").matches;
    let seed = 11, S, dl, r, day = still ? N : 0;
    const fresh = () => { seed = (seed * 7919 + 13) % 1000003; S = path(rng(seed)); dl = deltas(S); r = run(S, dl, "band", W, 0.001, true); };
    fresh();
    const draw = () => {
      const lo = Math.min(...S, K), hi = Math.max(...S, K), pad = (hi - lo) * 0.12 + 0.3;
      const g = plot($("#live-spot"), { h: 130, x: [0, N], y: [lo - pad, hi + pad], xt: [0, 5, 10, 15, 21], yt: ticks(lo - pad, hi + pad, 3), yf: (v) => "$" + v, aria: "Animated month: the stock price, one day at a time." });
      svg("line", { x1: g.x0, x2: g.x1, y1: g.sy(K), y2: g.sy(K), class: "ref" }, g.s); svg("text", { x: g.x1, y: g.sy(K) - 5, "text-anchor": "end", class: "nt" }, g.s, "strike");
      svg("path", { d: P(S.slice(0, day + 1).map((v, t) => [g.sx(t), g.sy(v)])), class: "ln", stroke: "var(--ink)" }, g.s);
      svg("circle", { cx: g.sx(day), cy: g.sy(S[day]), r: 4, fill: "var(--ink)", stroke: "#fff", "stroke-width": 1.5 }, g.s);
      const f = plot($("#live-plot"), { h: 220, x: [0, N], y: [0, 1], xt: [0, 5, 10, 15, 21], yt: [0, 0.25, 0.5, 0.75, 1], xl: "Trading day", aria: "Animated month: delta moves daily; the shares held change only when delta leaves the band." });
      bandArea(f, dl, W, day);
      if (day) { svg("path", { d: stairs(dl.slice(0, day), f.sx, f.sy), class: "ln", stroke: "var(--delta)", "stroke-dasharray": "5 4", "stroke-width": 1.6 }, f.s);
        svg("path", { d: stairs(r.pos.slice(0, day), f.sx, f.sy), class: "ln", stroke: "var(--mpc)", "stroke-width": 2.6 }, f.s); tradeDots(f, r.pos.slice(0, day), "var(--mpc)"); }
      const trades = r.pos.slice(0, day).filter((q, t) => Math.abs(q - (t ? r.pos[t - 1] : 0)) > 1e-9).length;
      $("#live-day").textContent = `day ${day} of ${N}`; $("#live-count").textContent = `${trades} trades so far; daily hedging would have made ${day}.`;
    };
    live(draw);
    if (!still) { let hold = 0; setInterval(() => { if (document.hidden) return; if (day < N) day++; else if (++hold > 5) { hold = 0; day = 0; fresh(); } draw(); }, 420); }
  }

  // ---------------------------------------------------------------- 01 the bet
  if ($("#pay-plot")) {
    const input = $("#pay-s");
    const draw = () => {
      const S = +input.value, pay = Math.max(S - K, 0), pnl = PREMIUM - pay;
      $("#pay-s-out").textContent = money(S);
      const f = plot($("#pay-plot"), { h: 380, x: [80, 125], y: [-24, 6], xt: [80, 90, 100, 110, 120], yt: [-20, -15, -10, -5, 0, 5], xf: (v) => "$" + v, yf: (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + "$" + Math.abs(v), xl: "Stock price at expiry",
        aria: "Seller's profit and loss at expiry against the final stock price: flat at the premium below the strike, then falling one dollar per dollar." });
      const pts = [[80, PREMIUM], [K, PREMIUM], [125, PREMIUM - 25]].map(([x, y]) => [f.sx(x), f.sy(y)]);
      svg("path", { d: P([[f.sx(80), f.sy(0)], pts[0], pts[1], [f.sx(K + PREMIUM), f.sy(0)]]) + "Z", fill: "var(--good)", "fill-opacity": 0.14 }, f.s);
      svg("path", { d: P([[f.sx(K + PREMIUM), f.sy(0)], pts[2], [f.sx(125), f.sy(0)]]) + "Z", fill: "var(--nn)", "fill-opacity": 0.12 }, f.s);
      svg("line", { x1: f.x0, x2: f.x1, y1: f.sy(0), y2: f.sy(0), class: "ax" }, f.s);
      svg("line", { x1: f.sx(K), x2: f.sx(K), y1: f.y1, y2: f.y0, class: "ref" }, f.s);
      svg("text", { x: f.sx(K) - 8, y: f.y0 - 10, "text-anchor": "end", class: "nt" }, f.s, "strike $100");
      svg("text", { x: f.sx(90), y: f.sy(PREMIUM) - 10, "text-anchor": "middle", class: "nt", style: "fill: var(--good)" }, f.s, "we keep the premium");
      svg("text", { x: f.sx(117), y: f.sy(-6), "text-anchor": "middle", class: "nt", style: "fill: var(--nn)" }, f.s, "we lose $1 per $1");
      svg("path", { d: P(pts), class: "ln", stroke: "var(--ink)", "stroke-width": 2.5 }, f.s);
      svg("line", { x1: f.sx(S), x2: f.sx(S), y1: f.sy(0), y2: f.sy(pnl), class: "ref" }, f.s);
      svg("circle", { cx: f.sx(S), cy: f.sy(pnl), r: 7, fill: "var(--ink)", stroke: "#fff", "stroke-width": 2 }, f.s);
      $("#pay-pay").textContent = money(pay); $("#pay-prem").textContent = money(PREMIUM); $("#pay-pnl").textContent = signed(pnl); $("#pay-pnl").style.color = pnl > 0 ? "var(--good)" : pnl < 0 ? "var(--nn)" : "";
      $("#pay-text").textContent = pay === 0
        ? `The stock ends at ${money(S)}, at or below the strike. The promise expires worthless and we keep the whole ${money(PREMIUM)}. This is the best case.`
        : `The stock ends at ${money(S)}. We owe ${money(S)} − $100 = ${money(pay)} and we collected ${money(PREMIUM)}, so we end with ${signed(pnl)}. Every extra dollar in the stock costs us one more dollar.`;
    };
    input.addEventListener("input", draw); live(draw);
  }

  // ---------------------------------------------------------------- 02 the hedge
  if ($("#dl-value")) {
    const iS = $("#dl-s"), iT = $("#dl-t"), iV = $("#dl-v");
    const draw = () => {
      const S = +iS.value, days = +iT.value, vol = +iV.value / 100, tau = days * DT, o = bs(S, tau, vol);
      $("#dl-s-out").textContent = money(S); $("#dl-t-out").textContent = days + (days === 1 ? " day" : " days"); $("#dl-v-out").textContent = iV.value + "%";
      const xs = []; for (let x = 85; x <= 115.001; x += 0.5) xs.push(x);
      const xt = [85, 90, 95, 100, 105, 110, 115], xf = (v) => "$" + v;
      const f = plot($("#dl-value"), { h: 340, x: [85, 115], y: [0, 16], xt, yt: [0, 4, 8, 12, 16], xf, yf: xf, xl: "Stock price today", aria: "Value of the call against the stock price, with its tangent at the chosen price." });
      svg("path", { d: P([[85, 0], [K, 0], [115, 15]].map(([x, y]) => [f.sx(x), f.sy(y)])), class: "ln", stroke: "var(--mute)", "stroke-dasharray": "5 4", "stroke-width": 1.5 }, f.s);
      svg("path", { d: P(xs.map((x) => [f.sx(x), f.sy(Math.min(16, bs(x, tau, vol).v))])), class: "ln", stroke: "var(--ink)", "stroke-width": 2.5 }, f.s);
      const a = Math.max(85, S - 7), b = Math.min(115, S + 7);
      svg("path", { d: P([[f.sx(a), f.sy(o.v + o.d * (a - S))], [f.sx(b), f.sy(o.v + o.d * (b - S))]]), class: "ln", stroke: "var(--mpc)" }, f.s);
      svg("circle", { cx: f.sx(S), cy: f.sy(o.v), r: 7, fill: "var(--mpc)", stroke: "#fff", "stroke-width": 2 }, f.s);
      svg("text", { x: f.sx(S) - 12, y: f.sy(o.v) - 14, "text-anchor": "end", class: "nt", style: "fill: var(--mpc); font-weight: 600" }, f.s, "slope = " + o.d.toFixed(2));
      const g = plot($("#dl-delta"), { h: 340, x: [85, 115], y: [0, 1], xt, yt: [0, 0.25, 0.5, 0.75, 1], xf, xl: "Stock price today", aria: "Delta against the stock price: an S-shaped curve from 0 to 1 that sharpens as expiry approaches." });
      svg("line", { x1: g.sx(K), x2: g.sx(K), y1: g.y1, y2: g.y0, class: "ref" }, g.s);
      svg("path", { d: P(xs.map((x) => [g.sx(x), g.sy(bs(x, tau, vol).d)])), class: "ln", stroke: "var(--mpc)", "stroke-width": 2.5 }, g.s);
      svg("circle", { cx: g.sx(S), cy: g.sy(o.d), r: 7, fill: "var(--mpc)", stroke: "#fff", "stroke-width": 2 }, g.s);
      $("#dl-val").textContent = money(o.v); $("#dl-del").textContent = o.d.toFixed(2); $("#dl-gam").textContent = o.g.toFixed(3);
      const up = bs(S + 1, tau, vol);
      $("#dl-text").textContent = `If the stock rises $1, the promise costs us ${money(up.v - o.v)} more. Holding ${o.d.toFixed(2)} shares earns ${money(o.d)} on the same move, so the two nearly cancel. But then delta is ${up.d.toFixed(2)}, not ${o.d.toFixed(2)}: the target moved.`;
    };
    [iS, iT, iV].forEach((i) => i.addEventListener("input", draw)); live(draw);
  }

  // ---------------------------------------------------------------- 03 the friction: hedging lab
  if ($("#lab-pos")) {
    const M = 4000, WIDTHS = Array.from({ length: 16 }, (_, i) => i / 100);
    const z = rng(20261130), PATHS = Array.from({ length: M }, () => { const S = path(z); return { S, dl: deltas(S) }; });
    const cache = {};
    const mc = (bps) => cache[bps] || (cache[bps] = (() => { const lam = bps / 1e4;
      const stat = (mode, w) => { const pnl = new Float64Array(M); let cost = 0, tr = 0; PATHS.forEach((p, i) => { const r = run(p.S, p.dl, mode, w, lam); pnl[i] = r.pnl; cost += r.cost; tr += r.tr; }); return { pnl, cost: cost / M, tr: tr / M }; };
      return { band: WIDTHS.map((w) => stat("band", w)), none: stat("none", 0) }; })());
    const risk = (pnl, a) => { let mx = -Infinity; for (const x of pnl) if (-a * x > mx) mx = -a * x; let s = 0; for (const x of pnl) s += Math.exp(-a * x - mx); return (mx + Math.log(s / pnl.length)) / a; };
    const mean = (xs) => { let s = 0; for (const x of xs) s += x; return s / xs.length; };
    const st = { mode: "band", w: 0.05, bps: 10, a: 1, seed: 7 }, iW = $("#lab-w"), iA = $("#lab-a");
    const LBL = { none: "No hedge", delta: "Daily delta", band: "No-trade band" };
    const draw = () => {
      const lam = st.bps / 1e4, S = path(rng(st.seed)), dl = deltas(S);
      $("#lab-w-out").textContent = "±" + st.w.toFixed(2) + " shares"; $("#lab-a-out").textContent = st.a.toFixed(1); iW.disabled = st.mode !== "band";
      const lo = Math.min(...S, K), hi = Math.max(...S, K), pad = (hi - lo) * 0.12 + 0.3;
      const f = plot($("#lab-spot"), { h: 150, x: [0, N], y: [lo - pad, hi + pad], xt: [0, 5, 10, 15, 21], yt: ticks(lo - pad, hi + pad, 3), yf: (v) => "$" + v, aria: "One simulated price path over 21 trading days." });
      svg("line", { x1: f.x0, x2: f.x1, y1: f.sy(K), y2: f.sy(K), class: "ref" }, f.s);
      svg("path", { d: P(S.map((s, t) => [f.sx(t), f.sy(s)])), class: "ln", stroke: "var(--ink)" }, f.s);
      const me = run(S, dl, st.mode, st.w, lam, true);
      const g = plot($("#lab-pos"), { h: 240, x: [0, N], y: [0, 1], xt: [0, 5, 10, 15, 21], yt: [0, 0.25, 0.5, 0.75, 1], xl: "Trading day", aria: "Delta and the shares held on each day of the same path." });
      if (st.mode === "band") bandArea(g, dl, st.w);
      svg("path", { d: stairs(dl, g.sx, g.sy), class: "ln", stroke: "var(--delta)", "stroke-dasharray": "5 4", "stroke-width": 1.6 }, g.s);
      svg("path", { d: stairs(me.pos, g.sx, g.sy), class: "ln", stroke: "var(--mpc)", "stroke-width": 2.6 }, g.s); tradeDots(g, me.pos, "var(--mpc)");
      table($("#lab-table"), ["This month", "Trades", "Costs", "P&L"], ["none", "delta", "band"].map((mode) => { const r = mode === st.mode ? me : run(S, dl, mode, st.w, lam);
        return { hl: mode === st.mode, cells: [LBL[mode] + (mode === "band" ? " ±" + st.w.toFixed(2) : ""), String(r.tr), money(r.cost), signed(r.pnl)] }; }));
      // 4,000 months: risk against the band's width
      const R = mc(st.bps), risks = R.band.map((b) => risk(b.pnl, st.a)), best = risks.indexOf(Math.min(...risks)), wi = Math.round(st.w * 100);
      const rl = risks[best], rh = Math.min(Math.max(...risks), Math.max(risks[0], rl + 0.05) + (risks[0] - rl) * 0.6 + 0.01), rp = (rh - rl) * 0.15 + 1e-4;
      const k = plot($("#lab-risk"), { h: 250, x: [0, 0.15], y: [rl - 2.2 * rp, rh + rp], xt: [0, 0.05, 0.1, 0.15], yt: ticks(rl - 2.2 * rp, rh + rp, 4), xf: (v) => "±" + v.toFixed(2), yf: (v) => v.toFixed(2), xl: "Band half-width (shares around delta)", yl: "Entropic risk (lower is better)",
        aria: "Entropic risk against the band's half-width: a U-shaped curve whose minimum moves right as costs rise." });
      svg("rect", { x: k.x0, y: k.y1, width: k.x1 - k.x0, height: k.y0 - k.y1 }, svg("clipPath", { id: "lab-clip" }, k.s));
      svg("path", { d: P(WIDTHS.map((w, i) => [k.sx(w), k.sy(risks[i])])), class: "ln", stroke: "var(--ink)", "stroke-width": 2.5, "clip-path": "url(#lab-clip)" }, k.s);
      svg("text", { x: k.sx(0) + 8, y: Math.max(k.y1 + 14, k.sy(risks[0]) - 8), class: "nt" }, k.s, "±0 is daily delta");
      if (st.mode === "band") { svg("line", { x1: k.sx(st.w), x2: k.sx(st.w), y1: k.y1, y2: k.y0, class: "ref" }, k.s); svg("circle", { cx: k.sx(st.w), cy: Math.max(k.y1, k.sy(risks[wi])), r: 6, fill: "#fff", stroke: "var(--mpc)", "stroke-width": 2.5 }, k.s); }
      svg("circle", { cx: k.sx(WIDTHS[best]), cy: k.sy(risks[best]), r: 5, fill: "var(--good)", stroke: "#fff", "stroke-width": 1.5 }, k.s);
      svg("text", { x: k.sx(WIDTHS[best]), y: k.sy(risks[best]) + 20, "text-anchor": best < 2 ? "start" : "middle", class: "nt", style: "fill: var(--good); font-weight: 600" }, k.s, "best ±" + WIDTHS[best].toFixed(2));
      // 4,000 months: the P&L distribution of the chosen rule
      const cur = st.mode === "none" ? R.none : R.band[st.mode === "delta" ? 0 : wi], hx = st.mode === "none" ? [-16, 4] : [-3, 1.5], nb = 45, bins = new Array(nb).fill(0);
      for (const x of cur.pnl) bins[Math.max(0, Math.min(nb - 1, Math.floor((x - hx[0]) / (hx[1] - hx[0]) * nb)))]++;
      const top = Math.max(...bins) / M, mu = mean(cur.pnl), ce = -risk(cur.pnl, st.a);
      $("#lab-hist-ttl").innerHTML = `Final P&L of “${LBL[st.mode].toLowerCase()}” <span>· across the 4,000 months</span>`;
      const q = plot($("#lab-hist"), { h: 200, x: hx, y: [0, top * 1.3], xt: ticks(hx[0], hx[1], 5), xf: (v) => (v < 0 ? "−" : v > 0 ? "+" : "") + "$" + Math.abs(v), m: { l: 8, t: 8 }, aria: "Histogram of the final profit and loss, with its mean and its certainty equivalent." });
      const bw = (q.x1 - q.x0) / nb;
      bins.forEach((c, i) => { if (c) svg("rect", { x: q.x0 + i * bw + 0.5, width: bw - 1, y: q.sy(c / M), height: q.y0 - q.sy(c / M), fill: "var(--mpc)", "fill-opacity": 0.4 }, q.s); });
      const flag = (v, label, color, row, dash) => { const x = Math.max(q.x0, Math.min(q.x1, q.sx(v))), right = x > (q.x0 + q.x1) / 2;
        svg("line", { x1: x, x2: x, y1: q.y1 + row * 15, y2: q.y0, stroke: color, "stroke-width": 2, "stroke-dasharray": dash || "" }, q.s);
        svg("text", { x: x + (right ? -6 : 6), y: q.y1 + 10 + row * 15, "text-anchor": right ? "end" : "start", class: "nt", style: `fill: ${color}` }, q.s, label); };
      flag(mu, "average " + signed(mu), "var(--mute)", 0, "3 3"); flag(ce, "certainty equivalent " + signed(ce), "var(--nn)", 1);
      $("#lab-k-risk").textContent = num(-ce, 3); $("#lab-k-cost").textContent = money(cur.cost); $("#lab-k-tr").textContent = cur.tr.toFixed(1);
      const dd = R.band[0], bb = R.band[best];
      $("#lab-text").textContent = st.bps === 0
        ? "With no costs, trading is free, so the best band has zero width: follow delta exactly. Raise the cost and watch the minimum move to the right."
        : `At ${st.bps} bps, daily delta pays ${money(dd.cost)} per option in ${dd.tr.toFixed(0)} trades. The best constant band, ±${WIDTHS[best].toFixed(2)}, pays ${money(bb.cost)} in ${bb.tr.toFixed(0)} trades and lowers the risk from ${risks[0].toFixed(3)} to ${risks[best].toFixed(3)}. Any wider, and the unhedged swings cost more than the fees saved.`;
    };
    seg($("#lab-mode"), ["none", "delta", "band"].map((v) => ({ value: v, label: LBL[v] })), st.mode, (v) => { st.mode = v; draw(); });
    seg($("#lab-cost"), [0, 2, 5, 10, 20, 50].map((v) => ({ value: v, label: String(v) })), st.bps, (v) => { st.bps = v; draw(); });
    iW.addEventListener("input", () => { st.w = +iW.value; draw(); });
    iA.addEventListener("input", () => { st.a = +iA.value; draw(); });
    $("#lab-new").addEventListener("click", () => { st.seed = (st.seed * 7919 + 13) % 1000003; draw(); });
    live(draw);
  }

  // ---------------------------------------------------------------- 05 solver tabs
  const tabs = [...document.querySelectorAll("#solver-tabs button")], panels = [...document.querySelectorAll(".solver")];
  const pickSolver = (k) => { tabs.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.k === k))); panels.forEach((p) => { p.hidden = p.dataset.k !== k; }); };
  tabs.forEach((b) => b.addEventListener("click", () => pickSolver(b.dataset.k))); if (tabs.length) pickSolver("mpc");

  // a row-per-policy panel: dot, optional box, whiskers, reference line (all positions in % of the track)
  function rowsPanel(host, p) {
    const fig = h("div", { class: "bx" }, host); h("h4", {}, fig, p.title); if (p.hint) h("p", { class: "hint" }, fig, p.hint);
    const rows = h("div", { class: "bx-rows" }, fig);
    if (p.base != null) h("div", { class: "bx-base", style: `left: calc(118px + (100% - 118px) * ${p.base / 100})` }, rows);
    for (const r of p.rows) {
      const row = h("div", { class: "bx-row", title: `${r.name}: ${r.v}` }, rows); h("span", {}, row, r.name);
      const tr = h("div", { class: "bx-track", style: `--c: ${r.color}` }, row);
      h("i", { class: "w", style: `left:${r.wl}%; width:${r.ww}%` }, tr);
      if (r.bw > 0) h("i", { class: "b", style: `left:${r.bl}%; width:${r.bw}%` }, tr);
      h("i", { class: r.med ? "m" : "d" + (r.open ? " open" : "") + (r.dia ? " dia" : ""), style: `left:${r.dot}%` }, tr);
    }
    const tk = h("div", { class: "bx-ticks" }, fig); for (const t of p.ticks) h("span", { style: `left:${t.p}%` }, tk, t.l);
  }

  if (DATA) {
    const G = DATA.gbm, COSTS = G.costs, costOpts = COSTS.map((c) => ({ value: c, label: String(c) }));
    // headline numbers: share of daily delta's gap to the optimum that each method closes at 10 bps
    const closed = (c, m) => 1 - G.risk[c][m].gain / G.risk[c].delta.gain, pct = (v) => (v < 0 ? "−" : "") + Math.abs(Math.round(v * 100)) + "%";
    { const R = G.risk[10], gap = (m) => (m === "dp" ? 0 : -R[m].gain), top = Math.max(gap("delta"), gap("ww")) * 1.02, cents = (v) => (v * 100).toFixed(1) + "¢", host = $("#h-rows");
      const rows = [["delta", "Re-hedge every day", "the naive strategy", "nothing recovered"], ["ww", "Textbook formula", "Whalley–Wilmott, 1997", "slightly worse than naive"],
        ["mpc", "Planning (MPC)", "a market model, no training", `recovers ${pct(closed(10, "mpc"))} of the ${cents(gap("delta"))}`], ["learned", "Learning (deep hedging)", "a small neural network", `recovers ${pct(closed(10, "learned"))} of the ${cents(gap("delta"))}`],
        ["dp", "Best possible", "exact dynamic programming", "the yardstick"]];
      for (const [m, who, sub, note] of rows) { const row = h("div", { class: "hl-row", style: `--c: ${COLOR[m]}` }, host), w = h("div", { class: "who" }, row, who); h("small", {}, w, sub);
        h("i", { style: `width: ${(gap(m) / top * 100).toFixed(1)}%` }, h("div", { class: "bar" }, row)); const v = h("div", { class: "val" }, row, cents(gap(m))); h("small", {}, v, note); }
      $("#h-naive").textContent = cents(gap("delta")); $("#h-n").textContent = G.n_test.toLocaleString("en-US"); }

    // ---- Fig. 1: the no-trade bands
    { const st = { cost: 10, left: 10 }, on = new Set(["dp", "mpc", "learned", "ww"]), slider = $("#band-left");
      const draw = () => {
        $("#band-left-out").textContent = st.left + (st.left === 1 ? " day" : " days");
        const b = G.bands[st.cost], i = st.left - 1, lm = G.log_m, row = (k) => b[k][i];
        const f = plot($("#band-plot"), { h: 460, x: [-0.12, 0.12], y: [-0.16, 0.16], xt: [-0.12, -0.08, -0.04, 0, 0.04, 0.08, 0.12], yt: [-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15], xf: (v) => (v === 0 ? "0 (at the money)" : (v > 0 ? "+" : "−") + Math.abs(v).toFixed(2)), yf: (v) => (v > 0 ? "+" : v < 0 ? "−" : "") + Math.abs(v).toFixed(2),
          xl: "Log-moneyness ln(S/K): how far the stock is from the strike", yl: "Shares held − delta", aria: "No-trade bands of exact DP, MPC, the learned band and Whalley-Wilmott against log-moneyness." });
        svg("rect", { x: f.x0, y: f.y1, width: f.x1 - f.x0, height: f.y0 - f.y1 }, svg("clipPath", { id: "band-clip" }, f.s));
        const g = svg("g", { "clip-path": "url(#band-clip)" }, f.s), line = (ys, color, extra = {}) => svg("path", { d: P(lm.map((x, j) => [f.sx(x), f.sy(ys[j])])), class: "ln", stroke: color, ...extra }, g);
        svg("line", { x1: f.x0, x2: f.x1, y1: f.sy(0), y2: f.sy(0), class: "ax" }, g);
        if (on.has("dp")) svg("path", { d: P([...lm.map((x, j) => [f.sx(x), f.sy(row("dp_hi")[j])]), ...lm.map((x, j) => [f.sx(x), f.sy(row("dp_lo")[j])]).reverse()]) + "Z", fill: "var(--dp)", "fill-opacity": 0.1, stroke: "var(--dp)", "stroke-width": 1.2 }, g);
        if (on.has("ww")) { line(row("ww"), COLOR.ww, { "stroke-dasharray": "7 5" }); line(row("ww").map((v) => -v), COLOR.ww, { "stroke-dasharray": "7 5" }); }
        if (on.has("mpc")) { line(row("mpc_lo"), COLOR.mpc, { "stroke-width": 1.6 }); line(row("mpc_hi"), COLOR.mpc, { "stroke-width": 1.6 }); }
        if (on.has("learned")) { line(row("nn_lo"), COLOR.learned, { "stroke-width": 2.6 }); line(row("nn_hi"), COLOR.learned, { "stroke-width": 2.6 }); }
      };
      seg($("#band-cost"), costOpts, st.cost, (v) => { st.cost = v; draw(); });
      slider.addEventListener("input", () => { st.left = +slider.value; draw(); });
      chips($("#band-show"), ["dp", "mpc", "learned", "ww"], on, draw); live(draw); }

    // ---- Fig. 2: gap to the optimum at every cost, and the scoreboard
    { const st = { cost: 10 }, WHO = ["delta", "ww", "mpc", "learned"], OFF = { delta: -0.27, ww: -0.09, mpc: 0.09, learned: 0.27 }, FLOOR = 5e-4;
      legend($("#gap-legend"), [["dot", COLOR.delta, NAME.delta], ["dia", COLOR.ww, NAME.ww], ["dot", COLOR.mpc, NAME.mpc], ["dot", COLOR.learned, NAME.learned]]);
      const draw = () => {
        const f = plot($("#gap-plot"), { h: 420, x: [-0.5, COSTS.length - 0.5], y: [FLOOR, 0.2], ylog: true, xt: COSTS.map((_, i) => i), xf: (i) => COSTS[i] + " bps", yt: [0.001, 0.01, 0.1], yf: (v) => "$" + v, xl: "Trading cost",
          aria: "Extra entropic risk over the exact optimum at each trading cost, for daily delta, Whalley-Wilmott, MPC and the learned band." });
        const ci = COSTS.indexOf(st.cost); svg("rect", { x: f.sx(ci - 0.5), width: f.sx(ci + 0.5) - f.sx(ci - 0.5), y: f.y1, height: f.y0 - f.y1, fill: "var(--tint)" }, f.s);
        for (const m of WHO) { const pts = [];
          COSTS.forEach((c, i) => { const r = G.risk[c][m], gap = Math.max(FLOOR, -r.gain), lo = Math.max(FLOOR, -r.gain_hi), hi = Math.max(FLOOR, -r.gain_lo), x = f.sx(i + OFF[m]), y = f.sy(gap); pts.push([x, y]);
            svg("line", { x1: x, x2: x, y1: f.sy(lo), y2: f.sy(hi), stroke: COLOR[m], "stroke-width": 2 }, f.s);
            if (m === "ww") svg("rect", { x: x - 4.5, y: y - 4.5, width: 9, height: 9, transform: `rotate(45 ${x} ${y})`, fill: COLOR[m], stroke: "#fff", "stroke-width": 1.5 }, f.s);
            else svg("circle", { cx: x, cy: y, r: 5.5, fill: COLOR[m], stroke: "#fff", "stroke-width": 1.5 }, f.s); });
          svg("path", { d: P(pts), class: "ln", stroke: COLOR[m], "stroke-width": 1, "stroke-opacity": 0.35 }, f.s); }
        table($("#gap-table"), ["Policy", "Gap $", "Closed", "Trades", "Costs $"], ["delta", "ww", "dp", "mpc", "learned"].map((m) => { const r = G.risk[st.cost][m];
          return { key: m, hl: m === "dp", cells: [NAME[m], m === "dp" ? "0" : num(-r.gain, 4), m === "dp" ? "100%" : m === "delta" ? "0%" : st.cost === 0 ? "n/a" : pct(closed(st.cost, m)), r.trades.toFixed(1), num(r.cost, 3)] }; }));
      };
      seg($("#gap-cost"), costOpts, st.cost, (v) => { st.cost = v; draw(); }); live(draw); }

    // ---- replays: one month, every policy (model world and real stocks)
    function replay(ids, get, on) {
      const draw = () => {
        const d = get(), S = d.spot, n = d.delta.length, lo = Math.min(...S, K), hi = Math.max(...S, K), pad = (hi - lo) * 0.12 + 0.3, xt = [0, 5, 10, 15, n];
        const f = plot($(ids.spot), { h: 170, x: [0, n], y: [lo - pad, hi + pad], xt, yt: ticks(lo - pad, hi + pad, 3), yf: (v) => "$" + v, aria: "Stock price over the month." });
        svg("line", { x1: f.x0, x2: f.x1, y1: f.sy(K), y2: f.sy(K), class: "ref" }, f.s); svg("text", { x: f.x1, y: f.sy(K) - 5, "text-anchor": "end", class: "nt" }, f.s, "strike");
        svg("path", { d: P(S.map((s, t) => [f.sx(t), f.sy(s)])), class: "ln", stroke: "var(--ink)" }, f.s);
        const g = plot($(ids.pos), { h: 320, x: [0, n], y: [0, 1], xt, yt: [0, 0.25, 0.5, 0.75, 1], xl: "Trading day", aria: "Shares held by each policy on each day of the month." });
        if (d.band) { const top = [], bot = []; d.band.lo.forEach((lo, t) => { top.push([g.sx(t), g.sy(d.band.hi[t])], [g.sx(t + 1), g.sy(d.band.hi[t])]); bot.push([g.sx(t), g.sy(lo)], [g.sx(t + 1), g.sy(lo)]); });
          svg("path", { d: P(top.concat(bot.reverse())) + "Z", fill: d.band.color, "fill-opacity": 0.16, stroke: d.band.color, "stroke-opacity": 0.35, "stroke-width": 1 }, g.s); }
        svg("path", { d: stairs(d.delta, g.sx, g.sy), class: "ln", stroke: "var(--delta)", "stroke-dasharray": "5 4", "stroke-width": 1.6 }, g.s);
        for (const k of d.keys) if (on.has(k) && k !== "delta") svg("path", { d: stairs(d.traces[k].position, g.sx, g.sy), class: "ln", stroke: COLOR[k], "stroke-width": k === "dp" ? 3.4 : 2, "stroke-opacity": k === "dp" ? 0.35 : 1, "stroke-dasharray": k === "ww" ? "7 5" : "" }, g.s);
        table($(ids.table), ["Policy", "P&L", "Costs", "Trades"], d.keys.map((k) => ({ key: k, hl: false, cells: [NAME[k], num(d.traces[k].pnl, 2), num(d.traces[k].cost, 3), String(d.traces[k].trades)] })));
      };
      return draw;
    }
    { const st = { cost: 10, i: 1 }, on = new Set(["dp", "mpc", "learned"]), keys = ["delta", "ww", "dp", "mpc", "learned"];
      const draw = replay({ spot: "#rep-spot", pos: "#rep-pos", table: "#rep-table" }, () => ({ spot: G.examples[st.i].spot, delta: G.examples[st.i].delta, traces: G.traces[st.cost][st.i], keys }), on);
      seg($("#rep-path"), G.examples.map((e, i) => ({ value: i, label: e.name })), st.i, (v) => { st.i = v; draw(); });
      seg($("#rep-cost"), costOpts, st.cost, (v) => { st.cost = v; draw(); });
      chips($("#rep-show"), keys.slice(1), on, draw); live(draw); }
    { const st = { a: 0, e: 0, band: "dp" }, on = new Set(["dp", "mpc", "learned"]), sel = $("#real-ep"), RAW = { dp: "dp", learned: "deep_band", ww: "ww" };
      const get = () => { const e = DATA.real[st.a].replays[st.e], traces = {}, b = (e.bands || {})[RAW[st.band]]; for (const k in e.traces) traces[REAL[k]] = e.traces[k];
        return { spot: e.spot, delta: e.delta, traces, keys: Object.keys(traces), band: b && { lo: b.lo, hi: b.hi, color: COLOR[st.band] } }; };
      // the policies whose band is stored for this stock (MPC has none: it re-plans from its own position every day)
      const bandOpts = () => { const have = DATA.real[st.a].replays[0].bands || {}, ks = ["dp", "learned", "ww"].filter((k) => have[RAW[k]]); if (st.band !== "off" && !ks.includes(st.band)) st.band = ks[0] || "off";
        seg($("#real-band"), [{ value: "off", label: "None" }, ...ks.map((k) => ({ value: k, label: NAME[k] }))], st.band, (v) => { st.band = v; draw(); }); };
      const draw = replay({ spot: "#real-spot", pos: "#real-pos", table: "#real-table" }, get, on);
      const fill = () => { sel.replaceChildren(); DATA.real[st.a].replays.forEach((e, i) => h("option", { value: i }, sel, `${e.start} · ${e.kind === "worst" ? "a bad month for daily delta" : "a typical month"}`)); st.e = 0; };
      seg($("#real-asset"), DATA.real.map((r, i) => ({ value: i, label: r.ticker })), 0, (v) => { st.a = v; fill(); bandOpts(); draw(); });
      sel.addEventListener("change", () => { st.e = +sel.value; draw(); });
      fill(); bandOpts(); chips($("#real-show"), ["ww", "dp", "mpc", "learned"], on, draw); live(draw); }

    // ---- Fig. 4: gain over daily delta on four real stocks
    { const all = DATA.real.flatMap((r) => r.summary.filter((s) => s.label !== "delta_daily")), lo0 = Math.min(...all.map((s) => s.gain_lo)), hi0 = Math.max(...all.map((s) => s.gain_hi)), pad = (hi0 - lo0) * 0.05, lo = lo0 - pad, hi = hi0 + pad;
      const X = (v) => +((v - lo) / (hi - lo) * 100).toFixed(1), host = $("#forest");
      for (const r of DATA.real) rowsPanel(host, { title: r.ticker, hint: "options priced at " + r.pricing, base: X(0), ticks: ticks(lo, hi, 4).map((t) => ({ p: X(t), l: (t > 0 ? "+" : t < 0 ? "−" : "") + Math.abs(t).toFixed(1) })),
        rows: r.summary.filter((s) => s.label !== "delta_daily").map((s) => { const k = REAL[s.label]; return { name: NAME[k], color: COLOR[k], v: signed(s.gain, 3), dot: X(s.gain), wl: X(s.gain_lo), ww: X(s.gain_hi) - X(s.gain_lo), bw: 0, open: !(s.gain_lo > 0 || s.gain_hi < 0), dia: k === "garch" }; }) });
      legend($("#forest-legend"), [["dot", "var(--ink)", "Significant: interval excludes zero"], ["ring", "var(--ink)", "Not significant"], ["dia", COLOR.garch, "Trained on a GARCH simulator"]]); }

    // ---- Fig. 7: pathwise against score-function gradients
    { const E = DATA.gradients.errors, CV = DATA.gradients.curves, noises = [...new Set(E.map((e) => e.noise))], st = { noise: noises[0] }, GC = { pathwise: "var(--nn)", score: "var(--mlp)" };
      const draw = () => {
        const rows = E.filter((e) => e.noise === st.noise), bsz = [...new Set(rows.map((e) => e.batch))];
        const f = plot($("#grad-err"), { h: 340, x: [bsz[0] / 1.5, bsz[bsz.length - 1] * 1.5], y: [0.1, 150], xlog: true, ylog: true, xt: bsz, xf: (v) => v.toLocaleString("en-US"), yt: [0.1, 1, 10, 100], xl: "Episodes per gradient estimate", aria: "Relative gradient error against batch size for both estimators." });
        for (const est of ["score", "pathwise"]) { const r = rows.filter((e) => e.estimator === est), pts = r.map((e) => [f.sx(e.batch), f.sy(e.rel_error)]);
          svg("path", { d: P(pts), class: "ln", stroke: GC[est] }, f.s);
          r.forEach((e, i) => { svg("circle", { cx: pts[i][0], cy: pts[i][1], r: 5, fill: GC[est], stroke: "#fff", "stroke-width": 1.5 }, f.s); svg("text", { x: pts[i][0], y: pts[i][1] - 11, "text-anchor": "middle", class: "tk", style: "fill: var(--ink)" }, f.s, e.rel_error >= 10 ? e.rel_error.toFixed(0) : e.rel_error.toFixed(2)); }); }
        const at = (est) => rows.find((e) => e.estimator === est && e.batch === 1024).rel_error, ratio = at("score") / at("pathwise");
        $("#grad-ratio").textContent = ratio.toFixed(0) + "×"; $("#grad-ratio2").textContent = "≈" + (Math.round(ratio * ratio / 10) * 10) + "×";
        $("#grad-text").textContent = `With 1,024 episodes and ${st.noise} shares of exploration, the score-function gradient is ${ratio.toFixed(0)}× noisier. Noise falls with the square root of the batch, so matching the pathwise gradient takes about ${ratio.toFixed(0)}² ≈ ${(Math.round(ratio * ratio / 10) * 10)}× more episodes.`;
        const vals = CV.map((c) => c.val_risk), lo = Math.min(...vals), hi = Math.max(...vals), pad = (hi - lo) * 0.1, xm = Math.max(...CV.map((c) => c.episodes)) / 1e6;
        const g = plot($("#grad-curve"), { h: 340, x: [0, xm], y: [lo - pad, hi + pad], xt: ticks(0, xm, 4), yt: ticks(lo - pad, hi + pad, 4), yf: (v) => v.toFixed(3), xl: "Training episodes (millions)", aria: "Validation risk during training with each gradient estimator." });
        for (const est of ["score", "pathwise"]) svg("path", { d: P(CV.filter((c) => c.estimator === est).map((c) => [g.sx(c.episodes / 1e6), g.sy(c.val_risk)])), class: "ln", stroke: GC[est] }, g.s);
      };
      seg($("#grad-noise"), noises.map((v) => ({ value: v, label: String(v) })), st.noise, (v) => { st.noise = v; draw(); }); live(draw); }

    // ---- checks
    { const c = G.checks, host = $("#checks"), card = (title, html) => { const d = h("div", { class: "card" }, host); h("h4", {}, d, title); h("p", {}, d).innerHTML = html; }, n = (v, d = 4) => `<span class="num">${v.toFixed(d)}</span>`;
      card("A known result reproduced", `Kamal and Derman's formula [7] predicts a hedging error of ${n(c.kamal_derman.predicted, 2)} for daily delta without costs. Our backtester gives ${n(c.kamal_derman.observed, 2)}.`);
      card("The optimum converges", `Refining the DP grid changes its value less and less: ${c.dp_refinement.map((r) => n(r[2])).join(" → ")}.`);
      card("The optimum is what it claims", `Simulating the DP policy on the test months gives ${n(c.dp_mc.mc)} (95% interval ${n(c.dp_mc.lo)} to ${n(c.dp_mc.hi)}), which contains the value the DP computed, ${n(c.dp_mc.value)}.`);
      card("Training and testing agree", `The P&L used for training matches the backtester's to <span class="num">${c.parity.toExponential(0)}</span>, and its gradient matches finite differences.`); }
  }

  // ---- Fig. 5: every metric on every benchmark
  if (BENCH.length && $("#bx-panels")) {
    const ORDER = ["ce", "rsqp", "pnl", "mean_pnl", "std_pnl", "cvar", "mean_cost", "mean_trades"], host = $("#bx-panels"), name = (t) => t.replace(" ($)", "");
    const metrics = ORDER.map((k) => ({ value: k, label: name(BENCH[0].panels.find((p) => p.key === k).title) }));
    const tickers = BENCH.map((b) => ({ value: b.key, label: b.title.replace(" world", "") }));
    const st = { by: "metric", metric: "ce", ticker: BENCH[0].key };
    const panel = (p, title, hint) => rowsPanel(host, { title, hint, base: p.base, ticks: p.ticks,
      rows: p.rows.map((r) => { const k = REAL[r.s]; return { name: NAME[k], color: COLOR[k], v: r.v, dot: r.dot, wl: r.wl, ww: r.ww, bl: r.bl, bw: r.bw, med: r.med, open: !(r.sig || r.bw === 0), dia: k === "garch" }; }) });
    const show = () => { host.replaceChildren();
      if (st.by === "metric") for (const b of BENCH) { const p = b.panels.find((x) => x.key === st.metric); panel(p, b.title.replace(" world", ""), `${b.n.toLocaleString("en-US")} options · ${p.hint}`); }
      else { const b = BENCH.find((x) => x.key === st.ticker); for (const k of ORDER) { const p = b.panels.find((x) => x.key === k); panel(p, name(p.title), p.hint); } } };
    const pick = () => { $("#bx-lab").textContent = st.by === "metric" ? "Metric" : "Benchmark";
      seg($("#bx-metric"), st.by === "metric" ? metrics : tickers, st[st.by], (v) => { st[st.by] = v; show(); }); };
    seg($("#bx-by"), [{ value: "metric", label: "One metric" }, { value: "ticker", label: "One benchmark" }], st.by, (v) => { st.by = v; pick(); show(); });
    pick(); show();
  }

  // ---- equations and the chapter rail
  if (window.katex) {
    document.querySelectorAll(".tex[data-tex]").forEach((n) => { try { katex.render(n.dataset.tex, n, { displayMode: true, throwOnError: true }); } catch (e) { /* keep the text fallback */ } });
    document.querySelectorAll(".itex[data-tex]").forEach((n) => { try { katex.render(n.dataset.tex, n, { displayMode: false, throwOnError: true }); } catch (e) { /* keep the text fallback */ } });
  }
  const links = [...document.querySelectorAll(".chapters a")], byId = new Map(links.map((a) => [a.getAttribute("href").slice(1), a]));
  if ("IntersectionObserver" in window) {
    const io = new IntersectionObserver((es) => { for (const e of es) if (e.isIntersecting) { links.forEach((a) => a.classList.remove("on")); byId.get(e.target.id).classList.add("on"); } }, { rootMargin: "-30% 0px -60% 0px" });
    byId.forEach((_, id) => { const t = document.getElementById(id); if (t) io.observe(t); });
  }
})();
