"""Pack benchmarked_results/*_bench (comparison.csv, episodes.csv, example_episode.csv) into docs/bench.js,
the data behind the site's benchmark explorer.   uv run make_bench.py [results_dir] [out.js]"""
import csv, json, math, sys
from collections import defaultdict
root = sys.argv[1] if len(sys.argv) > 1 else "benchmarked_results"; out = sys.argv[2] if len(sys.argv) > 2 else "docs/bench.js"
BENCH = [("gbm","Black–Scholes world","GBM σ = 20% · priced at 20%"),("spy","SPY","2019–2025 · priced at VIX"),
         ("ko","KO","2019–2025 · priced at 21-day realized vol"),("jnj","JNJ","2019–2025 · priced at 21-day realized vol"),
         ("aapl","AAPL","2019–2025 · priced at 21-day realized vol"),("googl","GOOGL","2019–2025 · priced at 21-day realized vol"),
         ("wmt","WMT","2019–2025 · priced at 21-day realized vol"),("pep","PEP","2019–2025 · priced at 21-day realized vol")]
NAMES = {"delta_daily":"Daily delta","ww":"Whalley–Wilmott","dp":"Exact DP","mpc_band":"MPC band","deep_band":"Learned band",
         "deep_mlp":"Learned MLP","deep_band_garch":"Band · GARCH sim"}
FAM = {"delta_daily":"delta","ww":"ww","dp":"dp","mpc_band":"mpc","deep_band":"learned","deep_mlp":"learned","deep_band_garch":"learned"}
PANELS = [("mean_pnl","Mean P&L","higher is better",1),("std_pnl","Std of P&L","lower is better",-1),
          ("cvar","Worst-5% average (CVaR)","higher is better",1),("ce","Certainty equivalent","higher is better",1),
          ("rsqp","RSQP","lower is better",-1),("mean_cost","Trading cost","lower is better",-1),
          ("mean_trades","Trades per option","fewer = cheaper",0)]
def nice_ticks(lo, hi, n=4):
    span = hi - lo; raw = span / n; mag = 10 ** math.floor(math.log10(raw))
    step = min([s*mag for s in (1,2,2.5,5,10)], key=lambda s: abs(span/s - n))
    t = math.ceil(lo/step)*step; ticks=[]
    while t <= hi + 1e-12: ticks.append(round(t, 10)); t += step
    dec = max(0, -int(math.floor(math.log10(step))) + (1 if str(step).rstrip('0').endswith('5') and step<1 else 0))
    return ticks, dec
def fmt(v, dec): 
    s = f"{v:.{dec}f}"; return s.replace("-", "−") if v < 0 else s
def q(xs, p):
    xs = sorted(xs); k = (len(xs)-1)*p; f = math.floor(k); c = min(f+1, len(xs)-1); return xs[f] + (xs[c]-xs[f])*(k-f)
res = []
for key, title, sub in BENCH:
    d = f"{root}/{key}_bench"
    cfg = json.load(open(f"{d}/config.json"))
    rows = list(csv.DictReader(open(f"{d}/comparison.csv")))
    eps = defaultdict(list); prem=[]
    for r in csv.DictReader(open(f"{d}/episodes.csv")):
        eps[r["strategy"]].append(float(r["pnl"]))
        if r["strategy"]=="delta_daily": prem.append(float(r["premium"]))
    strats = [s for s in NAMES if s in eps]
    base = next(r["strategy"] for r in rows if r["metric"]=="mean_pnl" and float(r["diff"])==0 and r["strategy"]!="no_hedge" and float(r["ci_lo"])==0)
    panels = []
    # P&L distribution
    st = {s: [q(eps[s],p) for p in (0.05,0.25,0.5,0.75,0.95)] for s in strats}
    lo = min(v[0] for v in st.values()); hi = max(v[4] for v in st.values()); pad=(hi-lo)*0.06; lo-=pad; hi+=pad
    ticks, dec = nice_ticks(lo, hi); P = lambda v: round((v-lo)/(hi-lo)*100, 1)
    panels.append(dict(key="pnl", title="Final P&L across options", hint="box: middle 50% · whiskers: 5–95% · line: median",
        base=P(0) if lo<0<hi else None, ticks=[dict(p=P(t),l=fmt(t,dec)) for t in ticks if lo<=t<=hi],
        rows=[dict(s=s, n=NAMES[s], f=FAM[s], dot=P(st[s][2]), bl=P(st[s][1]), bw=round(P(st[s][3])-P(st[s][1]),1),
                   wl=P(st[s][0]), ww=round(P(st[s][4])-P(st[s][0]),1), v=fmt(st[s][2],2), med=1) for s in strats]))
    for m, t_, hint, sgn in PANELS:
        R = {r["strategy"]: r for r in rows if r["metric"]==m}
        vals = {}
        for s in strats:
            r = R[s]; v=float(r["value"]); b=v-float(r["diff"])
            vals[s]=(v, b+float(r["ci_lo"]), b+float(r["q25"]), b+float(r["q75"]), b+float(r["ci_hi"]))
        lo=min(min(x) for x in vals.values()); hi=max(max(x) for x in vals.values()); pad=(hi-lo)*0.08 or abs(hi)*0.1 or 1; lo-=pad; hi+=pad
        ticks, dec = nice_ticks(lo, hi); P = lambda v: round((v-lo)/(hi-lo)*100, 1)
        vb = vals[base][0]
        panels.append(dict(key=m, title=t_+(" ($)" if m not in ("mean_trades",) else ""), hint=hint, base=P(vb),
            ticks=[dict(p=P(t),l=fmt(t,dec)) for t in ticks if lo<=t<=hi],
            rows=[dict(s=s, n=NAMES[s], f=FAM[s], dot=P(x[0]), bl=P(x[2]), bw=round(P(x[3])-P(x[2]),1), wl=P(x[1]), ww=round(P(x[4])-P(x[1]),1),
                       v=fmt(x[0], 2 if m!="mean_trades" else 1), sig=int(s!=base and (x[1]>vb or x[4]<vb))) for s,x in vals.items()]))
    # example episode
    ex = defaultdict(list)
    for r in csv.DictReader(open(f"{d}/example_episode.csv")): ex[r["strategy"]].append(r)
    spot = [float(r["spot"]) for r in ex["delta_daily"]]
    n = len(spot)-1; smin, smax = min(spot+[100]), max(spot+[100])
    X = lambda i: round(4 + i*(312/n), 1)
    Ys = lambda v: round(8 + (smax - v)/(smax-smin)*64, 1)
    price = " ".join(f"{X(i)},{Ys(v)}" for i,v in enumerate(spot))
    Yp = lambda v: round(6 + (1-v)*58, 1)
    exs=[]
    for s in strats:
        rs = ex[s]; dl = " ".join(f"{X(i)},{Yp(float(r['delta']))}" for i,r in enumerate(rs))
        pts=[]; prev=None
        for i,r in enumerate(rs):
            p=float(r["position"])
            if prev is not None: pts.append(f"{X(i)},{Yp(prev)}")
            pts.append(f"{X(i)},{Yp(p)}"); prev=p
        trades = sum(1 for r in rs if abs(float(r["trade"]))>1e-9)
        exs.append(dict(s=s, n=NAMES[s], f=FAM[s], delta=dl, pos=" ".join(pts), pnl=fmt(float(rs[-1]["pnl"]),2), trades=trades))
    res.append(dict(key=key, title=title, sub=sub, n=len(eps["delta_daily"]), premium=fmt(sum(prem)/len(prem),2),
        cost=cfg.get("market",{}).get("cost_rate", None) if isinstance(cfg.get("market"),dict) else None,
        base=NAMES[base], strike=Ys(100), price=price, smin=fmt(smin,1), smax=fmt(smax,1), panels=panels, example=exs))
open(out, "w").write("window.BENCH = " + json.dumps(res, separators=(",", ":"), ensure_ascii=False) + ";\n")
print("ok", len(json.dumps(res)))
