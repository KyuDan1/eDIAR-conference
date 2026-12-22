import os
"""Tables of the additional experiments (engines, seeds, sensitivity, unseen LibriSpeech sessions, full-length sessions, streaming ablations)."""
import json, glob, os, numpy as np
R = os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"; T = R + "paper/tables/"; DS = ["voxconverse", "ami", "icsi", "libri"]
def jl(p): return json.load(open(R + p)) if os.path.exists(R + p) else None
def rows(pat): return sorted(sum([json.load(open(f)) for f in sorted(glob.glob(R + pat))], []), key=lambda r: r["i"])
f1 = lambda v: "--" if v is None else f"{v:.1f}"
DSORDER = ["voxconverse"] * 44 + ["ami"] * 16 + ["icsi"] * 15 + ["libri"] * 18         # order of the 93 cached sessions
def by_ds(rs, key="DER"):
    o = {}
    for r in rs: o.setdefault(r.get("ds") or DSORDER[r["i"]], []).append(r[key])
    return o
def boot(a, b, n=10000, seed=0):
    d = np.array([x - y for x, y in zip(a, b)]); rng = np.random.default_rng(seed); bs = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
# ---- engines
E_ = jl("results/exp_engines.json"); out = []
if E_:
    for e in E_:
        d = by_ds(e["rows"]); calls = sum(r["calls"] for r in e["rows"]); t = sum(r["engine_s"] for r in e["rows"])
        out.append(f"{e['name']} & {np.mean(d['voxconverse']):.2f} & {np.mean(d['libri']):.2f} & {np.mean(d['ami']):.2f} & {np.mean(d['icsi']):.2f} & {t / max(calls, 1) * 1000:.1f} \\\\")
    open(T + "engines.tex", "w").write("\n".join(out) + "\n")
# ---- seeds
S_ = jl("results/exp_seeds.json"); mac = []
if S_:
    for tag, sel in (("seeds3", lambda n: n.startswith("seed") and "restart" not in n), ("seeds1", lambda n: "1 restart" in n)):
        sub = [e for e in S_ if sel(e["name"])]
        for ds, nm in (("voxconverse", "Vox"), ("libri", "Libri")):
            v = [np.mean(by_ds(e["rows"])[ds]) for e in sub]; mac.append("\\newcommand{\\%s%sMean}{%.2f}\\newcommand{\\%s%sStd}{%.2f}" % (tag.replace("seeds3", "seedThree").replace("seeds1", "seedOne"), nm, np.mean(v), tag.replace("seeds3", "seedThree").replace("seeds1", "seedOne"), nm, np.std(v)))
# ---- sensitivity (held-out half would need the split: sessions alternate within each dataset)
SN = jl("results/exp_sens.json")
if SN:
    cnt = {}; spl = {}
    import pickle
    ds_order = ["voxconverse"] * 44 + ["ami"] * 16 + ["icsi"] * 15 + ["libri"] * 18
    seen = {}
    for i, ds in enumerate(ds_order): k = seen.get(ds, 0); seen[ds] = k + 1; spl[i] = "dev" if k % 2 == 0 else "held"
    lines = []
    for e in SN:
        if e["name"] == "default" or "=" in e["name"]:
            v = {ds: np.mean([r["DER"] for r in e["rows"] if ds_order[r["i"]] == ds]) for ds in DS}
            h = {ds: np.mean([r["DER"] for r in e["rows"] if ds_order[r["i"]] == ds and spl[r["i"]] == "held"]) for ds in DS}
            lines.append(f"{e['name'].replace('_', chr(92) + '_')} & " + " & ".join(f"{v[ds]:.2f}" for ds in DS) + " \\\\")
    open(T + "sens.tex", "w").write("\n".join(lines) + "\n")
open(T + "extra_numbers.tex", "w").write("\n".join(mac) + "\n")
# ---- unseen LibriSpeech sessions (60), per K with bootstrap over sessions
L = rows("results/stream_libri_ext_low.json"); SFx = rows("results/sortformer_libri_ext_*.json")
if L and SFx and len(L) == 60:
    Ks = [2, 4, 6, 8, 10, 12]; K_of = lambda r: int(r["id"].split("_K")[1].split("_")[0]); sysd = {"Streaming Sortformer 4spk": [r["stream"] for r in SFx], "Nemotron-3 head (8 slots)": [r["base"]["nem8"] for r in L],
         "Online Leader-Follower": [r["base"]["lf"] for r in L], "Ours, as first emitted": [r["prov"] for r in L], "Ours, after revision": [r["final"] for r in L]}
    ids_L = [K_of(r) for r in L]; ids_S = [K_of(r) for r in SFx]; lines = []; ours = [s["DER"] for s in sysd["Ours, after revision"]]
    for name, sc in sysd.items():
        ks = ids_S if name.startswith("Streaming Sort") else ids_L
        cells = [np.mean([s["DER"] for s, k in zip(sc, ks) if k == K]) for K in Ks]; allm = np.mean([s["DER"] for s in sc])
        pre = "\\rowcolor{oursrow}" if name.startswith("Ours") else ""
        lines.append(pre + name + " & " + " & ".join(f"{c:.1f}" for c in cells) + f" & {allm:.1f} \\\\")
    open(T + "libri_ext.tex", "w").write("\n".join(lines) + "\n")
    cmp_ = []
    for name in ("Streaming Sortformer 4spk", "Nemotron-3 head (8 slots)", "Online Leader-Follower"):
        other = [s["DER"] for s in sysd[name]]
        if name.startswith("Streaming Sort"):                       # different order: align by session id
            idx = {r["id"]: s["DER"] for r, s in zip(SFx, sysd[name])}; other = [idx[r["id"]] for r in L]
        m, lo, hi = boot(ours, other); cmp_.append(f"{name} & {m:+.1f} [{lo:+.1f}, {hi:+.1f}]{'$^\\ast$' if (lo > 0 or hi < 0) else ''} \\\\")
    open(T + "libri_ext_boot.tex", "w").write("\n".join(cmp_) + "\n")
    kk = [np.mean([r["final"]["pred_k"] for r, k in zip(L, ids_L) if k == K]) for K in Ks]
    open(T + "libri_ext_k.tex", "w").write(", ".join(f"{x:.1f}" for x in kk))
# ---- full-length sessions
FL = rows("results/stream_full_low.json"); SFF = rows("results/sortformer_full_*.json")
if FL and SFF and len(FL) == 75:
    lines = []; idx = {r["id"]: r for r in SFF}
    for name, get in (("Streaming Sortformer 4spk (1.04\\,s)", lambda r: idx[r["id"]]["stream"]), ("Nemotron-3 head, 8 slots", lambda r: r["base"]["nem8"]),                       ("Ours, as first emitted", lambda r: r["prov"]), ("Ours, after revision", lambda r: r["final"])):
        cells = []
        for ds in DS[:3]:
            v = [get(r)["DER"] for r in FL if r["ds"] == ds]; s = [get(r)["SCA"] for r in FL if r["ds"] == ds]; cells += [f"{np.mean(v):.1f}", f"{np.mean(s):.1f}"]
        pre = "\\rowcolor{oursrow}" if name.startswith("Ours") else ""
        lines.append(pre + name + " & " + " & ".join(cells) + " \\\\")
    open(T + "full.tex", "w").write("\n".join(lines) + "\n")
    # appendix version with the online clustering baseline
    lines2 = []
    for name, get in (("Streaming Sortformer 4spk (1.04\\,s)", lambda r: idx[r["id"]]["stream"]), ("Nemotron-3 head, 8 slots", lambda r: r["base"]["nem8"]), ("Online Leader-Follower", lambda r: r["base"]["lf"]),
                      ("Ours, after revision", lambda r: r["final"])):
        cells = []
        for ds in DS[:3]:
            v = [get(r)["DER"] for r in FL if r["ds"] == ds]; s_ = [get(r)["SCA"] for r in FL if r["ds"] == ds]; cells += [f"{np.mean(v):.1f}", f"{np.mean(s_):.1f}"]
        lines2.append(("\\rowcolor{oursrow}" if name.startswith("Ours") else "") + name + " & " + " & ".join(cells) + " \\\\")
    open(T + "full_all.tex", "w").write("\n".join(lines2) + "\n")
    dur = {ds: np.mean([r["dur"] for r in FL if r["ds"] == ds]) / 60 for ds in DS[:3]}
    open(T + "full_dur.tex", "w").write(" & ".join(f"{dur[d]:.0f}" for d in DS[:3]))
# ---- streaming ablations (93-session benchmark)
AB = [("Default (window 90\\,s, revision 10\\,s, centred correction)", "results/streaming_bench_low_latency.json"), ("window 30\\,s", "results/stream_abl_win30.json"), ("window 60\\,s", "results/stream_abl_win60.json"),
      ("window 180\\,s", "results/stream_abl_win180.json"), ("revision horizon 3\\,s", "results/stream_abl_hor3.json"), ("revision horizon 30\\,s", "results/stream_abl_hor30.json"), ("causal embeddings only", "results/stream_abl_causal.json")]
lines = []
for name, p in AB:
    rs = jl(p)
    if not rs or len(rs) < 93: continue
    cells = [f"{np.mean([r['final']['DER'] for r in rs if r['ds'] == ds]):.1f}" for ds in DS]; lines.append(name + " & " + " & ".join(cells) + " \\\\")
if lines: open(T + "stream_abl.tex", "w").write("\n".join(lines) + "\n")
print("extra tables:", sorted(f for f in os.listdir(T) if f in ("engines.tex", "sens.tex", "libri_ext.tex", "libri_ext_boot.tex", "full.tex", "stream_abl.tex", "extra_numbers.tex")))


# ---- hyper-parameter sensitivity: leader-follower birth threshold vs our split threshold
HP = jl("results/exp_hp.json")
if HP:
    lines = []
    for kind, lab in (("lf", "Leader--follower, birth threshold"), ("ours_split", "Ours, split threshold")):
        for e in [x for x in HP if x["kind"] == kind]:
            d = by_ds(e["rows"]); lines.append(f"{lab} {e['v']:.2f} & " + " & ".join(f"{np.mean(d[ds]):.1f}" for ds in DS[:3] + ["libri"]) + " \\\\")
        if kind == "lf": lines.append("\\midrule")
    open(T + "hp.tex", "w").write("\n".join(lines) + "\n")

# ---- overlap-only DER
OV = jl("results/exp_overlap.json")
if OV:
    lines = []
    for ds, nm in zip(DS, ("VoxConverse", "AMI", "ICSI", "LibriSpeech-OpenSpk")):
        RR = [r for r in OV if r["ds"] == ds]; tot = sum(r["ref_total"] for r in RR); ov = sum(r["ref_overlap"] for r in RR); cells = []
        for k in ("head8", "lf", "ours"):
            S = [r[k] for r in RR if k in r]; t = sum(s["total"] for s in S)
            cells += [f"{100 * sum(s['confusion'] + s['missed detection'] + s['false alarm'] for s in S) / t:.1f}", f"{100 * sum(s['missed detection'] for s in S) / t:.1f}"]
        lines.append(f"{nm} & {100 * ov / tot:.1f} & " + " & ".join(cells) + " \\\\")
    open(T + "overlap.tex", "w").write("\n".join(lines) + "\n")

# ---- engine swap inside the streaming system
SE = [("e-means (default)", "results/streaming_bench_low_latency.json"), ("Lloyd $k$-means, 25 iterations", "results/stream_engine_lloyd.json"), ("Lloyd $k$-means, 5 iterations", "results/stream_engine_lloyd5.json"), ("mini-batch $k$-means", "results/stream_engine_minibatch.json")]
lines = []
for name, p in SE:
    rs = jl(p)
    if not rs or len(rs) < 93: continue
    cells = [f"{np.mean([r['final']['DER'] for r in rs if r['ds'] == ds]):.1f}" for ds in DS]
    lines.append(name + " & " + " & ".join(cells) + f" & {np.mean([r['proc_ms_mean'] for r in rs]):.0f} \\\\")
if lines: open(T + "engines_stream.tex", "w").write("\n".join(lines) + "\n")

# ---- different slot head: Streaming Sortformer (4 slots) vs Nemotron-3 (8 slots), same embeddings
HS = (jl("results/exp_sortformer_head.json") or []) + (jl("results/exp_nemotron_same_inputs.json") or [])
if HS:
    nm = {"sf_head": "Streaming Sortformer head (4 slots)", "sf_lf": "\\quad + leader--follower", "sf_ours": "\\quad + our clustering", "nem_head": "Nemotron-3 head (8 slots)", "nem_ours": "\\quad + our clustering"}
    lines = []
    for k in ("sf_head", "sf_ours", "nem_head", "nem_ours"):
        e = [x for x in HS if x["kind"] == k]
        if not e: continue
        d = by_ds(e[0]["rows"]); pre = "\\rowcolor{oursrow}" if k.endswith("ours") else ""
        lines.append(pre + nm[k] + " & " + " & ".join(f"{np.mean(d[ds]):.1f}" for ds in DS[:3] + ["libri"]) + " \\\\")
        if k == "sf_ours": lines.append("\\midrule")
    open(T + "headswap.tex", "w").write("\n".join(lines) + "\n")
# ---- engine budget (DER vs passes), loss gap per pass, and scaling
B = jl("results/exp_budget.json")
if B:
    def der(e, ds): return np.mean(by_ds(e["rows"])[ds])
    lines = []
    for grp, pre in (("e-means", "e-means"), ("Lloyd", "Lloyd"), ("mini-batch", "mini-batch")):
        for e in [x for x in B if x["name"].startswith(pre)]:
            n = e["name"]; passes = n.split()[1]; calls = sum(r["calls"] for r in e["rows"]); t = sum(r["engine_s"] for r in e["rows"])
            lines.append(f"{grp} & {passes} & {der(e, 'voxconverse'):.2f} & {der(e, 'libri'):.2f} \\\\")
    open(T + "budget.tex", "w").write("\n".join(lines) + "\n")
LS = jl("results/exp_engine_loss.json")
if LS:
    lines = []
    for p_ in ("1", "2", "3", "5"):
        e = LS["res"][f"e-means {p_} ep"]; l = LS["res"][f"Lloyd {p_} it"]
        lines.append(f"{p_} & {e['gap_mean']:.1f} & {l['gap_mean']:.1f} & {e['ms']:.1f} & {l['ms']:.1f} \\\\")
    for p_ in ("10", "25"): l = LS["res"][f"Lloyd {p_} it"]; lines.append(f"{p_} & -- & {l['gap_mean']:.1f} & -- & {l['ms']:.1f} \\\\")
    open(T + "lossgap.tex", "w").write("\n".join(lines) + "\n")
    open(T + "lossgap_n.tex", "w").write(f"{LS['n_inputs']} & {LS['median_n']}")
SC = jl("results/exp_engine_scale.json")
if SC:
    lines = []
    for n in sorted({r["n"] for r in SC}):
        for k in (16, 128):
            g = {r["method"]: r for r in SC if r["n"] == n and r["k"] == k}
            lines.append(f"{n:,} & {k} & {g['Lloyd 5 it']['sec']:.2f} / {g['Lloyd 5 it']['gap_pct']:+.1f} & {g['Lloyd 25 it']['sec']:.2f} & {g['e-means 1 ep']['sec']:.2f} / {g['e-means 1 ep']['gap_pct']:+.1f} & {g['e-means 5 ep']['sec']:.2f} / {g['e-means 5 ep']['gap_pct']:+.1f} \\\\".replace(",", "{,}"))
    open(T + "scale.tex", "w").write("\n".join(lines) + "\n")
# ---- unified streaming ablation (7 variants incl. default)
print("budget/lossgap/scale tables written")

# ---- complete tabulars (a bare \\input of rows inside a tabular breaks booktabs' \\noalign)
def tab(spec, head, body_file, out):
    body = open(T + body_file).read().rstrip("\n"); lines = ["\\begin{tabular}{%s}" % spec, "\\toprule", head + " \\\\", "\\midrule", body, "\\bottomrule", "\\end{tabular}"]
    open(T + out, "w").write("\n".join(lines) + "\n")
for spec, head, f, o in [("lccccc", "Clustering engine inside the splitting step & Vox & Libri & AMI & ICSI & ms / call", "engines.tex", "tab_engines.tex"),
                         ("lccccccc", "DER (\\%) on 60 unseen sessions & $K{=}2$ & 4 & 6 & 8 & 10 & 12 & all", "libri_ext.tex", "tab_ext.tex"),
                         ("lc", "Ours (after revision) $-$ competitor & $\\Delta$DER [95\\,\\% CI]", "libri_ext_boot.tex", "tab_extboot.tex"),
                         ("llcc", "Engine & Passes & Vox & Libri", "budget.tex", "tab_budget.tex"),
                         ("lcccc", "Passes & e-means gap & Lloyd gap & e-means ms & Lloyd ms", "lossgap.tex", "tab_gap.tex"),
                         ("rrccccc", "$n$ & $k$ & Lloyd 5 it (s / gap \\%) & Lloyd 25 it (s) & e-means 1 ep & e-means 5 ep", "scale.tex", "tab_scale.tex"),
                         ("lcccccc", " & \\multicolumn{2}{c}{VoxConverse} & \\multicolumn{2}{c}{AMI} & \\multicolumn{2}{c}{ICSI} \\\\\nFull-length, streaming (1.04\\,s) & DER & SCA & DER & SCA & DER & SCA", "full.tex", "tab_full.tex"),
                         ("lcccc", "Variant (DER after revision, \\%) & Vox & AMI & ICSI & Libri", "stream_abl.tex", "tab_sabl.tex"),
                         ("lcccccc", " & \\multicolumn{2}{c}{VoxConverse, 8\\,min} & \\multicolumn{2}{c}{AMI, 34\\,min} & \\multicolumn{2}{c}{ICSI, 61\\,min} \\\\\nFull-length, streaming (1.04\\,s) & DER & SCA & DER & SCA & DER & SCA", "full_all.tex", "tab_full_all.tex"),
                         ("lcccc", "Setting & Vox & AMI & ICSI & Libri", "sens.tex", "tab_sens.tex"),
                         ("lcccccccc", " & & \\multicolumn{2}{c}{Nemotron-3 head} & \\multicolumn{2}{c}{Leader--follower} & \\multicolumn{2}{c}{Ours} \\\\\nCorpus & overlap (\\% of speech) & DER & miss & DER & miss & DER & miss", "overlap.tex", "tab_overlap.tex"),
                         ("lccccc", "Engine in the streaming system & Vox & AMI & ICSI & Libri & ms / update", "engines_stream.tex", "tab_engines_stream.tex"),
                         ("lcccc", "Slot head and clustering & Vox & AMI & ICSI & Libri", "headswap.tex", "tab_headswap.tex"),
                         ("lcccc", "Setting & Vox & AMI & ICSI & Libri", "hp.tex", "tab_hp.tex")]:
    if os.path.exists(T + f): tab(spec, head, f, o)
print("extra tabulars written")
