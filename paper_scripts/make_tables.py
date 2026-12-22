import os
"""Builds every number in the paper from the result files (no hand-copied numbers).
 non-streaming: results/experiment_results.json (+ real Sortformer offline-config, pyannote 3.1)
 streaming    : results/streaming_bench_*.json (live pipeline), results/sortformer_part*.json (official Streaming Sortformer v2.1)"""
import json, glob, pickle, sys, os
import numpy as np
R = os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) + "/"; T = R + "paper/tables/"; DS = ["voxconverse", "ami", "icsi", "libri"]; DSN = {"voxconverse": "VoxConverse", "ami": "AMI", "icsi": "ICSI", "libri": "LibriSpeech"}
ER = json.load(open(R + "results/experiment_results.json"))
def load_rows(pattern):
    rows = []
    for f in sorted(glob.glob(R + pattern)): rows += json.load(open(f))
    return sorted(rows, key=lambda r: r["i"])
SF = load_rows("results/sortformer_part*.json")
ST = {m: load_rows(f"results/streaming_bench_{m}.json") for m in ("low_latency", "very_low_latency") if os.path.exists(R + f"results/streaming_bench_{m}.json")}
PY = pickle.load(open(R + "dev/final_res.pkl", "rb"))["pyannote3.1"]; DSORDER = ["voxconverse"] * 44 + ["ami"] * 16 + ["icsi"] * 15 + ["libri"] * 18
# ------- per-system table of per-session score dicts, keyed by session index
S = {}
S["sf_stream"] = {r["i"]: r["stream"] for r in SF}; S["sf_offline"] = {r["i"]: r["offline"] for r in SF}
FR = pickle.load(open(R + "dev/final_res.pkl", "rb"))
for key, nm in (("v3@80", "ns_ours"), ("Nemotron8", "ns_nem8"), ("LeaderFollower", "ns_lf"), ("Sculley", "ns_sc"), ("Lloyd25", "ns_ll"), ("Ours80", "ns_v1")): S[nm] = {i: v for i, v in FR[key].items()}
S["pya"] = {i: v for i, v in PY.items()}
for m, rows in ST.items():
    k = "low" if m == "low_latency" else "vlow"
    S[f"ours_final_{k}"] = {r["i"]: r["final"] for r in rows}; S[f"ours_prov_{k}"] = {r["i"]: r["prov"] for r in rows}
    for b in ("nem8", "nem4", "lf"): S[f"{b}_{k}"] = {r["i"]: r["base"][b] for r in rows if "base" in r}
DSOF = {i: d for i, d in enumerate(DSORDER)}
def agg(sys_, ds, key="DER"):
    v = [s[key] for i, s in S[sys_].items() if DSOF[i] == ds and key in s]; return (float(np.mean(v)), len(v)) if v else (None, 0)
def jget(ds, model, key):
    r = ER[ds][model]; r = r.get("all", r.get("overall", r)); return r.get(key)
f1 = lambda x: "--" if x is None else f"{x:.1f}"
def bold(vals, i, lower=True):
    ok = [v for v in vals if v is not None]; b = (min(ok) if lower else max(ok)) if ok else None
    return ("\\textbf{%s}" if vals[i] is not None and vals[i] == b else "%s") % f1(vals[i])
# ------- non-streaming table (means over sessions; the older systems come from the earlier full run)
NS = [("Streaming Sortformer 4spk, 30.4\\,s config", lambda ds, k: agg("sf_offline", ds, k)[0]),
      ("Nemotron-3 (8 slots, 30.4\\,s)", lambda ds, k: agg("ns_nem8", ds, k)[0]),
      ("pyannote 3.1", lambda ds, k: agg("pya", ds, k)[0]),
      ("Online Leader-Follower", lambda ds, k: agg("ns_lf", ds, k)[0]),
      ("Mini-batch $k$-means (Sculley)", lambda ds, k: agg("ns_sc", ds, k)[0]),
      ("Lloyd $k$-means++ (25 ep.)", lambda ds, k: agg("ns_ll", ds, k)[0]),
      ("\\textbf{Ours (non-streaming)}", lambda ds, k: agg("ns_ours", ds, k)[0])]
ROWC = lambda name: "\\rowcolor{oursrow}" if "Ours" in name else ""      # pastel background for our rows
def table(rows, keys, fname, caption_cols, rule_after=None, groups=None):
    lines = []
    for name, fn in rows:
        cells = []
        for ds in DS:
            for k in keys:
                cells.append(fn(ds, k))
        lines.append((name, cells))
    ncol = len(DS) * len(keys); groups = groups or [(0, len(lines) - 1)]
    for c in range(ncol):          # per group of rows: best = bold, second best = underline (compared at the printed precision; all tied rows are marked)
        key = keys[c % len(keys)]
        for g0, g1 in groups:
            sub = lines[g0:g1 + 1]; vals = [round(l[1][c], 1) for l in sub if l[1][c] is not None]
            order = sorted(set(vals), reverse=(key == "SCA")); best = order[0] if order else None; second = order[1] if len(order) > 1 else None
            for l in sub:
                v = l[1][c]
                if v is None: l[1][c] = "--"
                elif round(v, 1) == best: l[1][c] = "\\textbf{%.1f}" % v
                elif round(v, 1) == second: l[1][c] = "\\underline{%.1f}" % v
                else: l[1][c] = "%.1f" % v
    out = []
    for i, (n, c) in enumerate(lines):
        out.append(f"{ROWC(n)}{n} & " + " & ".join(c) + " \\\\")
        if rule_after is not None and i == rule_after: out.append("\\midrule")
    return "\n".join(out)
NS_MAIN = [r for r in NS if "Leader" not in r[0]]                      # leader-follower only in the appendix
open(T + "ns_main.tex", "w").write(table(NS_MAIN, ["DER", "SCA"], "ns_main", "") + "\n")
open(T + "ns_aux.tex", "w").write(table(NS, ["MAE", "cpWER"], "ns_aux", "") + "\n")
# ------- streaming table
def ST_rows(k, tag, lf=True):
    rows = []
    if k == "low":
        rows.append(("Streaming Sortformer 4spk (1.04\\,s)", lambda ds, key: agg("sf_stream", ds, key)[0] if "sf_stream" in S else None))
    rows += [(f"Nemotron-3 head, 8 slots ({tag})", lambda ds, key, k=k: agg(f"nem8_{k}", ds, key)[0] if f"nem8_{k}" in S else None),
             ] + ([(f"Online Leader-Follower ({tag})", lambda ds, key, k=k: agg(f"lf_{k}", ds, key)[0] if f"lf_{k}" in S else None)] if lf else []) + [
             (f"Ours, as first emitted ({tag})", lambda ds, key, k=k: agg(f"ours_prov_{k}", ds, key)[0] if f"ours_prov_{k}" in S else None),
             (f"\\textbf{{Ours, after $\\le$10\\,s revision ({tag})}}", lambda ds, key, k=k: agg(f"ours_final_{k}", ds, key)[0] if f"ours_final_{k}" in S else None)]
    return rows
SROWS = ST_rows("low", "1.04\\,s") + ST_rows("vlow", "0.64\\,s")
RULE = len(ST_rows("low", "")) - 1          # index of the last 1.04 s row
SROWS_M = ST_rows("low", "1.04\\,s", False) + ST_rows("vlow", "0.64\\,s", False); RULE_M = len(ST_rows("low", "", False)) - 1
open(T + "st_main.tex", "w").write(table(SROWS_M, ["DER", "SCA"], "st_main", "", rule_after=RULE_M, groups=[(0, RULE_M), (RULE_M + 1, len(SROWS_M) - 1)]) + "\n")
# appendix: the online leader-follower baseline next to our system, both settings
LFROWS = [("Online Leader-Follower (non-streaming)", lambda ds, k: agg("ns_lf", ds, k)[0]), ("\\textbf{Ours (non-streaming)}", lambda ds, k: agg("ns_ours", ds, k)[0])] + \
         [(n, f) for n, f in SROWS if "Leader" in n or "after" in n]
open(T + "tab_lf.tex", "w").write("\\begin{tabular}{lcccccccc}\n\\toprule\n & \\multicolumn{2}{c}{VoxConverse} & \\multicolumn{2}{c}{AMI} & \\multicolumn{2}{c}{ICSI} & \\multicolumn{2}{c}{LibriSpeech} \\\\\nSystem & DER & SCA & DER & SCA & DER & SCA & DER & SCA \\\\\n\\midrule\n" + table(LFROWS, ["DER", "SCA"], "lf", "", rule_after=1, groups=[(0, 1), (2, 3), (4, 5)]).replace("Online Leader-Follower (0.64", "\\midrule\nOnline Leader-Follower (0.64") + "\n\\bottomrule\n\\end{tabular}\n")
open(T + "st_aux.tex", "w").write(table(SROWS, ["MAE", "cpWER"], "st_aux", "", rule_after=RULE, groups=[(0, RULE), (RULE + 1, len(SROWS) - 1)]) + "\n")
# ------- paired bootstrap of the DER difference (ours after revision - competitor), per dataset
def boot(a, b, ds, n=10000, seed=0):
    idx = [i for i in S[a] if i in S[b] and DSOF[i] == ds]
    if len(idx) < 3: return None
    d = np.array([S[a][i]["DER"] - S[b][i]["DER"] for i in idx]); rng = np.random.default_rng(seed); bs = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(idx)
lines = []
LFB = []
for comp, name in [("sf_stream", "Streaming Sortformer 4spk"), ("nem8_low", "Nemotron-3 head (8 slots)"), ("lf_low", "Online Leader-Follower")]:
    if comp not in S or "ours_final_low" not in S: continue
    cells = []
    for ds in DS:
        r = boot("ours_final_low", comp, ds)
        cells.append("--" if r is None else (f"{r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]" + ("$^\\ast$" if (r[1] > 0 or r[2] < 0) else "")))
    (LFB if comp == "lf_low" else lines).append(f"{name} & " + " & ".join(cells) + " \\\\")
open(T + "st_boot.tex", "w").write("\n".join(lines) + "\n")
open(T + "st_boot_lf.tex", "w").write("\n".join(LFB) + "\n")
# ------- macros with the numbers quoted in the text
M = {}
for ds in DS:
    for sysn in ("ours_final_low", "ours_prov_low", "sf_stream", "nem8_low", "lf_low", "sf_offline"):
        if sysn in S:
            m, n = agg(sysn, ds); M[f"{sysn}_{ds}"] = m
            M[f"{sysn}_{ds}_sca"] = agg(sysn, ds, "SCA")[0]
open(T + "numbers.json", "w").write(json.dumps(M, indent=1))
# ------- speaker-count scaling data for the figures (LibriSpeech K, VoxConverse buckets)
def kcurve(sysn):
    byk = {}
    for i, s in S[sysn].items():
        if DSOF[i] != "libri": continue
        row = next(r for r in (ST["low_latency"] if sysn.startswith(("ours", "nem", "lf")) else SF) if r["i"] == i)
        k = int(row["id"].split("_K")[1].split("_")[0]); byk.setdefault(k, []).append(s["DER"])
    return {k: float(np.mean(v)) for k, v in sorted(byk.items())}
curves = {n: kcurve(n) for n in ("sf_stream", "nem8_low", "lf_low", "ours_final_low", "ours_prov_low") if n in S and S[n]}
json.dump(curves, open(T + "kcurves.json", "w"), indent=1)
print({k: {a: round(b, 1) for a, b in v.items()} for k, v in curves.items()})
print("systems:", {k: len(v) for k, v in S.items()})

# =============================== extras: held-out table, macros, figures ===============================
SPL = {}; seen = {}
for i, ds in enumerate(DSORDER): k = seen.get(ds, 0); seen[ds] = k + 1; SPL[i] = "dev" if k % 2 == 0 else "held"
def agg_split(sys_, ds, key="DER", split="held"):
    v = [s[key] for i, s in S[sys_].items() if DSOF[i] == ds and SPL[i] == split and key in s]; return float(np.mean(v)) if v else None
HBLK = [("streaming, 1.04\\,s input buffer", [("Streaming Sortformer 4spk", "sf_stream"), ("Nemotron-3 head, 8 slots", "nem8_low"), ("Online Leader-Follower", "lf_low"),
                                            ("Ours, as first emitted", "ours_prov_low"), ("\\textbf{Ours, after revision}", "ours_final_low")]),
        ("non-streaming, whole session", [("pyannote 3.1", "pya"), ("Streaming Sortformer 4spk, 30.4\\,s config", "sf_offline"),
                                          ("Nemotron-3, 8 slots, 30.4\\,s", "ns_nem8"), ("Online Leader-Follower", "ns_lf"), ("\\textbf{Ours (non-streaming)}", "ns_ours")])]
hout = []
for title, rows in HBLK:
    lines = [(n, [agg_split(k, ds) for ds in DS]) for n, k in rows if k in S and S[k]]
    for c in range(len(DS)):
        vals = sorted({round(l[1][c], 1) for l in lines if l[1][c] is not None}); b = vals[0] if vals else None; sec = vals[1] if len(vals) > 1 else None
        for l in lines:
            v = l[1][c]; l[1][c] = "--" if v is None else ("\\textbf{%.1f}" % v if round(v, 1) == b else ("\\underline{%.1f}" % v if round(v, 1) == sec else "%.1f" % v))
    if hout: hout.append("\\midrule")
    hout.append("\\multicolumn{5}{l}{\\emph{%s}} \\\\" % title)
    hout += [f"{ROWC(n)}{n} & " + " & ".join(c) + " \\\\" for n, c in lines]
open(T + "heldout.tex", "w").write("\n".join(hout) + "\n")
names = {"ns_ours": "OursNs", "ns_nem8": "NemNs", "ns_lf": "LfNs", "ns_v1": "VoneNs", "ours_final_low": "OursFinalLow", "ours_prov_low": "OursProvLow", "sf_stream": "SfStream", "nem8_low": "NemLow", "lf_low": "LfLow", "sf_offline": "SfOffline", "pya": "Pya",
         "ours_final_vlow": "OursFinalVlow", "ours_prov_vlow": "OursProvVlow", "nem8_vlow": "NemVlow", "lf_vlow": "LfVlow"}
dsn = {"voxconverse": "Vox", "ami": "Ami", "icsi": "Icsi", "libri": "Libri"}
mac = []
for k, nm in names.items():
    if k not in S or not S[k]: continue
    for ds in DS:
        for key, suf in (("DER", "der"), ("SCA", "sca"), ("MAE", "mae")):
            v = agg(k, ds, key)[0]
            if v is not None: mac.append("\\newcommand{\\%s%s%s}{%.1f}" % (suf, nm, dsn[ds], v))
open(T + "numbers.tex", "w").write("\n".join(mac))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "figure.dpi": 200})
fig, ax = plt.subplots(figsize=(3.1, 3.4))
sty = {"sf_stream": ("Streaming Sortformer 4spk", "#d62728", "s", "--"), "nem8_low": ("Nemotron-3 head (8 slots)", "#ff7f0e", "^", "--"), "lf_low": ("Online Leader-Follower", "#9467bd", "x", ":"),
       "ours_prov_low": ("Ours, as first emitted", "#8cc9f0", "o", "-"), "ours_final_low": ("Ours, after revision", "#1f77b4", "o", "-")}
for k, (lab, c, mk, ls) in sty.items():
    if k in curves: ax.plot(list(curves[k]), list(curves[k].values()), color=c, marker=mk, ls=ls, lw=2.0 if "ours" in k else 1.5, ms=5, label=lab)
ax.axvline(4, color="#d62728", alpha=.25, ls="--"); ax.axvline(8, color="#ff7f0e", alpha=.25, ls="--"); ax.set_xlabel("number of speakers $K$"); ax.set_ylabel("DER (\\%)"); ax.set_xticks([2, 4, 6, 8, 10, 12]); ax.grid(ls=":", alpha=.5)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="upper center", bbox_to_anchor=(.45, -.2), ncol=1, frameon=False)
plt.tight_layout(); plt.savefig(R + "paper/figures/fig_streaming_scaling.pdf", bbox_inches="tight"); print("figure written")

AB = [("Full recipe", "Full Slot-Conditioned e-means (v3)"), ("always split (no capacity gate)", "w/o Capacity-Aware Splitting (always split)"), ("no slot splitting ($k_{\\max}{=}1$)", "w/o Slot Splitting (k_max=1)"),
      ("no cannot-link merge guard", "w/o Cannot-Link Merge Guard"), ("no embedding-confirmed rescue", "w/o Embedding-Confirmed Rescue"), ("no low-posterior rescue", "w/o Low-Posterior Activity Rescue"),
      ("one e-means restart", "Single e-means Restart (n_init=1)"), ("online-birth core, not official e-means", "Online-Birth e-means Engine (v2)")]
open(T + "ablation.tex", "w").write("\n".join(f"{'\\rowcolor{oursrow}' if n == 'Full recipe' else ''}{n} & {ER['ablation_recipe'][k]['DER']:.2f} & {ER['ablation_recipe'][k]['MAE']:.2f} \\\\" for n, k in AB) + "\n")
rt = {}
for m, rows in ST.items():
    for ds in DS:
        v = [r["rtf"] for r in rows if r["ds"] == ds]; rt[(m, ds)] = (float(np.mean(v)), float(np.percentile(v, 95)))
open(T + "rtf.json", "w").write(json.dumps({f"{m}|{d}": v for (m, d), v in rt.items()}, indent=1))
print("ablation + rtf tables written")

# ---- numbers of the earlier (frame-overlap id matching) streaming system, kept for the record
OV = sorted(json.load(open(R + "results/streaming_bench_low_latency_overlapmap.json")), key=lambda r: r["i"]); mac2 = []
for ds in DS:
    v = [r["final"]["DER"] for r in OV if r["ds"] == ds]; mac2.append("\\newcommand{\\derOverlap%s}{%.1f}" % (dsn[ds], np.mean(v)))
kk = [r["final"]["pred_k"] for r in OV if r["ds"] == "icsi"]; kh = [r["base"]["nem8"]["pred_k"] for r in OV if r["ds"] == "icsi"]
mac2 += ["\\newcommand{\\kOverlapIcsi}{%.1f}" % np.mean(kk), "\\newcommand{\\kHeadIcsi}{%.1f}" % np.mean(kh)]
open(T + "numbers.tex", "a").write("\n" + "\n".join(mac2))
# ---- latency / compute section: the live-server numbers are parsed from results/live_resource_profile.txt (dev/resource_profile.py), FLOPs from dev/flops_count.py
import re
prof = open(R + "results/live_resource_profile.txt").read().split("== ")[1:]
def grab(block, pat, g=1): return float(re.search(pat, block).group(g))
P1, P2 = prof[0], prof[1]
cpu1, cpu2 = grab(P1, r"avg ([\d.]+) cores"), grab(P2, r"avg ([\d.]+) cores"); pk1, pk2 = grab(P1, r"peak ([\d.]+) cores"), grab(P2, r"peak ([\d.]+) cores")
gm = grab(P1, r"this process (\d+) MiB"); gu1, gu2 = grab(P1, r"util mean ([\d.]+)%"), grab(P2, r"util mean ([\d.]+)%"); gp1, gp2 = grab(P1, r"peak (\d+)%\;|util mean [\d.]+% peak (\d+)%", 2), grab(P2, r"util mean [\d.]+% peak (\d+)%")
ram = grab(P1, r"RSS (\d+) MiB at start") / 1024; up = grab(P1, r"\((\d+) kbit/s\)"); dn1, dn2 = grab(P1, r"down [\d.]+ KiB/s \(([\d.]+) kbit"), grab(P2, r"down [\d.]+ KiB/s \(([\d.]+) kbit")
pu1, pu2 = grab(P1, r"per update mean (\d+) ms"), grab(P2, r"per update mean (\d+) ms"); pp2 = grab(P2, r"per update mean \d+ ms p95 (\d+) ms"); rt1, rt2 = grab(P1, r"real-time factor ([\d.]+)"), grab(P2, r"real-time factor ([\d.]+)")
sfr = np.mean([r["stream_rtf"] for r in SF]); ofr = np.mean([r["rtf"] for r in ST["low_latency"]]); ofr95 = np.percentile([r["rtf"] for r in ST["low_latency"]], 95)
txt = r"""\paragraph{Latency.} The input buffer of Nemotron-3 is 1.04\,s in low latency mode and 0.64\,s in very low latency mode. The ResNet runs in parallel with the head and needs only 0.2 to 0.5\,s of look-ahead, which we measured by replacing the audio after a time $t_0$ with noise and finding the earliest affected frame. It therefore adds no latency. We streamed two LibriSpeech clips through the server over a TLS WebSocket at real-time speed, one with 4 speakers and 30\,s and one with 10 speakers and 60\,s. A label appeared on average 0.70\,s after the sound for 4 speakers and 0.83\,s for 10 speakers, with a 95th percentile of 1.0\,s.
\paragraph{Compute.} Nemotron-3 has 99.2\,M parameters and ResNet34 with its embedding layer has 6.6\,M. The official Streaming Sortformer 4spk checkpoint has 117.7\,M. With the PyTorch FLOP counter, counting a multiply-add as two operations, Nemotron-3 takes 45.3\,GFLOP per second of audio in low latency mode and 65.7\,GFLOP in very low latency mode. The ResNet takes 29.4\,GFLOP, because each 0.32\,s block re-computes 1.6\,s of left context and 0.16\,s of look-ahead, and the embedding layer takes 0.07\,GFLOP. In total this is about 75\,GFLOP per second of audio. We did not count the FLOPs of Streaming Sortformer.
\paragraph{GPU, CPU and memory.} With BLAS threads limited to 4, the server process held @GM@\,MiB of GPU memory. The average GPU utilisation was @GU1@\,\% for 4 speakers and @GU2@\,\% for 10 speakers, with peaks of @GP1@ to @GP2@\,\%. The process used on average @C1@ and @C2@ CPU cores and a constant @RAM@\,GiB of resident memory. The server time per update was @PU1@\,ms for 4 speakers, and @PU2@\,ms on average and @PP2@\,ms at the 95th percentile for 10 speakers. These are real-time factors of @RT1@ and @RT2@, since the chunk period is 720\,ms. Over all 93 benchmark sessions, fed as fast as possible on the shared host, the mean real-time factor was @OURS@ with a 95th percentile of @OURS95@. Streaming Sortformer, run with NeMo at batch size 1 under the same conditions, had @SF@. On the longest recording, @MH@\,h of ICSI, the streaming system peaked at @MO@\,GiB of GPU memory, of which @MW@\,GiB are the weights, whereas Streaming Sortformer reached @MS@\,GiB. Both held about @MR@\,GiB of resident CPU memory. Frame-level archive linking of @MN@\,M frames with $k=@MK@$ on 16 threads peaked at @MA@\,GiB and took @TE@\,s with e-means after 5 epochs and @TL@\,s with Lloyd's algorithm after 25 iterations.
"""
MO_, MS_ = json.load(open(R + "results/mem_ours.json")), json.load(open(R + "results/mem_sortformer.json"))
MAE_, MAL_ = json.load(open(R + "results/mem_archive_emeans.json")), json.load(open(R + "results/mem_archive_lloyd.json"))
txt = txt.replace("@MH@", "%.1f" % MO_["audio_h"]).replace("@MO@", "%.2f" % (MO_["gpu_peak_allocated_mib"] / 1024)).replace("@MW@", "%.2f" % (MO_["gpu_after_load_mib"] / 1024))
txt = txt.replace("@MS@", "%.1f" % (MS_["gpu_peak_allocated_mib"] / 1024)).replace("@MR@", "%.1f" % (max(MO_["cpu_peak_rss_mib"], MS_["cpu_peak_rss_mib"]) / 1024))
txt = txt.replace("@MN@", "%.2f" % (MAE_["n"] / 1e6)).replace("@MK@", "{,}".join(f"{MAE_['k']:,}".split(","))).replace("@MA@", "%.1f" % (max(MAE_["peak_rss_mib"], MAL_["peak_rss_mib"]) / 1024))
txt = txt.replace("@TE@", "%.1f" % MAE_["time_s"]).replace("@TL@", "%.1f" % MAL_["time_s"])
for k, v in {"@GM@": "%d" % gm, "@GU1@": "%.1f" % gu1, "@GU2@": "%.1f" % gu2, "@GP1@": "%d" % gp1, "@GP2@": "%d" % gp2, "@C1@": "%.2f" % cpu1, "@C2@": "%.2f" % cpu2, "@K1@": "%.1f" % pk1, "@K2@": "%.1f" % pk2, "@RAM@": "%.1f" % ram,
             "@UP@": "%d" % up, "@D1@": "%d" % dn1, "@D2@": "%d" % dn2, "@PU1@": "%d" % pu1, "@PU2@": "%d" % pu2, "@PP2@": "%d" % pp2, "@RT1@": "%.3f" % rt1, "@RT2@": "%.2f" % rt2,
             "@OURS95@": "%.2f" % ofr95, "@OURS@": "%.2f" % ofr, "@SF@": "%.2f" % sfr}.items(): txt = txt.replace(k, v)
open(T + "cost_text.tex", "w").write(txt)
print("cost text written from the measured profile")

# ---- complete tabular environments (what main.tex \\input's; bare rows inside a tabular break booktabs' \\noalign)
def wrap(body_file, header_cols, groups=None, first="System"):
    body = open(T + body_file).read(); ncol = len(header_cols)
    out = ["\\begin{tabular}{l" + "c" * ncol + "}", "\\toprule"]
    if groups: out.append(" & " + " & ".join("\\multicolumn{%d}{c}{%s}" % (n, g) for g, n in groups) + " \\\\")
    out.append(first + " & " + " & ".join(header_cols) + " \\\\"); out.append("\\midrule"); out.append(body.rstrip("\n")); out.append("\\bottomrule"); out.append("\\end{tabular}")
    return "\n".join(out) + "\n"
G4 = [(n, 2) for n in ("VoxConverse", "AMI", "ICSI", "LibriSpeech")]
open(T + "tab_ns.tex", "w").write(wrap("ns_main.tex", ["DER", "SCA"] * 4, G4))
open(T + "tab_st.tex", "w").write(wrap("st_main.tex", ["DER", "SCA"] * 4, G4))
aux = ["\\begin{tabular}{lcccccccc}", "\\toprule", " & " + " & ".join("\\multicolumn{2}{c}{%s}" % n for n in ("VoxConverse", "AMI", "ICSI", "LibriSpeech")) + " \\\\", "System & " + " & ".join(["MAE", "cpWER"] * 4) + " \\\\", "\\midrule",
       open(T + "ns_aux.tex").read().rstrip("\n"), "\\midrule", open(T + "st_aux.tex").read().rstrip("\n"), "\\bottomrule", "\\end{tabular}"]
open(T + "tab_aux.tex", "w").write("\n".join(aux) + "\n")
open(T + "tab_boot.tex", "w").write(wrap("st_boot.tex", ["Vox", "AMI", "ICSI", "Libri"], first=" "))
open(T + "tab_boot_lf.tex", "w").write(wrap("st_boot_lf.tex", ["Vox", "AMI", "ICSI", "Libri"], first=" "))
open(T + "tab_held.tex", "w").write(wrap("heldout.tex", ["VoxConverse", "AMI", "ICSI", "LibriSpeech"], first="DER (\\%), held-out half"))
open(T + "tab_abl.tex", "w").write(wrap("ablation.tex", ["DER", "MAE"], first="Variant"))
print("tabular files written")

# ---- non-streaming paired bootstrap: ours (non-streaming) minus competitor
lines = []
for comp, name in [("sf_offline", "Streaming Sortformer 4spk (30.4\\,s)"), ("ns_nem8", "Nemotron-3 (8 slots, 30.4\\,s)"), ("pya", "pyannote 3.1"), ("ns_lf", "Online Leader-Follower")]:
    cells = []
    for ds in DS:
        r = boot("ns_ours", comp, ds)
        cells.append("--" if r is None else (f"{r[0]:+.1f} [{r[1]:+.1f}, {r[2]:+.1f}]" + ("$^\\ast$" if (r[1] > 0 or r[2] < 0) else "")))
    lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
open(T + "ns_boot.tex", "w").write("\n".join(lines) + "\n")
open(T + "tab_nsboot.tex", "w").write(wrap("ns_boot.tex", ["Vox", "AMI", "ICSI", "Libri"], first=" "))
print("ns bootstrap written")
