"""Figure 1, four panels (streaming, 1.04 s unless noted):
(a) DER vs number of speakers (2-20), LibriSpeech-OpenSpk (18 original + 60 unseen + 20 with 14-20 speakers), against the fixed-slot models.
(b) DER vs elapsed time (ours, the head, Streaming Sortformer) on five ICSI 'meeting days' (three consecutive meetings joined, 2.6-3.2 h, global speaker ids).
(c) cross-recording speaker linking on the VoxCeleb1 archive: archive DER vs clustering time, e-means vs Lloyd at frame level, AHC on centroids.
(d) processing time per update vs elapsed time: bounded 90 s window (ours) vs re-clustering the whole history, with the real-time budget."""
import json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
J = lambda p: [r for f in sorted(glob.glob(R + p)) for r in json.load(open(f))]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold", "pdf.fonttype": 42, "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
CS = {"sf": ("Streaming Sortformer (4 slots)", "#d62728", "s", "--"), "head": ("Nemotron-3 head (8 slots)", "#ff7f0e", "^", "--"), "pya": ("pyannote 3.1 (offline)", "#2ca02c", "D", "-."), "ours": ("Ours", "#1f77b4", "o", "-")}
def line(ax, x, y, key, label=True, **kw):
    lab, c, mk, ls = CS[key]; ax.plot(x, y, marker=mk, ls=ls, color=c, lw=2.2 if key == "ours" else 1.5, ms=5 if key != "pya" else 4, label=lab if label else "_", zorder=3 if key == "ours" else 2, **kw)
fig, axs = plt.subplots(2, 2, figsize=(6.3, 5.0)); (a, b), (c, d) = axs
# (a)
C = [r for r in J("results/streaming_bench_low_latency.json") if r["ds"] == "libri"] + J("results/stream_libri_ext_low.json") + J("results/stream_libri_k20.json")
SF = {r["id"]: r for r in J("results/sortformer_part*.json") + J("results/sortformer_libri_ext_*.json") + J("results/sortformer_libri_k20.json")}
Ks = sorted({r["gt_k"] for r in C}); cur = lambda g, rows: [np.mean([g(r) for r in rows if r["gt_k"] == k]) for k in Ks]
line(a, Ks, cur(lambda r: SF[r["id"]]["stream"]["DER"], [r for r in C if r["id"] in SF]), "sf"); line(a, Ks, cur(lambda r: r["base"]["nem8"]["DER"], C), "head"); line(a, Ks, cur(lambda r: r["final"]["DER"], C), "ours")
a.axvline(4, color="#d62728", alpha=.25, ls=":"); a.axvline(8, color="#ff7f0e", alpha=.25, ls=":"); a.set_xticks([2, 4, 8, 12, 16, 20]); a.set_xlabel("number of speakers"); a.set_ylabel("DER (%)"); a.set_title("(a) many speakers", fontsize=10)
# (b) one-hour meetings with 12-20 speakers (LibriSpeech-OpenSpk, speakers join over time): grouped bars, so the small gap stays visible
LL = J("results/stream_libri_long.json"); SL = {r["id"]: r for r in J("results/sortformer_libri_long.json")}
Ts = [900, 1800, 2700]; xs = np.arange(len(Ts)); w = .27
vals = {"sf": [np.mean([SL[r["id"]]["pref_stream"][str(t)]["DER"] for r in LL]) for t in Ts], "head": [np.mean([r["pref"][str(t)]["nem8"]["DER"] for r in LL]) for t in Ts], "ours": [np.mean([r["pref"][str(t)]["final"]["DER"] for r in LL]) for t in Ts]}
for o, key in zip((-w, 0, w), ("sf", "head", "ours")):
    bars = b.bar(xs + o, vals[key], w * .92, color=CS[key][1], label="_", zorder=2)
    for xx, v in zip(xs + o, vals[key]): b.text(xx, v + .8, f"{v:.1f}", ha="center", va="bottom", fontsize=7, rotation=90, color=CS[key][1])
b.set_xticks(xs); b.set_xticklabels([f"{t // 60}" for t in Ts]); b.set_ylim(0, 80); b.set_xlabel("elapsed recording time (min)"); b.set_title("(b) long meetings, 12-20 speakers", fontsize=10)
# (c)
A = json.load(open(R + "results/archive_link.json")); X = json.load(open(R + "results/archive_link_extra.json")); P = A["P"]
runs = A["runs"] + [r for r in X["runs"] if r.get("k", P) == P]
def ag(meth, p): rs = [r for r in runs if r["unit"] == "frame80ms" and r["method"] == meth and r["passes"] == p]; return np.mean([r["time_s"] for r in rs]), np.mean([r["der"] for r in rs])
for meth, ps, col, mk, lab in (("e-means", (1, 2, 5), "#1f77b4", "o", "e-means (frames)"), ("Lloyd", (1, 2, 5, 10, 25), "#d62728", "s", "Lloyd $k$-means (frames)")):
    pts = [ag(meth, p) for p in ps]; c.plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, color=col, lw=2.0 if meth == "e-means" else 1.5, ms=5, label=lab)
    for (t, dd), p in zip(pts, ps): c.annotate(str(p), (t, dd), textcoords="offset points", xytext=(3, 3), fontsize=7.5, color=col)
ahc = [r for r in A["runs"] if r["method"] == "AHC"][0]; c.axhline(ahc["der"], color="#7a7a7a", ls=":", lw=1.4, label="AHC on session centroids")
c.set_xscale("log"); from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter; c.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50])); c.xaxis.set_minor_locator(NullLocator()); c.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); c.set_xlabel("clustering time (s), 1.16 M frames"); c.set_ylabel("archive DER (%)"); c.set_title(f"(c) cross-recording linking, {P:,} speakers", fontsize=10); c.legend(frameon=False, fontsize=7.5, loc="upper right")
# (d)
L = J("results/stream_icsi_long.json")
def binned(tr, w=300):
    tr = np.asarray(tr); bins = np.arange(0, tr[:, 0].max() + w, w); out = []
    for lo in bins[:-1]:
        s = tr[(tr[:, 0] >= lo) & (tr[:, 0] < lo + w)]
        if len(s): out.append(((lo + w / 2) / 60, s[:, 1].mean()))
    return np.array(out)
tb = binned([p for r in L for p in r["trace"]]); d.plot(tb[:, 0], tb[:, 1], "o-", color="#1f77b4", lw=2.2, ms=3.5, label="Ours (90 s window)")
U = J("results/stream_unbounded_trace.json")
if U and U[0].get("trace"): tu = binned(U[0]["trace"]); d.plot(tu[:, 0], tu[:, 1], "s--", color="#7a7a7a", lw=1.5, ms=3.5, label="re-clustering the whole history")
d.axhline(720, color="#d62728", ls=":", lw=1.4, label="real-time budget (0.72 s chunk)")
d.set_ylim(0, 800); d.set_xlabel("elapsed recording time (min)"); d.set_ylabel("time per update (ms)"); d.set_title("(d) compute", fontsize=10); d.legend(frameon=False, fontsize=7.5, loc="center right")
for ax in axs.flat: ax.grid(ls=":", alpha=.5); ax.spines[["top", "right"]].set_visible(False)
h, l = a.get_legend_handles_labels(); h2, l2 = [], []
fig.legend(h + h2, l + l2, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.035), columnspacing=.9, handletextpad=.4, fontsize=8)
plt.tight_layout(); plt.savefig(R + "paper/figures/fig_length.pdf", bbox_inches="tight"); plt.rcParams["svg.fonttype"] = "path"; plt.savefig(R + "demo/assets/fig_length.svg", bbox_inches="tight")
print("a K:", Ks, [round(v, 1) for v in cur(lambda r: r["final"]["DER"], C)], "head", [round(v, 1) for v in cur(lambda r: r["base"]["nem8"]["DER"], C)])
print("b", {k: [round(v, 1) for v in vs] for k, vs in vals.items()})
print("d ours ms by 5 min:", [round(v) for v in tb[:, 1]]); print("d unbounded:", [round(v) for v in tu[:, 1]] if U and U[0].get("trace") else None)
