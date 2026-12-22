"""Appendix figure: Figure 1a/1b restricted to 12 speakers / 60 min, with offline pyannote 3.1 added.  (dev/venv)"""
import json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
J = lambda p: [r for f in sorted(glob.glob(R + p)) for r in json.load(open(f))]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42, "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
CS = {"sf": ("Streaming Sortformer (4 slots)", "#d62728", "s", "--"), "head": ("Nemotron-3 head (8 slots)", "#ff7f0e", "^", "--"), "pya": ("pyannote 3.1 (offline)", "#2ca02c", "D", "-."), "ours": ("Ours", "#1f77b4", "o", "-")}
def line(ax, x, y, key, **kw):
    lab, c, mk, ls = CS[key]; ax.plot(x, y, marker=mk, ls=ls, color=c, lw=2.2 if key == "ours" else 1.5, ms=5, label=lab, zorder=3 if key == "ours" else 2, **kw)
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.7))
C = [r for r in J("results/streaming_bench_low_latency.json") if r["ds"] == "libri"] + J("results/stream_libri_ext_low.json")
SF = {r["id"]: r for r in J("results/sortformer_part*.json") + J("results/sortformer_libri_ext_*.json")}
PA = J("results/pya_libri.json"); Ks = [2, 4, 6, 8, 10, 12]
cur = lambda g, rows: [np.mean([g(r) for r in rows if r["gt_k"] == k]) for k in Ks]
line(a, Ks, cur(lambda r: SF[r["id"]]["stream"]["DER"], [r for r in C if r["id"] in SF]), "sf"); line(a, Ks, cur(lambda r: r["base"]["nem8"]["DER"], C), "head")
line(a, Ks, [np.mean([r["DER"] for r in PA if r["gt_k"] == k]) for k in Ks], "pya"); line(a, Ks, cur(lambda r: r["final"]["DER"], C), "ours")
a.set_xticks(Ks); a.set_xlabel("number of speakers"); a.set_ylabel("DER (%)"); a.set_title("(a) up to 12 speakers", fontsize=10)
L = J("results/stream_icsi_long.json"); SL = {r["id"]: r for r in J("results/sortformer_icsi_long.json")}; PL = {r["id"]: r for r in J("results/pya_icsi_long.json")}
Ts = [900, 1800, 2700, 3600]; x = [t / 60 for t in Ts]; m = lambda g: [np.mean([g(r, str(t)) for r in L]) for t in Ts]
line(b, x, m(lambda r, t: SL[r["id"]]["pref_stream"][t]["DER"]), "sf"); line(b, x, m(lambda r, t: PL[r["id"]]["pref"][t]["DER"]), "pya")
line(b, x, m(lambda r, t: r["pref"][t]["final"]["DER"]), "ours")
b.plot(x, m(lambda r, t: r["pref"][t]["nem8"]["DER"]), marker="^", ls="--", color="#ff7f0e", lw=1.2, ms=7, mfc="none", mew=1.4, zorder=4)
b.set_xticks([15, 30, 45, 60]); b.set_xlabel("elapsed recording time (min)"); b.set_title("(b) up to 60 minutes", fontsize=10)
for ax in (a, b): ax.grid(ls=":", alpha=.5); ax.spines[["top", "right"]].set_visible(False)
h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.5, 1.12), fontsize=8)
plt.tight_layout(); plt.savefig(R + "paper/figures/fig_app_pya.pdf", bbox_inches="tight")
print("a", {k: round(v, 1) for k, v in zip(Ks, cur(lambda r: r["final"]["DER"], C))}, {k: round(v, 1) for k, v in zip(Ks, [np.mean([r["DER"] for r in PA if r["gt_k"] == k]) for k in Ks])})
print("b ours", [round(v, 1) for v in m(lambda r, t: r["pref"][t]["final"]["DER"])], "pya", [round(v, 1) for v in m(lambda r, t: PL[r["id"]]["pref"][t]["DER"])])
