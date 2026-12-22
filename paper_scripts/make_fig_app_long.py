"""Appendix figure: (a) five 2.6-3.2 h ICSI days (speakers fit into the eight slots), (b) one-hour meetings with 12-20 speakers and short turns, all speakers present from the start."""
import json, glob, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"
J = lambda p: [r for f in sorted(glob.glob(R + p)) for r in json.load(open(f))]
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42, "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 8.5, "xtick.labelsize": 9, "ytick.labelsize": 9})
CS = {"sf": ("Streaming Sortformer (4 slots)", "#d62728", "s", "--"), "head": ("Nemotron-3 head (8 slots)", "#ff7f0e", "^", "--"), "ours": ("Ours", "#1f77b4", "o", "-")}
fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.8))
L = J("results/stream_icsi_long.json"); SL = {r["id"]: r for r in J("results/sortformer_icsi_long.json")}
Ts = [900, 1800, 2700, 3600, 5400, 7200, 9000]; Ts = [t for t in Ts if all(str(t) in r["pref"] for r in L)]; x = [t / 60 for t in Ts]; m = lambda g: [np.mean([g(r, str(t)) for r in L]) for t in Ts]
a.plot(x, m(lambda r, t: SL[r["id"]]["pref_stream"][t]["DER"]), marker="s", ls="--", color=CS["sf"][1], lw=1.5, ms=5, label=CS["sf"][0])
a.plot(x, m(lambda r, t: r["pref"][t]["final"]["DER"]), marker="o", color=CS["ours"][1], lw=2.2, ms=5, label="Ours")
a.plot(x, m(lambda r, t: r["pref"][t]["nem8"]["DER"]), marker="^", ls="--", color=CS["head"][1], lw=1.2, ms=7, mfc="none", mew=1.4, zorder=4, label=CS["head"][0])
a.set_xticks([15, 60, 90, 120, 150]); a.set_xlabel("elapsed recording time (min)"); a.set_ylabel("DER (%)"); a.set_title("(a) ICSI days, up to 2.5 h", fontsize=10)
LD = J("results/stream_libri_dense.json"); SD = {r["id"]: r for r in J("results/sortformer_libri_dense.json")}
T2 = [900, 1800, 2700, 3600]; xs = np.arange(len(T2)); w = .27
vals = {"sf": [np.mean([SD[r["id"]]["pref_stream"][str(t)]["DER"] for r in LD]) for t in T2], "head": [np.mean([r["pref"][str(t)]["nem8"]["DER"] for r in LD]) for t in T2], "ours": [np.mean([r["pref"][str(t)]["final"]["DER"] for r in LD]) for t in T2]}
for o, key in zip((-w, 0, w), ("sf", "head", "ours")):
    b.bar(xs + o, vals[key], w * .92, color=CS[key][1], zorder=2)
    for xx, v in zip(xs + o, vals[key]): b.text(xx, v + .8, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=CS[key][1])
b.set_xticks(xs); b.set_xticklabels([str(t // 60) for t in T2]); b.set_ylim(0, 100); b.set_xlabel("elapsed recording time (min)"); b.set_title("(b) 12-20 speakers, short turns", fontsize=10)
for ax in (a, b): ax.grid(ls=":", alpha=.5, zorder=0); ax.spines[["top", "right"]].set_visible(False)
h, l = a.get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.06), fontsize=8)
plt.tight_layout(); plt.savefig(R + "paper/figures/fig_app_long.pdf", bbox_inches="tight")
print({k: [round(v, 1) for v in vs] for k, vs in vals.items()})
