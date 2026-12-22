"""Appendix figures, parsed from the generated tables (run after make_tables.py / make_extra_tables.py)."""
import re, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold", "pdf.fonttype": 42, "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5})
H = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(H, "tables"); F = os.path.join(H, "figures")

def rows(name):
    out = []
    for l in open(os.path.join(T, name)):
        if "&" in l and "\\\\" in l and not l.lstrip().startswith("\\multicolumn") and not l.startswith(" &"):
            c = [x.strip() for x in l.replace("\\\\", "").replace("\\rowcolor{oursrow}", "").split("&")]
            out.append(c)
    return out
def num(x):
    try: return float(re.sub(r"[^0-9.\-]", "", x))
    except ValueError: return None
C = {"e": "#2a7fb8", "l": "#c0504d", "m": "#7a7a7a", "ours": "#2a7fb8", "head": "#7a7a7a", "lf": "#d98a2b", "sf": "#8e6bb0"}

# Figure A: what one pass buys
gap = [r for r in rows("tab_gap.tex") if r[0].isdigit()]
bud = [r for r in rows("tab_budget.tex") if r[1].isdigit()]
fig, ax = plt.subplots(2, 1, figsize=(3.2, 4.6))
p = [int(r[0]) for r in gap]
eg = [(int(r[0]), num(r[1])) for r in gap if num(r[1]) is not None]
ax[0].plot(*zip(*eg), "o-", color=C["e"], label="e-means"); ax[0].plot(p, [num(r[2]) for r in gap], "s-", color=C["l"], label="Lloyd")
ax[0].set_xscale("log"); ax[0].set_xlabel("passes"); ax[0].set_ylabel("loss above Lloyd-25 (%)"); ax[0].set_title("(a) clustering loss", fontsize=10); ax[0].legend(frameon=False, fontsize=9)
for eng, col, mk in (("e-means", C["e"], "o"), ("Lloyd", C["l"], "s"), ("mini-batch", C["m"], "^")):
    q = [(int(r[1]), num(r[3])) for r in bud if r[0] == eng]
    ax[1].plot(*zip(*q), mk + "-", color=col, label=eng)
ax[1].set_xscale("log"); ax[1].set_xlabel("passes"); ax[1].set_ylabel("DER (%), LibriSpeech"); ax[1].set_title("(b) diarization error", fontsize=10); ax[1].legend(frameon=False, fontsize=9)
for a in ax: a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(F, "fig_app_passes.pdf")); plt.close(fig)

# Figure B: full-length sessions
full = [r for r in rows("tab_full.tex") if len(r) == 7 and num(r[1]) is not None]
names = {"Streaming Sortformer": ("sf", "Streaming Sortformer"), "Nemotron": ("head", "Nemotron-3 head"), "Online Leader": ("lf", "Leader--follower"), "Ours, after": ("ours", "Ours")}
sel = []
for r in full:
    for k, v in names.items():
        if r[0].startswith(k): sel.append((v, [num(r[1]), num(r[3]), num(r[5])]))
import numpy as np
fig, ax = plt.subplots(figsize=(6.3, 2.6)); w = 0.2; x = np.arange(3)
for i, ((c, lab), v) in enumerate(sel):
    ax.bar(x + (i - 1.5) * w, v, w, color=C[c], label=lab.replace("--", "-"))
ax.set_xticks(x); ax.set_xticklabels(["VoxConverse (8 min)", "AMI (34 min)", "ICSI (61 min)"], fontsize=9)
ax.set_ylabel("DER (%)", fontsize=9); ax.legend(frameon=False, fontsize=9, ncol=2); ax.spines[["top", "right"]].set_visible(False); ax.tick_params(labelsize=9.5)
fig.tight_layout(); fig.savefig(os.path.join(F, "fig_app_fulllen.pdf")); plt.close(fig)
print("ok", len(sel))
