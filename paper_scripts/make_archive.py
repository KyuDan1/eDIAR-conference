"""Archive-scale speaker linking (VoxCeleb1 archive): table and figure. Reads results/archive_link.json (+ _extra.json)."""
import json, os, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; T = R + "paper/tables/"; F = R + "paper/figures/"
M = json.load(open(R + "results/archive_link.json")); X = json.load(open(R + "results/archive_link_extra.json")) if os.path.exists(R + "results/archive_link_extra.json") else {"runs": []}
P = M["P"]; runs = [dict(r, seed=r.get("seed", 1), k=r.get("k", P)) for r in M["runs"]] + [dict(r, k=r.get("k", P)) for r in X["runs"]]
def agg(unit, method, passes, k=P):
    rs = [r for r in runs if r["unit"] == unit and r["method"] == method and r["passes"] == passes and r["k"] == k]
    if not rs: return None
    f = lambda key: (float(np.mean([r[key] for r in rs])), float(np.std([r[key] for r in rs])) if len(rs) > 1 else None)
    return {"n": rs[0]["n"], "time": f("time_s"), "der": f("der"), "loss": f("loss") if rs[0]["loss"] is not None else (None, None), "seeds": len(rs)}
def cell(v, d=1):
    m, s = v; return "--" if m is None else (f"{m:.{d}f}" if s is None else f"\\makecell{{{m:.{d}f}\\\\[-1pt]{{\\scriptsize $\\pm${s:.{d}f}}}}}")
lines = []
ahc = agg("centroid", "AHC", 0)
nn = lambda v: f"{v:,}".replace(",", "{,}")
lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{session centroids, $n={ahc['n'] / 1e3:.1f}$\\,k}}}} \\\\")
lines.append(f"AHC (average) & -- & {ahc['time'][0]:.2f} & -- & {ahc['der'][0]:.1f} \\\\")
for meth, ps in (("e-means", (5,)), ("Lloyd", (25,))):
    for p in ps:
        a = agg("centroid", meth, p); lines.append(f"{meth} & {p} & {a['time'][0]:.2f} & {a['loss'][0]:.3f} & {a['der'][0]:.1f} \\\\")
for unit, title in (("seg0.96s", "1\\,s segments"), ("frame80ms", "80\\,ms frames")):
    a0 = agg(unit, "e-means", 1); lines.append("\\midrule"); lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}, $n={a0['n'] / 1e3:.0f}$\\,k}}}} \\\\" if a0["n"] < 1e6 else f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}, $n={a0['n'] / 1e6:.2f}$\\,M}}}} \\\\")
    for meth, ps in (("e-means", (1, 2, 5)), ("Lloyd", (1, 2, 5, 10, 25)), ("mini-batch", (1, 5)), ("k-means++", (1, 5, 25))):
        for p in ps:
            a = agg(unit, meth, p)
            if a is None: continue
            lines.append(f"{meth} & {p} & {cell(a['time'], 2)} & {cell(a['loss'], 3)} & {cell(a['der'], 1)} \\\\")
open(T + "tab_archive.tex", "w").write("\\begin{tabular}{lcccc}\n\\toprule\nMethod & Passes & Time (s) & Loss & DER (\\%) \\\\\n\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
# k mis-specified
kl = []
for unit in ("seg0.96s", "frame80ms"):
    for meth, p in (("e-means", 2), ("Lloyd", 25)):
        cells = []
        for kf in (0.8, 1.0, 1.25):
            a = agg(unit, meth, p, int(round(kf * P)) if kf != 1.0 else P); cells.append("--" if a is None else f"{a['der'][0]:.1f}")
        kl.append(f"{unit.replace('seg0.96s', '0.96 s segments').replace('frame80ms', '80 ms frames').replace(' s ', '\\,s ').replace(' ms ', '\\,ms ')}, {meth} {p} & " + " & ".join(cells) + " \\\\")
open(T + "tab_archive_k.tex", "w").write("\\begin{tabular}{lccc}\n\\toprule\n$k$ relative to the true number of speakers & 0.8 & 1.0 & 1.25 \\\\\n\\midrule\n" + "\n".join(kl) + "\n\\bottomrule\n\\end{tabular}\n")
# figure: DER and loss vs wall-clock time, frame level (like Fig. 1 of the e-means paper)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic", "mathtext.bf": "Liberation Sans:bold", "pdf.fonttype": 42, "font.size": 10, "axes.labelsize": 10, "legend.fontsize": 9, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5})
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6))
for unit, ls in (("frame80ms", "-"), ("seg0.96s", (0, (3.5, 1.8)))):
    for meth, ps, col, mk in (("e-means", (1, 2, 5), "#1f77b4", "o"), ("Lloyd", (1, 2, 5, 10, 25), "#d62728", "s")):
        pts = [agg(unit, meth, p) for p in ps]
        t = [a["time"][0] for a in pts]; lab = f"{meth}, {'frames' if unit == 'frame80ms' else 'segments'}"
        ax[0].plot(t, [a["der"][0] for a in pts], ls=ls, marker=mk, color=col, ms=4.5, lw=1.8, label=lab); ax[1].plot(t, [a["loss"][0] for a in pts], ls=ls, marker=mk, color=col, ms=4.5, lw=1.8)
        for a, p in zip(pts, ps):
            if unit == "frame80ms": ax[0].annotate(str(p), (a["time"][0], a["der"][0]), textcoords="offset points", xytext=(3, 3), fontsize=8, color=col)
ax[0].axhline(ahc["der"][0], color="#7a7a7a", ls=":", lw=1.4, label="AHC on local centroids")
for a in ax: a.set_xscale("log"); a.set_xlabel("clustering time (s)"); a.grid(ls=":", alpha=.5); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("archive DER (%)"); ax[1].set_ylabel("spherical loss")
h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5, 1.14), columnspacing=1.2, handletextpad=.5, handlelength=3.6)
plt.tight_layout(); plt.savefig(F + "fig_archive.pdf", bbox_inches="tight"); plt.rcParams["svg.fonttype"] = "path"; plt.savefig(R + "demo/assets/fig_archive.svg", bbox_inches="tight"); print("ok")
