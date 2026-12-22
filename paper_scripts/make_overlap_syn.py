"""Table: many-speaker, overlap-rich synthetic conversations (K = 6..12, overlap level 0..40 %), streaming 1.04 s and Sortformer."""
import json, glob, os, re, pickle, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; T = R + "paper/tables/"
meta = {d["id"]: d for d in pickle.load(open(R + "cache/overlap_syn.pkl", "rb"))}
C = {r["id"]: r for r in json.load(open(R + "results/stream_overlap_syn.json"))}; S = {r["id"]: r for r in json.load(open(R + "results/sortformer_overlap_syn.json"))}
ids = [i for i in meta if i in C and i in S]; print(len(ids), "sessions")
lvl = lambda i: int(re.search(r"_p(\d+)_", i).group(1)); Ks = (6, 8, 10, 12); lv = (0, 25, 50, 75)
share = {l: np.mean([meta[i]["overlap"] for i in ids if lvl(i) == l]) * 100 for l in lv}
sysd = [("Streaming Sortformer", lambda i: S[i]["stream"]["DER"]), ("Nemotron-3 head", lambda i: C[i]["base"]["nem8"]["DER"]), ("Leader--follower", lambda i: C[i]["base"]["lf"]["DER"]), ("Ours", lambda i: C[i]["final"]["DER"])]
def tab(cols, key, hdr):
    rows = []
    for n, g in sysd:
        cells = [f"{np.mean([g(i) for i in ids if key(i, c)]):.1f}" for c in cols]
        allm = np.mean([g(i) for i in ids]); pre = "\\rowcolor{oursrow}" if n == "Ours" else ""; rows.append(pre + n + " & " + " & ".join(cells) + f" & {allm:.1f} \\\\")
    return "\\begin{tabular}{l" + "c" * (len(cols) + 1) + "}\n\\toprule\n" + hdr + " & all \\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n"
open(T + "tab_ovsyn_level.tex", "w").write(tab(lv, lambda i, c: lvl(i) == c, "Overlap share of speech & " + " & ".join(f"{share[l]:.0f}\\,\\%" for l in lv)))
open(T + "tab_ovsyn_k.tex", "w").write(tab(Ks, lambda i, c: meta[i]["K"] == c, "Speakers $K$ & " + " & ".join(str(k) for k in Ks)))
cnt = {n: np.mean([C[i]["final"]["pred_k"] if n == "Ours" else (C[i]["base"]["nem8"]["pred_k"] if n.startswith("Nem") else (C[i]["base"]["lf"]["pred_k"] if n.startswith("Leader") else S[i]["stream"]["pred_k"])) for i in ids]) for n, _ in sysd}
print({k: round(v, 1) for k, v in cnt.items()}); print(open(T + "tab_ovsyn_level.tex").read()); print(open(T + "tab_ovsyn_k.tex").read())
