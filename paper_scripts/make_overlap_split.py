"""DER on high- versus low-overlap sessions (median split of the share of overlapped reference speech inside each corpus)."""
import json, glob, numpy as np, os
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/"; T = R + "paper/tables/"
ov = json.load(open(R + "results/exp_overlap.json")); share = {r["i"]: 100 * r["ref_overlap"] / r["ref_total"] for r in ov}; ds = {r["i"]: r["ds"] for r in ov}
C = {r["i"]: r for r in json.load(open(R + "results/streaming_bench_low_latency.json"))}
SF = {r["i"]: r for f in glob.glob(R + "results/sortformer_part*.json") for r in json.load(open(f))}
H = json.load(open(R + "results/exp_hp.json")); LFn = {r["i"]: r for e in H if e["kind"] == "lf" and abs(e["v"] - .48) < 1e-6 for r in e["rows"]}
OUR_NS = {r["i"]: r for r in json.load(open(R + "results/exp_engines.json"))[0]["rows"]}
sysS = [("Streaming Sortformer", lambda i: SF[i]["stream"]["DER"]), ("Nemotron-3 head", lambda i: C[i]["base"]["nem8"]["DER"]), ("Leader--follower", lambda i: C[i]["base"]["lf"]["DER"]), ("Ours", lambda i: C[i]["final"]["DER"])]
sysN = [("Sortformer 30.4\\,s", lambda i: SF[i]["offline"]["DER"]), ("Leader--follower", lambda i: LFn[i]["DER"]), ("Ours", lambda i: OUR_NS[i]["DER"])]
def block(systems, title):
    lines = [f"\\multicolumn{{7}}{{l}}{{\\emph{{{title}}}}} \\\\"]
    for name, g in systems:
        cells = []
        for d in ("voxconverse", "ami", "icsi"):
            ids = sorted([i for i in share if ds[i] == d], key=lambda i: share[i]); h = len(ids) // 2
            lo, hi = ids[:h], ids[h:]
            cells += [f"{np.mean([g(i) for i in lo]):.1f}", f"{np.mean([g(i) for i in hi]):.1f}"]
        pre = "\\rowcolor{oursrow}" if name == "Ours" else ""
        lines.append(pre + name + " & " + " & ".join(cells) + " \\\\")
    return lines
HS = {e["kind"]: {r["i"]: r for r in e["rows"]} for e in json.load(open(R + "results/exp_sortformer_head.json")) + json.load(open(R + "results/exp_nemotron_same_inputs.json"))}
sysH = [("Sortformer head", lambda i: HS["sf_head"][i]["DER"]), ("\\quad + our clustering", lambda i: HS["sf_ours"][i]["DER"]), ("Nemotron-3 head", lambda i: HS["nem_head"][i]["DER"]), ("\\quad + our clustering", lambda i: HS["nem_ours"][i]["DER"])]
rows = block(sysS, "streaming, 1.04\\,s") + ["\\midrule"] + block(sysN, "non-streaming") + ["\\midrule"] + block(sysH, "same inputs, different slot head")
mean_share = {d: (np.mean(sorted(share[i] for i in share if ds[i] == d)[:len([1 for i in share if ds[i] == d]) // 2]), np.mean(sorted(share[i] for i in share if ds[i] == d)[len([1 for i in share if ds[i] == d]) // 2:])) for d in ("voxconverse", "ami", "icsi")}
hdr = " & \\multicolumn{2}{c}{VoxConverse} & \\multicolumn{2}{c}{AMI} & \\multicolumn{2}{c}{ICSI} \\\\\n" + "overlap of the half (\\% of speech) & " + " & ".join(f"{a:.1f} & {b:.1f}" for a, b in mean_share.values()) + " \\\\\n & low & high & low & high & low & high \\\\\n\\midrule\n"
open(T + "tab_overlap_split.tex", "w").write("\\begin{tabular}{lcccccc}\n\\toprule\n" + hdr.replace("& \\multicolumn{2}{c}{VoxConverse}", "& \\multicolumn{2}{c}{VoxConverse}", 1) + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
print(open(T + "tab_overlap_split.tex").read())
