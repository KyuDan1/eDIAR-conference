"""(1) Hyper-parameter sensitivity: leader-follower birth threshold versus our split threshold, on the cached 93-session inputs.
(2) Our method on top of a different slot head: Streaming Sortformer 4spk v2.1 (4 slots, sat_slots=4), same embeddings.
usage: exp_hp.py hp|sortformer <out.json> [procs]"""
import os, sys, json, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from harness import load, ref_ann, fuse
from pipeline_eval import frames_to_annotation, fixed_head_to_frames, score_diarization
from clustering_methods import OfficialEMeansSlotDiarizer, OnlineLeaderFollowerDiarizer
D = load(); which, out = sys.argv[1], sys.argv[2]; procs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
if which in ("sortformer", "nemotron"):
    NP = pickle.load(open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/probs_lat1.04.pkl"), "rb"))
    SP = pickle.load(open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/probs_sortformer_stream.pkl"), "rb")); E9 = pickle.load(open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/emb_causal.pkl"), "rb"))
def sc(d, f): return score_diarization(ref_ann(d), frames_to_annotation(f, stride_sec=0.08, collar_support=0.16), collar=0.25)
def job(a):
    i, kind, v = a; d = D[i]
    if kind == "lf": f = OnlineLeaderFollowerDiarizer(cos_birth=v).fit_predict(fuse(d["emb80"], d["p80"]), d["p80"])[0]
    elif kind == "ours_split": f = OfficialEMeansSlotDiarizer(stride_ms=80, split_cos=v).fit_predict(d["emb80"], d["p80"])[0]
    else:
        e = E9[i]["w1520_l9"]; p = SP[i]; n = min(len(e), len(p), len(NP[i][80])); e, p = e[:n], p[:n]
        if kind == "sf_head": f = fixed_head_to_frames(p, 4)[0]
        elif kind == "sf_ours": f = OfficialEMeansSlotDiarizer(stride_ms=80, sat_slots=4, n_init=1).fit_predict(e, p)[0]
        elif kind == "nem_head": f = fixed_head_to_frames(NP[i][80][:n], 8)[0]
        elif kind == "nem_ours": f = OfficialEMeansSlotDiarizer(stride_ms=80, n_init=1).fit_predict(e, NP[i][80][:n])[0]
        elif kind == "sf_lf": f = OnlineLeaderFollowerDiarizer(cos_birth=0.48).fit_predict(fuse(e, p), p)[0]
    r = sc(d, f); r["i"] = i; return r
if __name__ == "__main__":
    cfgs = ([("lf", v) for v in (0.30, 0.36, 0.42, 0.48, 0.54, 0.60, 0.66)] + [("ours_split", v) for v in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75)]) if which == "hp" else ([("sf_head", 0), ("sf_ours", 0), ("sf_lf", 0)] if which == "sortformer" else [("nem_head", 0), ("nem_ours", 0)])
    res = []
    with Pool(procs) as pool:
        for kind, v in cfgs:
            rows = pool.map(job, [(i, kind, v) for i in range(len(D))], chunksize=1); by = {}
            for r in rows: by.setdefault(D[r["i"]]["ds"], []).append(r["DER"])
            print(kind, v, " ".join(f"{k[:5]} {np.mean(x):5.2f}" for k, x in by.items()), flush=True); res.append({"kind": kind, "v": v, "rows": rows})
            json.dump(res, open(out, "w"))
