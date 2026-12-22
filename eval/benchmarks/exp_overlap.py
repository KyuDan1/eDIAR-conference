"""DER restricted to overlapped speech (regions with >= 2 simultaneously active reference speakers), cached non-streaming inputs, collar 0.
usage: exp_overlap.py <out.json> [procs]"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src")); os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
from harness import load, ref_ann, fuse
from pyannote.core import Timeline
from pyannote.metrics.diarization import DiarizationErrorRate
from pipeline_eval import frames_to_annotation, fixed_head_to_frames
from clustering_methods import OfficialEMeansSlotDiarizer, OnlineLeaderFollowerDiarizer
D = load()
def job(i):
    d = D[i]; ref = ref_ann(d); ov = ref.get_overlap(); row = {"i": i, "ds": d["ds"], "ref_total": ref.get_timeline().support().duration(), "ref_overlap": ov.duration()}
    if ov.duration() < 1.0: return row
    ext = ref.get_timeline().extent()
    sysf = {"head8": fixed_head_to_frames(d["p80"], 8)[0], "lf": OnlineLeaderFollowerDiarizer(cos_birth=0.48).fit_predict(fuse(d["emb80"], d["p80"]), d["p80"])[0],
            "ours": OfficialEMeansSlotDiarizer(stride_ms=80).fit_predict(d["emb80"], d["p80"])[0]}
    for k, f in sysf.items():
        hyp = frames_to_annotation(f, stride_sec=0.08, collar_support=0.16)
        c = DiarizationErrorRate(collar=0.0, skip_overlap=False)(ref, hyp, uem=Timeline([s for s in ov]).support(), detailed=True)
        row[k] = {m: float(c[m]) for m in ("total", "confusion", "missed detection", "false alarm")}
    return row
if __name__ == "__main__":
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 6) as p: rows = p.map(job, range(len(D)), chunksize=1)
    json.dump(rows, open(sys.argv[1], "w"))
    for ds in ("voxconverse", "ami", "icsi", "libri"):
        R = [r for r in rows if r["ds"] == ds]; tot = sum(r["ref_total"] for r in R); ov = sum(r["ref_overlap"] for r in R)
        print(ds, f"overlap {100 * ov / tot:.1f}% of speech", end=" | ")
        for k in ("head8", "lf", "ours"):
            S = [r[k] for r in R if k in r]; t = sum(s["total"] for s in S)
            print(k, f"DER {100 * sum(s['confusion'] + s['missed detection'] + s['false alarm'] for s in S) / t:.1f} (miss {100 * sum(s['missed detection'] for s in S) / t:.1f})", end="  ")
        print()
