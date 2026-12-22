"""Experiments on the cached (non-streaming) features of the 93 sessions: engines, seeds, sensitivity.
usage: exp_cached.py engines|seeds|sens <out.json> [procs]
Every run is a full pass over the 93 sessions with OfficialEMeansSlotDiarizer(**kw) on raw embeddings (as in the non-streaming table)."""
import os, sys, json, time, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from multiprocessing import Pool
import harness
from harness import load, ref_ann
from pipeline_eval import frames_to_annotation, score_diarization, evaluate_word_speaker_attribution
from clustering_methods import OfficialEMeansSlotDiarizer, SlotConditionedEMeansDiarizer
D = load()
def job(args):
    i, cls, kw = args; d = D[i]; obj = (SlotConditionedEMeansDiarizer if cls == "v2" else OfficialEMeansSlotDiarizer)(stride_ms=80, **kw)
    t0 = time.perf_counter(); f, _, _, _ = obj.fit_predict(d["emb80"], d["p80"]); wall = time.perf_counter() - t0
    sc = score_diarization(ref_ann(d), frames_to_annotation(f, stride_sec=0.08, collar_support=0.16), collar=0.25)
    if d["word_info"] is not None: sc.update(evaluate_word_speaker_attribution(*d["word_info"], f, stride_sec=0.08))
    sc.update(i=i, calls=getattr(obj, "stat_calls", 0), engine_s=getattr(obj, "stat_time", 0.0), wall_s=wall); return sc
def run(pool, name, cls, kw):
    rows = pool.map(job, [(i, cls, kw) for i in range(len(D))], chunksize=1); out = {"name": name, "cls": cls, "kw": kw, "rows": rows}
    by = {}
    for r in rows:
        d = D[r["i"]]; by.setdefault(d["ds"], []).append(r["DER"])
    print(f"{name:34s} " + " ".join(f"{ds[:5]} {np.mean(v):5.2f}" for ds, v in by.items()) + f" | engine calls {sum(r['calls'] for r in rows)} engine time {sum(r['engine_s'] for r in rows):.1f}s", flush=True); return out
if __name__ == "__main__":
    which, out = sys.argv[1], sys.argv[2]; procs = int(sys.argv[3]) if len(sys.argv) > 3 else 16; res = []
    if which == "engines":
        cfgs = [("e-means (official, 5 ep, 3 restarts)", "v3", {"engine": "emeans"}), ("e-means (1 restart)", "v3", {"engine": "emeans", "n_init": 1}),
                ("Lloyd k-means (25 it, 3 restarts)", "v3", {"engine": "lloyd"}), ("Lloyd k-means (5 it, 3 restarts)", "v3", {"engine": "lloyd5"}),
                ("mini-batch k-means (Sculley, 5 ep)", "v3", {"engine": "minibatch"}), ("online-birth core (no k selection)", "v2", {})]
    elif which == "budget":      # DER at a fixed small number of passes over the data
        cfgs = [(f"e-means {t} epoch(s)", "v3", {"engine": "emeans", "nepochs": t}) for t in (1, 2, 3, 5, 10)] + [(f"Lloyd {t} iteration(s)", "v3", {"engine": "lloyd", "lloyd_iters": t}) for t in (1, 2, 3, 5, 10, 25)] + [(f"mini-batch {t} epoch(s)", "v3", {"engine": "minibatch", "nepochs": t}) for t in (1, 2, 3, 5)]
    elif which == "seeds":
        cfgs = [(f"seed {s}", "v3", {"seed": s}) for s in range(5)] + [(f"seed {s}, 1 restart", "v3", {"seed": s, "n_init": 1}) for s in range(5)]
    else:
        g = {"act_thr": [0.45, 0.5, 0.55, 0.6, 0.65], "vad_thr": [0.3, 0.4, 0.5], "sat_slots": [6, 7, 8], "split_cos": [0.45, 0.6, 0.75], "min_sub_sec": [1.0, 2.0, 4.0], "k_max": [2, 3, 4, 6],
             "min_spk_sec": [0.3, 1.0], "smooth_sec": [0.0, 0.4, 0.8]}
        cfgs = [("default", "v3", {})] + [(f"{k}={v}", "v3", {k: v}) for k, vs in g.items() for v in vs]
    with Pool(procs) as pool:
        for name, cls, kw in cfgs: res.append(run(pool, name, cls, kw)); json.dump(res, open(out, "w"))
