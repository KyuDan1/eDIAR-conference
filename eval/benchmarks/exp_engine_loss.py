"""(1) collect the actual inputs (X, k) of the slot-splitting engine calls over the 93 sessions; (2) compare engines on them:
 relative spherical-MSE gap to the best of 3 Lloyd-25 runs, versus the number of passes over the data, and wall time per call.
 (3) scaling: real speaker embeddings pooled to large n and large k -> time and loss, e-means (official) vs faiss spherical Lloyd."""
import os, sys, json, time, pickle
os.environ.setdefault("OMP_NUM_THREADS", "4"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"))
import numpy as np
from multiprocessing import Pool
def collect(i):
    import harness; D = harness.load(); d = D[i]; from clustering_methods import OfficialEMeansSlotDiarizer
    o = OfficialEMeansSlotDiarizer(stride_ms=80, n_init=1); o.record = []; o.fit_predict(d["emb80"], d["p80"]); return o.record
def loss(X, C): C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12); return float(np.mean(2 - 2 * (X @ C.T).max(1)))
def lloyd(X, k, iters, seed):
    rng = np.random.RandomState(seed); C = X[rng.permutation(len(X))[:k]].astype(np.float64).copy()
    for _ in range(iters):
        a = np.argmax(X @ C.T, 1)
        for j in range(k):
            if (a == j).any(): m = X[a == j].mean(0); C[j] = m / np.linalg.norm(m)
    return C
if __name__ == "__main__":
    which = sys.argv[1]
    if which == "inputs":
        with Pool(16) as p: recs = p.map(collect, range(93))
        inputs = [x for r in recs for x in r]; pickle.dump(inputs, open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/engine_inputs.pkl"), "wb"))
        print("collected", len(inputs), "engine inputs; sizes n: median", int(np.median([len(x) for x, _ in inputs])), "max", max(len(x) for x, _ in inputs)); sys.exit()
    if which == "loss":
        from faiss_e_means import NumpyEmeans
        inputs = pickle.load(open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/engine_inputs.pkl"), "rb")); res = {}
        ref = []
        for X, k in inputs: ref.append(min(loss(X, lloyd(X, k, 25, s)) for s in range(3)))
        for name, fn in [(f"e-means {t} ep", (lambda X, k, t=t: NumpyEmeans(X.shape[1], k, nepochs=t, spherical=True, seed=1).train(X)[0])) for t in (1, 2, 3, 5)] + [(f"Lloyd {t} it", (lambda X, k, t=t: lloyd(X, k, t, 1))) for t in (1, 2, 3, 5, 10, 25)]:
            gaps, ts = [], []
            for (X, k), r in zip(inputs, ref):
                t0 = time.perf_counter(); C = fn(X, k); ts.append(time.perf_counter() - t0); gaps.append(100 * (loss(X, C) - r) / r)
            res[name] = {"gap_mean": float(np.mean(gaps)), "gap_median": float(np.median(gaps)), "gap_p90": float(np.percentile(gaps, 90)), "ms": 1000 * float(np.mean(ts))}
            print(f"{name:12s} loss gap vs Lloyd-25(best of 3): mean {res[name]['gap_mean']:6.2f}% median {res[name]['gap_median']:6.2f}% p90 {res[name]['gap_p90']:6.2f}% | {res[name]['ms']:7.2f} ms/call", flush=True)
        json.dump({"n_inputs": len(inputs), "median_n": int(np.median([len(x) for x, _ in inputs])), "res": res}, open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "results/exp_engine_loss.json"), "w")); sys.exit()
    if which == "scale":
        import faiss
        from faiss_e_means import NumpyEmeans
        F = pickle.load(open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/feats.pkl"), "rb"))
        pool_ = np.concatenate([d["emb80"][d["p80"].max(1) > 0.5] for d in F]).astype("float32"); pool_ /= np.linalg.norm(pool_, axis=1, keepdims=True); rng = np.random.RandomState(0); rng.shuffle(pool_)
        print("pooled real speaker embeddings:", pool_.shape); rows = []
        def L(X, C): C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12); return float(np.mean(2 - 2 * (X @ C.T).max(1)))
        for n in (5000, 50000, min(200000, len(pool_))):
            X = np.ascontiguousarray(pool_[:n])
            for k in (16, 128):
                lr = {}
                for t in (1, 2, 3, 5, 10, 25):
                    km = faiss.Kmeans(X.shape[1], k, niter=t, nredo=1, spherical=True, seed=1, verbose=False); t0 = time.perf_counter(); km.train(X); dt = time.perf_counter() - t0
                    lr[f"Lloyd {t} it"] = (dt, L(X, km.centroids))
                for t in (1, 2, 3, 5):
                    t0 = time.perf_counter(); C, _ = NumpyEmeans(X.shape[1], k, nepochs=t, spherical=True, seed=1).train(X); lr[f"e-means {t} ep"] = (time.perf_counter() - t0, L(X, C))
                ref = lr["Lloyd 25 it"][1]
                for name, (dt, ls) in lr.items(): rows.append({"n": n, "k": k, "method": name, "sec": dt, "loss": ls, "gap_pct": 100 * (ls - ref) / ref})
                print(f"n={n:6d} k={k:3d} | " + " | ".join(f"{nm} {v[0]:5.2f}s gap {100*(v[1]-ref)/ref:+5.1f}%" for nm, v in lr.items() if nm in ("Lloyd 5 it", "Lloyd 25 it", "e-means 1 ep", "e-means 2 ep", "e-means 5 ep")), flush=True)
        json.dump(rows, open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "results/exp_engine_scale.json"), "w"))
