"""Stage 2 of the archive benchmark: link the speakers found in each session to archive-wide identities.
Inputs are the per-session labels of our diarizer (stage 1). Units clustered: (a) segments of L solo frames of one local speaker
(L=12 -> 0.96 s, L=1 -> single 80 ms frames), (b) one centroid per local speaker. k = true number of archive speakers.
Every local speaker then takes the global cluster that most of its units fall into. Metric: frame-level DER over the whole archive with
one global optimal mapping (no collar), compared with the per-session DER (= perfect linking).
usage: archive_link.py <archive.pkl> <out.json> [threads]"""
import os, sys, json, time, pickle
TH = sys.argv[3] if len(sys.argv) > 3 else "16"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = TH
sys.path.insert(0, os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"))
import numpy as np, faiss
from scipy.optimize import linear_sum_assignment
from faiss_e_means import NumpyEmeans
faiss.omp_set_num_threads(int(TH))
A = pickle.load(open(sys.argv[1], "rb")); out = sys.argv[2]; S = 0.08
spk_names = sorted({s for a in A for s in a["speakers"]}); SID = {s: i for i, s in enumerate(spk_names)}; P = len(spk_names)
# reference frames (global ids) and hypothesis local labels
REF, HYP = [], []
for a in A:
    n = len(a["lab"]); r = [[] for _ in range(n)]
    for s, e, l in a["ref"]:
        for f in range(max(0, int(np.ceil(s / S - 0.5))), min(n, int(np.floor(e / S - 0.5)) + 1)): r[f].append(SID[l])
    REF.append(r); HYP.append(a["lab"])
def units(L):
    X, owner, w = [], [], []
    for si, a in enumerate(A):
        E = a["emb"].astype(np.float32); lab = a["lab"]; n = len(lab); f = 0
        while f < n:
            if len(lab[f]) == 1:
                g = lab[f][0]; j = f
                while j < n and lab[j] == [g]: j += 1
                for b in range(f, j, L):
                    e = min(j, b + L)
                    if e - b >= max(1, L // 2): X.append(E[b:e].mean(0)); owner.append((si, g)); w.append(e - b)
                f = j
            else: f += 1
    X = np.asarray(X, np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9; return X, owner, np.asarray(w)
def centroids():
    X, owner, w = [], [], []
    for si, a in enumerate(A):
        E = a["emb"].astype(np.float32)
        for g in sorted({x for l in a["lab"] for x in l}):
            m = [f for f, l in enumerate(a["lab"]) if l == [g]] or [f for f, l in enumerate(a["lab"]) if g in l]
            X.append(E[m].mean(0)); owner.append((si, g)); w.append(len(m))
    X = np.asarray(X, np.float32); X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9; return X, owner, np.asarray(w)
def sloss(X, C):
    C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12); idx = faiss.IndexFlatIP(C.shape[1]); idx.add(C.astype(np.float32)); D, I = idx.search(X, 1)
    return float(np.mean(2 - 2 * D[:, 0])), I[:, 0]
CX, COWN, _ = None, None, None
def global_map(owner, assign, w, C=None):
    votes = {}
    for o, c, ww in zip(owner, assign, w): votes.setdefault(o, {}); votes[o][int(c)] = votes[o].get(int(c), 0) + int(ww)
    g = {o: max(v, key=v.get) for o, v in votes.items()}
    if C is not None:                                   # local speakers without solo units: nearest global centroid of their mean embedding
        miss = [i for i, o in enumerate(COWN) if o not in g]
        if miss:
            Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12); I = (CX[miss] @ Cn.T).argmax(1)
            for i, c in zip(miss, I): g[COWN[i]] = int(c)
    return g
def der(gmap=None):
    """gmap None -> per-session optimal mapping (perfect linking); else one global mapping over the archive"""
    tot = miss = fa = conf = 0
    if gmap is None:
        for si, (r, h) in enumerate(zip(REF, HYP)):
            rs = sorted({x for l in r for x in l}); hs = sorted({x for l in h for x in l}); M = np.zeros((len(hs), len(rs)))
            for rl, hl in zip(r, h):
                for x in hl:
                    for y in rl: M[hs.index(x), rs.index(y)] += 1
            mp_ = {hs[i]: rs[j] for i, j in zip(*linear_sum_assignment(-M))} if M.size else {}
            for rl, hl in zip(r, h):
                nr, nh = len(rl), len(hl); c = sum(1 for x in hl if mp_.get(x) in rl); tot += nr; miss += max(0, nr - nh); fa += max(0, nh - nr); conf += min(nr, nh) - c
        return 100 * (miss + fa + conf) / tot
    H = sorted(set(gmap.values())); hi = {c: i for i, c in enumerate(H)}; M = np.zeros((len(H), P))
    for si, (r, h) in enumerate(zip(REF, HYP)):
        for rl, hl in zip(r, h):
            for x in hl:
                for y in rl: M[hi[gmap[(si, x)]], y] += 1
    mp_ = {H[i]: j for i, j in zip(*linear_sum_assignment(-M))}
    for si, (r, h) in enumerate(zip(REF, HYP)):
        for rl, hl in zip(r, h):
            nr, nh = len(rl), len(hl); c = sum(1 for x in hl if mp_.get(gmap[(si, x)], -1) in rl); tot += nr; miss += max(0, nr - nh); fa += max(0, nh - nr); conf += min(nr, nh) - c
    return 100 * (miss + fa + conf) / tot
res = {"P": P, "sessions": len(A), "hours": sum(a["dur"] for a in A) / 3600, "der_session": der(), "runs": []}
print(f"archive: {len(A)} sessions, {res['hours']:.1f} h, {P} speakers, per-session DER (perfect linking) {res['der_session']:.2f}", flush=True)
def run(unit_name, X, owner, w, method, passes, seed=1, k=None):
    k = k or P
    t0 = time.perf_counter()
    if method == "e-means": C, _ = NumpyEmeans(X.shape[1], k, nepochs=passes, spherical=True, seed=seed).train(X)
    elif method == "k-means++":
        from sklearn.cluster import KMeans
        km = KMeans(k, init="k-means++", n_init=1, max_iter=passes, tol=0, random_state=seed, algorithm="lloyd").fit(X); C = km.cluster_centers_.astype(np.float32)
    elif method == "mini-batch":
        from sklearn.cluster import MiniBatchKMeans
        km = MiniBatchKMeans(k, init="random", n_init=1, max_iter=passes, batch_size=4096, random_state=seed, max_no_improvement=None, tol=0).fit(X); C = km.cluster_centers_.astype(np.float32)
    else: km = faiss.Kmeans(X.shape[1], k, niter=passes, nredo=1, spherical=True, seed=seed, verbose=False, max_points_per_centroid=10 ** 7); km.train(X); C = km.centroids
    dt = time.perf_counter() - t0; L, I = sloss(X, C); d = der(global_map(owner, I, w, C))
    r = {"unit": unit_name, "n": len(X), "method": method, "passes": passes, "seed": seed, "k": k, "time_s": dt, "loss": L, "der": d}; res["runs"].append(r)
    print(f"{unit_name:10s} n={len(X):8d} k={k} s{seed} {method:10s} {passes:3d}  {dt:7.2f}s  loss {L:.4f}  archive DER {d:6.2f}", flush=True); json.dump(res, open(out, "w"), indent=1)
MODE = os.environ.get("MODE", "main")
CX, COWN, _ = centroids()
if MODE == "extra":
    res["runs"] = []
    for unit_name, (X, owner, w) in (("seg0.96s", units(12)), ("frame80ms", units(1))):
        for seed in (2, 3):
            for method, p_ in (("e-means", 1), ("e-means", 2), ("e-means", 5), ("Lloyd", 5), ("Lloyd", 25)): run(unit_name, X, owner, w, method, p_, seed)
        for method, p_ in (("mini-batch", 1), ("mini-batch", 5)): run(unit_name, X, owner, w, method, p_)
        if unit_name == "seg0.96s":
            for p_ in (1, 5, 25): run(unit_name, X, owner, w, "k-means++", p_)
        for kf in (0.8, 1.25):
            for method, p_ in (("e-means", 2), ("Lloyd", 25)): run(unit_name, X, owner, w, method, p_, 1, int(round(kf * P)))
    print("done"); sys.exit()
for unit_name, (X, owner, w) in (("centroid", (CX, COWN, _)), ("seg0.96s", units(12)), ("frame80ms", units(1))):
    if unit_name == "centroid":
        from scipy.cluster.hierarchy import linkage, fcluster
        t0 = time.perf_counter(); Z = linkage(X, method="average", metric="cosine"); lab = fcluster(Z, P, criterion="maxclust"); dt = time.perf_counter() - t0
        d = der(global_map(owner, lab, w)); res["runs"].append({"unit": unit_name, "n": len(X), "method": "AHC", "passes": 0, "time_s": dt, "loss": None, "der": d})
        print(f"{unit_name:10s} n={len(X):8d} AHC (average)   {dt:7.2f}s  archive DER {d:6.2f}", flush=True)
    for method, plist in (("e-means", (1, 2, 5)), ("Lloyd", (1, 2, 5, 10, 25))):
        for p_ in plist: run(unit_name, X, owner, w, method, p_)
print("done")
