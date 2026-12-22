"""cache/libri_dense.pkl: 6 sixty-minute LibriSpeech-OpenSpk 'meetings', K in {12,16,20} (2 each), ALL speakers present from the start, short turns
(one 2-4 s excerpt of an utterance, random speaker != previous, pauses 0.1-0.4 s).  Excerpts are cut at random offsets, so the pool of an utterance can be reused."""
import glob, os, pickle, numpy as np, soundfile as sf
rng = np.random.default_rng(9500); base = os.environ.get("LIBRISPEECH_TEST_CLEAN", "./data/LibriSpeech/test-clean"); U = {}
for sd in sorted(glob.glob(base + "/*")):
    u = [f for tf in glob.glob(sd + "/*/*.trans.txt") for f in sorted(glob.glob(os.path.dirname(tf) + "/*.flac"))]
    if len(u) >= 20: U[os.path.basename(sd)] = u
spk = sorted(U); DUR = 3700; out = []; cache = {}
def load(f):
    if f not in cache: w, sr = sf.read(f); cache[f] = (w.mean(1) if w.ndim > 1 else w).astype(np.float32)
    return cache[f]
for K in (12, 16, 20):
    for trial in range(2):
        ch = rng.choice(spk, K, replace=False).tolist(); wav = []; ref = []; t = 0.0; last = None
        while t < DUR:
            s = ch[rng.integers(K)]
            if s == last: continue
            last = s; w = load(U[s][rng.integers(len(U[s]))]); n = int(rng.uniform(2, 4) * 16000)
            if len(w) > n: o = rng.integers(len(w) - n + 1); w = w[o:o + n]
            ref.append((t, t + len(w) / 16000, s)); wav.append(w); t += len(w) / 16000
            p = float(rng.uniform(.1, .4)); wav.append(np.zeros(int(p * 16000), np.float32)); t += p
        out.append({"ds": "libri_dense", "id": f"libdense_K{K}_t{trial}", "gt_k": K, "wav": np.concatenate(wav), "ref": ref, "word_info": None})
        print(out[-1]["id"], round(t / 60, 1), "min", len({r[2] for r in ref}), "speakers", flush=True); cache.clear()
pickle.dump(out, open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/libri_dense.pkl"), "wb"))
