"""cache/libri_long.pkl: 6 one-hour LibriSpeech-OpenSpk 'meetings' with K in {12,16,20} speakers (2 each).  Speakers join gradually
(speaker j enters at j/K of the first 80 % of the meeting), a turn is 1-3 consecutive utterances of one active speaker, pauses 0.2-0.6 s.
Every utterance is used at most once.  Reference keeps one identity per speaker."""
import glob, os, pickle, numpy as np, soundfile as sf
rng = np.random.default_rng(9400); base = os.environ.get("LIBRISPEECH_TEST_CLEAN", "./data/LibriSpeech/test-clean"); U = {}
for sd in sorted(glob.glob(base + "/*")):
    u = [f for tf in glob.glob(sd + "/*/*.trans.txt") for f in sorted(glob.glob(os.path.dirname(tf) + "/*.flac"))]
    if len(u) >= 20: U[os.path.basename(sd)] = u
spk = sorted(U); DUR = 3600; out = []
for K in (12, 16, 20):
    for trial in range(2):
        ch = rng.choice(spk, K, replace=False).tolist(); pool = {s: list(rng.permutation(U[s])) for s in ch}
        join = [DUR * 0.8 * j / K for j in range(K)]; wav = []; ref = []; t = 0.0; last = None
        while t < DUR:
            act = [s for s, j in zip(ch, join) if j <= t and pool[s] and s != last] or [s for s, j in zip(ch, join) if j <= t and pool[s]]
            s = act[rng.integers(len(act))]; last = s
            for _ in range(rng.integers(1, 4)):
                if not pool[s]: break
                w, sr = sf.read(str(pool[s].pop())); w = (w.mean(1) if w.ndim > 1 else w).astype(np.float32); assert sr == 16000
                ref.append((t, t + len(w) / 16000, s)); wav.append(w); t += len(w) / 16000
                p = float(rng.uniform(.2, .6)); wav.append(np.zeros(int(p * 16000), np.float32)); t += p
        out.append({"ds": "libri_long", "id": f"liblong_K{K}_t{trial}", "gt_k": K, "wav": np.concatenate(wav), "ref": ref, "word_info": None})
        print(out[-1]["id"], round(t / 60, 1), "min", len({r[2] for r in ref}), "speakers", flush=True)
pickle.dump(out, open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/libri_long.pkl"), "wb"))
