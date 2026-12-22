"""Controlled many-speaker, overlap-rich synthetic conversations -> cache/overlap_syn.pkl
K in {6, 8, 10, 12} speakers x overlap level in {0, .25, .5, .75} (share of turns that start before the previous turn has ended) x 3 trials = 48 sessions.
Each session: 5 rounds of turns in random order (4.5 s max per turn), pauses 0.12-0.28 s, overlapping turns start 1.0-2.5 s before the previous one ends."""
import os, sys, glob, pickle
sys.path.insert(0, os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"))
import numpy as np, soundfile as sf
base = os.environ.get("LIBRISPEECH_TEST_CLEAN", "./data/LibriSpeech/test-clean")
utts = {}
for sd in sorted(glob.glob(base + "/*")):
    fl = sorted(glob.glob(sd + "/*/*.flac"))
    if len(fl) >= 8: utts[os.path.basename(sd)] = fl
spks = sorted(utts); rng = np.random.default_rng(9101); SR = 16000; out = []
for K in (6, 8, 10, 12):
    for p in (0.0, 0.25, 0.5, 0.75):
        for trial in range(3):
            chosen = rng.choice(spks, K, replace=False).tolist(); turns = []
            for r in range(5):
                for k in rng.permutation(K): turns.append(chosen[k])
            wav = np.zeros(int(len(turns) * 5.5 * SR), np.float32); pos = int(0.2 * SR); ref = []; cnt = {}
            for t, s in enumerate(turns):
                j = cnt.get(s, 0); cnt[s] = j + 1; w, sr = sf.read(utts[s][(j * 7 + trial) % len(utts[s])]); w = (w.mean(1) if w.ndim > 1 else w)[: int(4.5 * SR)].astype(np.float32)
                if t > 0 and rng.random() < p: pos = max(0, pos - int(rng.uniform(1.0, 2.5) * SR))
                elif t > 0: pos += int(rng.uniform(0.12, 0.28) * SR)
                end = pos + len(w)
                if end > len(wav): wav = np.pad(wav, (0, end - len(wav) + SR))
                wav[pos:end] += w; ref.append((pos / SR, end / SR, s)); pos = end
            wav = wav[: pos + int(0.3 * SR)]
            from pyannote.core import Annotation, Segment
            a = Annotation(); [a.__setitem__(Segment(s, e), l) for s, e, l in ref]; ov = a.get_overlap().duration() / a.get_timeline().support().duration()
            out.append({"ds": "overlap_syn", "id": f"ovl_K{K}_p{int(p * 100)}_t{trial}", "gt_k": K, "wav": wav, "ref": ref, "word_info": None, "K": K, "p": p, "overlap": ov})
            print(out[-1]["id"], round(len(wav) / SR), "s overlap %.1f%%" % (100 * ov), flush=True)
pickle.dump(out, open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/overlap_syn.pkl"), "wb")); print("sessions", len(out))
