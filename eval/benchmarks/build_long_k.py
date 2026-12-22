"""(1) cache/libri_k20.pkl: LibriSpeech-OpenSpk conversations with K in {14,16,18,20} speakers (5 each, unseen seed 9300).
(2) cache/icsi_long.pkl: 5 'meeting days', each three consecutive ICSI test meetings joined with 2 s of silence. ICSI speaker ids are
global (the same research group meets repeatedly), so the reference keeps one identity per person across the whole recording."""
import os, sys, pickle
os.environ.setdefault("HF_HUB_OFFLINE", "1"); sys.path.insert(0, os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, run_all_experiments as R, data_sources
items = R.build_librispeech_openspk_benchmark(seed=9300, trials=5, Ks=(14, 16, 18, 20)); out = []
for it in items:
    out.append({"ds": "libri_k20", "id": it["id"], "gt_k": it["K"], "wav": it["wav"], "ref": list(zip(it["timestamps_start"], it["timestamps_end"], it["speakers"])),
                "word_info": (it["words"], it["word_starts"], it["word_ends"], it["word_speakers"])})
pickle.dump(out, open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/libri_k20.pkl"), "wb")); print("libri_k20", len(out), "sessions, mean", round(np.mean([len(o["wav"]) for o in out]) / 16000 / 60, 1), "min")
full = [d for d in data_sources.load("full") if d["ds"] == "icsi"]; days = []
for g in range(5):
    parts = full[3 * g: 3 * g + 3]; wav, ref, off = [], [], 0.0
    for p in parts:
        wav += [p["wav"].astype(np.float32), np.zeros(32000, np.float32)]; ref += [(s + off, e + off, l) for s, e, l in p["ref"]]; off += len(p["wav"]) / 16000 + 2.0
    w = np.concatenate(wav); days.append({"ds": "icsi_long", "id": f"icsi_day{g}", "gt_k": len({l for _, _, l in ref}), "wav": w, "ref": ref, "word_info": None, "parts": [p["id"] for p in parts]})
    print(days[-1]["id"], round(len(w) / 16000 / 60), "min", days[-1]["gt_k"], "speakers", days[-1]["parts"], flush=True)
pickle.dump(days, open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/icsi_long.pkl"), "wb"))
