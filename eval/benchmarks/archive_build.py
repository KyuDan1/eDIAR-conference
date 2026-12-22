"""Archive-scale speaker-linking benchmark built from VoxCeleb1 (1,251 speakers, not in the training data of the WeSpeaker model,
which was trained on VoxCeleb2). Every speaker appears in ROUNDS sessions; inside one session all of a speaker's turns come from ONE
YouTube video, and different sessions use different videos, so linking must cope with a change of channel and recording conditions.
Stage 1 (this script): build each session (6 speakers x 3 turns, turns <= 4.5 s, 0.12-0.28 s pauses, 0.35 s overlap every 7th turn),
extract Nemotron-3 posteriors + ResNet embeddings, run our per-session diarizer, store frame labels + embeddings.
usage: archive_build.py <out.pkl> <gpus,comma> <procs_per_gpu>"""
import os, sys, pickle, time, multiprocessing as mp
out, gpus, ppg = sys.argv[1], [int(g) for g in sys.argv[2].split(",")], int(sys.argv[3])
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"))
import numpy as np, soundfile as sf
ROOT = os.environ.get("VOXCELEB1_ROOT", "./data/voxceleb1"); ROUNDS, K, SR = 6, 6, 16000
def index():
    idx = {}
    for spk in sorted(os.listdir(ROOT)):
        vids = {}
        for v in sorted(os.listdir(f"{ROOT}/{spk}")):
            fs = sorted(f for f in os.listdir(f"{ROOT}/{spk}/{v}") if f.endswith(".wav"))
            if fs: vids[v] = [f"{ROOT}/{spk}/{v}/{f}" for f in fs]
        if vids: idx[spk] = vids
    return idx
def plan(idx, seed=4242):
    rng = np.random.default_rng(seed); spks = sorted(idx); vorder = {s: list(rng.permutation(sorted(idx[s]))) for s in spks}; sessions = []
    for r in range(ROUNDS):
        perm = list(rng.permutation(spks)); groups = [perm[i:i + K] for i in range(0, len(perm) - len(perm) % K, K)]
        for j, s in enumerate(perm[len(groups) * K:]): groups[j].append(s)          # leftovers -> 7-speaker sessions
        for g in groups:
            turns = []
            for s in g:
                v = vorder[s][r % len(vorder[s])]; fl = idx[s][v]; pick = rng.choice(len(fl), size=3, replace=len(fl) < 3); turns += [(s, v, fl[p]) for p in pick]
            order = []
            for t in range(3): order += [x for x in rng.permutation([i for i in range(len(turns)) if i % 3 == t])]
            sessions.append({"id": f"arc_r{r}_{len(sessions)}", "round": r, "speakers": list(g), "turns": [turns[i] for i in order], "seed": int(rng.integers(1 << 30))})
    return sessions
def render(sess):
    rng = np.random.default_rng(sess["seed"]); wav = np.zeros(int(len(sess["turns"]) * 5.5 * SR), np.float32); pos = int(0.2 * SR); ref = []
    for t, (s, v, f) in enumerate(sess["turns"]):
        w, sr = sf.read(f, dtype="float32"); w = (w.mean(1) if w.ndim > 1 else w)[: int(4.5 * SR)]
        if t > 0 and t % 7 == 0: pos = max(0, pos - int(0.35 * SR))
        elif t > 0: pos += int(rng.uniform(0.12, 0.28) * SR)
        end = pos + len(w)
        if end > len(wav): wav = np.pad(wav, (0, end - len(wav) + SR))
        wav[pos:end] += w; ref.append((pos / SR, end / SR, s)); pos = end
    return wav[: pos + int(0.3 * SR)], ref
G = {}
def init():
    wid = mp.current_process()._identity[0] - 1; os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[wid % len(gpus)]); os.nice(10)
    from pipeline_eval import DualStreamSpeechLLMAcousticEngine
    G["eng"] = DualStreamSpeechLLMAcousticEngine(device="cuda")
def work(sess):
    from pipeline_eval import frames_to_annotation, score_diarization
    from clustering_methods import OfficialEMeansSlotDiarizer
    from pyannote.core import Annotation, Segment
    wav, ref = render(sess); eng = G["eng"]; fmap, probs, _ = eng.extract_base_80ms(wav); e, p = eng.pool_at_stride(fmap, probs, stride_ms=80)
    n = min(len(e), len(p)); e, p = e[:n].astype("float32"), p[:n].astype("float32")
    lab = OfficialEMeansSlotDiarizer(stride_ms=80).fit_predict(e, p)[0]
    R = Annotation(); [R.__setitem__(Segment(a, b), l) for a, b, l in ref]
    sc = score_diarization(R, frames_to_annotation(lab, stride_sec=0.08, collar_support=0.16), collar=0.25)
    return {"id": sess["id"], "round": sess["round"], "speakers": sess["speakers"], "videos": sorted({(s, v) for s, v, _ in sess["turns"]}), "ref": ref,
            "lab": [list(map(int, l)) for l in lab], "emb": e.astype("float16"), "dur": len(wav) / SR, "der_local": sc["DER"], "pred_k": sc["pred_k"]}
if __name__ == "__main__":
    t0 = time.time(); idx = index(); S = plan(idx); print("speakers", len(idx), "sessions", len(S), f"({time.time() - t0:.0f}s)", flush=True); res = []
    with mp.get_context("spawn").Pool(len(gpus) * ppg, initializer=init) as pool:
        for r in pool.imap_unordered(work, S, chunksize=2):
            res.append(r)
            if len(res) % 50 == 0: print(len(res), f"mean local DER {np.mean([x['der_local'] for x in res]):.1f}  hours {sum(x['dur'] for x in res) / 3600:.1f}  ({time.time() - t0:.0f}s)", flush=True)
    pickle.dump(res, open(out, "wb")); print("done", len(res), f"{time.time() - t0:.0f}s")
