"""Benchmark of the LIVE streaming pipeline (official Nemotron streaming API + causal embeddings + bounded-window online slot e-means).
Audio is fed in 100 ms chunks like the live server, as fast as possible. Reports FINAL labels (after the revision horizon) and PROVISIONAL labels.
usage: bench_streaming.py <mode> <out.json> <gpus,comma> <procs_per_gpu> [--src feats|full|libri_ext] [--ld '{"window_s":30}'] [--nobase] [--seed N]"""
import os, sys, json, time, argparse, multiprocessing as mp
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("out"); ap.add_argument("gpus"); ap.add_argument("ppg", type=int)
ap.add_argument("--src", default="feats"); ap.add_argument("--ld", default="{}"); ap.add_argument("--nobase", action="store_true"); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--dia", default="{}"); ap.add_argument("--prefix", default=""); ap.add_argument("--trace", action="store_true"); ap.add_argument("--maxsec", type=float, default=0); ap.add_argument("--ids", default="")
A = ap.parse_args(); gpus = [int(g) for g in A.gpus.split(",")]; LD = json.loads(A.ld); DIA = json.loads(A.dia); PREF = [float(x) for x in A.prefix.split(",") if x]
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src")); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, data_sources
ITEMS = data_sources.load(A.src); ITEMS = [d for d in ITEMS if not A.ids or d["id"] in A.ids.split(",")]; G = {}
def init():
    wid = mp.current_process()._identity[0] - 1; os.environ["CUDA_VISIBLE_DEVICES"] = str(gpus[wid % len(gpus)]); os.nice(15)
    from functools import partial
    from pipeline_eval import DualStreamSpeechLLMAcousticEngine
    from nemotron_ref.processing_nemotron3_diarization import Nemotron3DiarizationProcessor
    from clustering_methods import OfficialEMeansSlotDiarizer
    from live_pipeline import LiveNemotron, LiveResNet, LiveSession
    eng = DualStreamSpeechLLMAcousticEngine(device="cuda"); proc = Nemotron3DiarizationProcessor(feature_extractor=eng.fe, subsampling_factor=8, streaming_mode=A.mode)
    G.update(eng=eng, mk=lambda: LiveSession(LiveNemotron(eng.nemotron, proc, "cuda", A.mode), LiveResNet(eng), partial(OfficialEMeansSlotDiarizer, **{"n_init": 1, "seed": A.seed, **DIA}), A.mode, **LD))
def _legacy_annotation(frames):
    from pyannote.core import Annotation, Segment
    hyp = Annotation()
    for t, labs in enumerate(frames):
        for lab in labs: hyp[Segment(t * 0.08, (t + 1) * 0.08)] = f"spk_{lab}"   # default track: simultaneous speakers overwrite each other
    return hyp.support(collar=0.16)
def score(d, frames):
    from pipeline_eval import frames_to_annotation, score_diarization, evaluate_word_speaker_attribution
    from pyannote.core import Annotation, Segment
    ref = Annotation(); [ref.__setitem__(Segment(s, e), l) for s, e, l in d["ref"]]
    sc = score_diarization(ref, frames_to_annotation(frames, stride_sec=0.08, collar_support=0.16), collar=0.25)
    sc["DER_legacy"] = score_diarization(ref, _legacy_annotation(frames), collar=0.25)["DER"]   # pre-fix (track-overwriting) conversion, kept only to verify the rerun reproduces the old runs
    if d["word_info"] is not None and len(d["word_info"][0]) > 0: sc.update(evaluate_word_speaker_attribution(*d["word_info"], frames, stride_sec=0.08))
    return sc
def score_prefix(d, frames, T):
    from pipeline_eval import frames_to_annotation, score_diarization
    from pyannote.core import Annotation, Segment
    ref = Annotation(); [ref.__setitem__(Segment(s, e), l) for s, e, l in d["ref"]]; ref = ref.crop(Segment(0, T))
    sc = score_diarization(ref, frames_to_annotation(frames[:int(T / 0.08)], stride_sec=0.08, collar_support=0.16), collar=0.25)
    return {"DER": sc["DER"], "pred_k": sc["pred_k"], "gt_k": sc["gt_k"]}
def run(i):
    d = ITEMS[i]; wav = d["wav"][: int(A.maxsec * 16000)] if A.maxsec else d["wav"]; sess = G["mk"](); trace = []; pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes(); prov = {}; t0 = time.perf_counter(); procs = []
    for k in range(0, len(pcm), 3200):
        for m in sess.feed(pcm[k:k + 3200]):
            procs.append(m["proc_ms"])
            if A.trace: trace.append((m["audio_t"], m["proc_ms"], m.get("refit_ms", 0)))
            for f, x, y, labs, mp_ in m["new"]: prov[f] = labs
    for m in sess.feed(None, flush=True):
        for f, x, y, labs, mp_ in m["new"]: prov[f] = labs
    wall = time.perf_counter() - t0; fin = sess.ld.cur; n = len(fin); dur = len(wav) / 16000; pf = [prov.get(f, []) for f in range(n)]
    row = {"i": i, "ds": d["ds"], "id": d["id"], "split": d["split"], "gt_k": d["gt_k"], "dur": dur, "wall": wall, "rtf": wall / dur, "proc_ms_mean": float(np.mean(procs)) if procs else 0,
           "refit_calls": sess.ld.dia.stat_calls, "trace": trace[::5] if A.trace else None, "final": score(d, fin), "prov": score(d, pf)}
    if not A.nobase:
        from pipeline_eval import fixed_head_to_frames
        from clustering_methods import OnlineLeaderFollowerDiarizer
        from run_all_experiments import fuse_contextual_embeddings
        P = np.asarray(sess.ld.probs[:n], np.float32); X = sess.ld.embedding(0, min(n, len(P)))
        lf_frames = OnlineLeaderFollowerDiarizer(cos_birth=0.48).fit_predict(fuse_contextual_embeddings(X, P[:len(X)]), P[:len(X)])[0]
        row["base"] = {"nem8": score(d, fixed_head_to_frames(P, 8)[0]), "nem4": score(d, fixed_head_to_frames(P, 4)[0]),
                       "lf": score(d, lf_frames)}
    if PREF:
        row["pref"] = {}
        for T in [t for t in PREF if t < dur - 30]:
            r_ = {"final": score_prefix(d, fin, T)}
            if not A.nobase: r_["nem8"] = score_prefix(d, fixed_head_to_frames(P, 8)[0], T); r_["lf"] = score_prefix(d, lf_frames, T)
            row["pref"][str(int(T))] = r_
    return row
if __name__ == "__main__":
    order = sorted(range(len(ITEMS)), key=lambda i: -len(ITEMS[i]["wav"])); t0 = time.time(); res = []
    with mp.get_context("fork").Pool(len(gpus) * A.ppg, initializer=init) as pool:
        for r in pool.imap_unordered(run, order):
            res.append(r); print(f"{len(res)}/{len(ITEMS)} {r['id'][:16]:16s} dur {r['dur']:5.0f}s rtf {r['rtf']:.2f} final DER {r['final']['DER']:5.1f} prov {r['prov']['DER']:5.1f} k {r['final']['pred_k']}/{r['gt_k']}  ({time.time()-t0:.0f}s)", flush=True)
            json.dump(res, open(A.out, "w"))
    print("done", time.time() - t0)
