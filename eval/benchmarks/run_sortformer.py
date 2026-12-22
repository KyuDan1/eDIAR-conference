"""Official NVIDIA Streaming Sortformer 4spk v2.1 (NeMo) on all cached sessions, scored exactly like the other methods.
 configs (model card): 'stream'  = low latency 1.04 s  (chunk 6, right 7, fifo 188, update 144, spkcache 188)
                       'offline' = very high latency 30.4 s (chunk 340, right 40, fifo 40, update 300, spkcache 188)
usage: run_sortformer.py <out.json> <gpu> <part> <nparts>"""
import os, sys, json, glob, time, pickle
out, gpu, part, nparts = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
os.environ["CUDA_VISIBLE_DEVICES"] = gpu; os.environ.setdefault("OMP_NUM_THREADS", "2")
sys.path.insert(0, os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "src"))
import numpy as np
from pyannote.core import Annotation, Segment
from pipeline_eval import score_diarization, evaluate_word_speaker_attribution
from nemo.collections.asr.models import SortformerEncLabelModel
CFG = {"stream": (6, 7, 188, 144, 188), "offline": (340, 40, 40, 300, 188)}
W = pickle.load(open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/wavs.pkl"), "rb")); F = pickle.load(open(os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/feats.pkl"), "rb"))
cnt = {}
for d in F: i = cnt.get(d["ds"], 0); cnt[d["ds"]] = i + 1; d["split"] = "dev" if i % 2 == 0 else "held"
nemo = glob.glob(os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub/models--nvidia--diar_streaming_sortformer_4spk-v2.1/snapshots/*/*.nemo"))[0]
m = SortformerEncLabelModel.restore_from(nemo, map_location="cuda", strict=False); m.eval(); sm = m.sortformer_modules
def parse(seg):
    r = []
    for s in seg:
        a, b, l = s.split(); r.append((float(a), float(b), l))
    return r
def frames_of(segs, n):
    lab = [[] for _ in range(n)]; spk = {l: i for i, l in enumerate(sorted({l for _, _, l in segs}))}
    for s, e, l in segs:
        for f in range(max(0, int(np.ceil(s / 0.08 - 0.5))), min(n, int(np.floor(e / 0.08 - 0.5)) + 1)): lab[f].append(spk[l])
    return lab
res = []; t0 = time.time()
for i in [k for k in range(len(W)) if k % nparts == part]:
    ds, sid, wav = W[i]; d = F[i]; row = {"i": i, "ds": d["ds"], "id": d["id"], "split": d["split"], "gt_k": d["gt_k"], "dur": len(wav) / 16000}
    ref = Annotation(); [ref.__setitem__(Segment(s, e), l) for s, e, l in d["ref"]]
    for name, (c, r, fi, up, cache) in CFG.items():
        sm.chunk_len, sm.chunk_right_context, sm.fifo_len, sm.spkcache_update_period, sm.spkcache_len = c, r, fi, up, cache; sm._check_streaming_parameters()
        t1 = time.time(); segs = parse(m.diarize(audio=[np.asarray(wav, np.float32)], batch_size=1, sample_rate=16000, verbose=False)[0]); el = time.time() - t1
        hyp = Annotation()
        for s, e, l in segs: hyp[Segment(s, e), l] = l
        sc = score_diarization(ref, hyp.support(collar=0.16), collar=0.25)
        if d["word_info"] is not None and len(d["word_info"][0]) > 0: sc.update(evaluate_word_speaker_attribution(*d["word_info"], frames_of(segs, int(len(wav) / 1280)), stride_sec=0.08))
        row[name] = sc; row[name + "_rtf"] = el / row["dur"]
    res.append(row); json.dump(res, open(out, "w"))
    print(f"{len(res)} {d['id'][:16]:16s} stream DER {row['stream']['DER']:5.1f} k {row['stream']['pred_k']}/{d['gt_k']} rtf {row['stream_rtf']:.2f} | offline DER {row['offline']['DER']:5.1f}  ({time.time()-t0:.0f}s)", flush=True)
print("done", time.time() - t0)
