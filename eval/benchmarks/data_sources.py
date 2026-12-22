import os
"""Uniform access to the evaluation sets. every item: dict(ds, id, gt_k, split, wav, ref=[(s,e,spk)], word_info)
 feats    : the 93 benchmark sessions as used in the paper tables (VoxConverse/AMI/ICSI truncated to 420-480 s)
 full     : the same VoxConverse/AMI/ICSI sessions WITHOUT truncation
 libri_ext: 60 new LibriSpeech-OpenSpk conversations (unseen seed); split = 'new'"""
import pickle
R = os.path.join(os.environ.get("EDIAR_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "cache/")
def _split(items):
    cnt = {}
    for d in items:
        i = cnt.get(d["ds"], 0); cnt[d["ds"]] = i + 1; d["split"] = "dev" if i % 2 == 0 else "held"
    return items
def load(name):
    if name == "feats":
        W = pickle.load(open(R + "wavs.pkl", "rb")); F = pickle.load(open(R + "feats.pkl", "rb"))
        return _split([{"ds": f["ds"], "id": f["id"], "gt_k": f["gt_k"], "wav": w[2], "ref": f["ref"], "word_info": f["word_info"]} for w, f in zip(W, F)])
    if name == "full": return _split(pickle.load(open(R + "wavs_full.pkl", "rb")))
    if name == "libri_ext":
        items = pickle.load(open(R + "libri_ext.pkl", "rb"))
        for d in items: d["split"] = "new"
        return items
    if name in ("libri_k20", "icsi_long", "libri_long", "libri_dense"):
        items = pickle.load(open(R + name + ".pkl", "rb"))
        for d in items: d["split"] = "new"
        return items
    if name == "overlap_syn":
        items = pickle.load(open(R + "overlap_syn.pkl", "rb"))
        for d in items: d["split"] = "new"
        return items
    raise ValueError(name)
