import sys, pickle; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from harness import *
from pyannote.core import Annotation, Segment
D=load(); hyps=pickle.load(open("../cache/pya_hyp.pkl","rb"))
res=pickle.load(open("final_res.pkl","rb"))
r={}
for i,(d,h) in enumerate(zip(D,hyps)):
    hyp=Annotation()
    for s,e,l in h: hyp[Segment(s,e),l]=l
    hyp=hyp.support(collar=0.16)
    r[i]=score_diarization(ref_ann(d),hyp,collar=0.25)
res["pyannote3.1"]=r; pickle.dump(res,open("final_res.pkl","wb"))
names=["Sortformer4","Nemotron8","LeaderFollower","Sculley","Lloyd25","pyannote3.1","Ours80","v2@80","v3@160","v3@80"]
for scope in ("all","held"):
    print("=== scope:",scope,"  (DER / SCA / MAE)")
    for n in names:
        print(fmt(summarize(res[n],n),n,(scope,)))
