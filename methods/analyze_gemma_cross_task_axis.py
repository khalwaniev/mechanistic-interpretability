"""Exploratory CPU reanalysis of the already audited Gemma breadth capture.
No model calls, no fitting on semantic test cases, no action-margin/causal claim.
"""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

LEDGER="b06958abbe37d2532afac3ca6194a0178eaf010e130133a0a15f10ab83800e3e"
MANIFEST="7666dbe3ef1093f77fc5036dfd8801dbcee8f2b755addee8dc53a73b9d184c3b"
SITES=(15,30,45)
def sha(b):return hashlib.sha256(b).hexdigest()
def need(x,m):
    if not x:raise ValueError(m)
def sign(k):
    need(k in ("ArrowLeft","ArrowRight"),"key")
    return 1 if k=="ArrowRight" else -1
def analyze(p):
    p=Path(p);ledger=(p/"ledger.jsonl").read_bytes();manifest=(p/"manifest.json").read_bytes()
    frozen=(p.parent/"gemma_breadth_retry_code"/"breadth_manifest.json").read_bytes()
    need(sha(ledger)==LEDGER and sha(frozen)==MANIFEST and json.loads(frozen)==json.loads(manifest),"exact prior independently audited input")
    rows=json.loads(manifest)["rows"];labels={(r["category"],r["origin"],c["arm"]):c["expected_physical_key"].split()[-1] for r in rows for c in r["conditions"]}
    obs={}
    for line in ledger.splitlines():
        e=json.loads(line)
        if e["kind"]!="request_complete" or not e["request"].startswith("screen:"):continue
        r=e["observation"];k=(r["category"],r["origin"],r["arm"])
        need(k not in obs and r["vector_file"]=="vectors/"+sha(e["request"].encode())+".npz","duplicate or vector identity")
        with np.load(p/r["vector_file"],allow_pickle=False) as z:
            need({n:sha(z[n].tobytes()) for n in z.files}==r["array_hashes"],"array digest")
            v={s:z[f"block_{s}"].astype(np.float64) for s in SITES}
        need(all(x.shape==(5376,) and np.isfinite(x).all() for x in v.values()),"vector contract")
        obs[k]=(r["params"]["key"],v)
    need(set(obs)==set(labels) and len(obs)==72,"screen census")
    tr=[k for k in labels if k[0]=="action_native_policy"]
    te=[k for k in labels if k[0]=="semantic_decision"]
    torig=sorted({k[1] for k in tr});eorig=sorted({k[1] for k in te})
    need(len(tr)==len(te)==24 and len(torig)==len(eorig)==6 and not set(torig)&set(eorig),"disjoint category and origin groups")
    need(all(obs[k][0]==labels[k] for k in tr),"explicit-intent direction competence")
    stats={}
    for s in SITES:
        diffs=[]
        for o in torig:
            group=[k for k in tr if k[1]==o]
            need(sorted(sign(labels[k]) for k in group)==[-1,-1,1,1],"balanced explicit intent")
            diffs.append(sum(obs[k][1][s]*sign(labels[k]) for k in group)/2)
        w=np.mean(diffs,axis=0);n=np.linalg.norm(w);need(n>0,"nonzero axis");w/=n
        out=[]
        for o in eorig:
            group=[k for k in te if k[1]==o];g={(k[2][-1],labels[k]):k for k in group}
            need(set(g)=={(a,b) for a in ("a","b") for b in ("ArrowLeft","ArrowRight")},"crossed semantic design")
            need(all(obs[g["a",x]][0]==x for x in ("ArrowLeft","ArrowRight")) and all(obs[g["b",x]][0]=="ArrowLeft" for x in ("ArrowLeft","ArrowRight")),"observed failure pattern changed")
            scores={k:float(obs[v][1][s]@w) for k,v in g.items()}
            nr,nl,rr,rl=(scores[x] for x in (("a","ArrowRight"),("a","ArrowLeft"),("b","ArrowRight"),("b","ArrowLeft")))
            out.append(dict(origin=o,normal_right_meaning=g["a","ArrowRight"][2].split("_")[1],right_shift=rr-nr,left_shift=rl-nl,interaction=(rr-nr)-(rl-nl),normal_right_minus_left=nr-nl,reversed_right_minus_left=rr-rl))
        fields=("right_shift","left_shift","interaction","normal_right_minus_left","reversed_right_minus_left")
        def summary(a):
            return {k:dict(mean=float(np.mean([r[k] for r in a])),positive=sum(r[k]>0 for r in a),negative=sum(r[k]<0 for r in a),n=len(a)) for k in fields}
        stats[str(s)]=dict(axis_norm_before_normalization=float(n),overall=summary(out),by_mapping_assignment={x:summary([r for r in out if r["normal_right_meaning"]==x]) for x in ("a","b")},rows=out)
    return dict(scope="Exploratory direction-only cross-task projection; original tap-vs-hold primary result unchanged. No causal or native claim.",ledger_sha256=LEDGER,manifest_sha256=MANIFEST,verified_screen_vectors=72,training_origins=torig,semantic_test_origins=eorig,sites=stats,limitations=["All source cases are synthetic DEV; analysis selected after observing behavioral failure.","Axis trained only on explicit-intent category and not calibrated as a classifier or a logit margin.","Meaning and prompt wording co-vary with mapping; two three-origin subgroups differ.","Neither representation nor directional projection establishes natural causal use."])
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--evidence",type=Path,required=True);ap.add_argument("--out",type=Path,required=True);a=ap.parse_args()
    r=analyze(a.evidence)
    with a.out.open("x") as f:json.dump(r,f,indent=2)
    print(json.dumps({s:x["overall"] for s,x in r["sites"].items()},indent=2))
