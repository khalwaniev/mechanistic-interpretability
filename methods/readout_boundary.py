"""Descriptive readout-space geometry from already audited depth forwards.
No new model evaluations: affine extension of observed logits, NOT a neural scaling intervention.
"""
import argparse, hashlib, json, math, statistics
from pathlib import Path

def require(ok,msg):
    if not ok: raise ValueError(msg)

def interval(clean,patched,donor):
    require(len(clean)==len(patched)==255 and all(math.isfinite(v) for v in clean+patched),'invalid menu logits')
    low,high=0.,math.inf; binding=None
    for j in range(255):
        if j==donor:continue
        a=clean[donor]-clean[j]
        b=(patched[donor]-patched[j])-a
        # strict inequality a + t*b > 0
        if b>0:
            threshold=-a/b
            if threshold>low: low,binding=threshold,j
        elif b<0: high=min(high,-a/b)
        elif a<=0:return None,None,None
    if high<=low:return None,None,None
    return low,(None if math.isinf(high) else high),binding

def evaluate(audit,ledger,manifest):
    require(audit['attempted']==audit['completed']==285 and audit['npz_verified']==199,'depth audit scope')
    rec={}
    for row in ledger:
        if row['kind']=='complete' and row['stage']=='confirmation':
            require(row['identity'] not in rec,'duplicate completion');rec[row['identity']]=row['raw_logits']
    require(len(rec)==272,'confirmation completeness')
    labels={(c['seed'],s['label']):s['sign'] for c in manifest['cases'] for s in c['scenes'] if s['arm']=='main'}
    out=[];seen=set()
    for r in audit['rows']:
        seed,site,direction=r['seed'],r['depth'],r['donor_sign']; key=(seed,site,direction)
        require(key not in seen,'duplicate row');seen.add(key)
        donor=4 if direction==1 else 3;recipient=3 if direction==1 else 4
        rs=labels[seed,'hold ArrowLeft' if direction==1 else 'hold ArrowRight']
        c=rec[f'{seed}:{rs}:main:clean'];s=rec[f'{seed}:{rs}:main:{site}:self'];p=rec[f'{seed}:{rs}:main:{site}:target']
        require(c==s and max(range(255),key=c.__getitem__)==recipient,'clean/self parity or eligibility')
        comp=max((j for j in range(255) if j!=donor),key=p.__getitem__)
        transfer=p[donor]>p[comp];require(transfer==bool(r['donor_flips']['target']),'recorded transfer mismatch')
        low,high,binding=interval(c,p,donor)
        slope=(p[donor]-p[recipient])-(c[donor]-c[recipient])
        binary_entry=(c[recipient]-c[donor])/slope if slope>0 else None
        no_entry_reason=("nonclosing_recipient_gap" if binary_entry is None else "other_action_constraint") if low is None else None
        require((low is not None and low<1 and (high is None or high>1))==transfer,'affine membership mismatch')
        out.append(dict(seed=seed,site=site,donor_direction='right' if direction==1 else 'left',target_transfer=transfer,donor_rank=1+sum(v>p[donor] for v in p),strongest_competitor_is_clean_winner=comp==recipient,affine_entry=low,affine_exit=high,binary_entry=binary_entry,no_entry_reason=no_entry_reason,entry_bound_is_clean_winner=binding==recipient))
    require(len(out)==48 and seen=={(i,l,s) for i in range(301,309) for l in (47,55,63) for s in (-1,1)},'missing fixed rows')
    groups={}
    for l in (47,55,63):
        for d in ('left','right','both'):
            rows=[r for r in out if r['site']==l and (d=='both' or r['donor_direction']==d)];ent=[r['affine_entry'] for r in rows if r['affine_entry'] is not None]
            groups[f'{l}:{d}']=dict(n=len(rows),rank_two=sum(r['donor_rank']==2 for r in rows),clean_winner_strongest_competitor=sum(r['strongest_competitor_is_clean_winner'] for r in rows),transfers=sum(r['target_transfer'] for r in rows),affine_feasible=len(ent),affine_entry_median=statistics.median(ent) if ent else None,affine_entry_min=min(ent) if ent else None,affine_entry_max=max(ent) if ent else None,entry_bound_clean_winner=sum(r['entry_bound_is_clean_winner'] for r in rows),nonclosing_recipient_gap=sum(r['no_entry_reason']=='nonclosing_recipient_gap' for r in rows),other_action_constraint=sum(r['no_entry_reason']=='other_action_constraint' for r in rows))
    return dict(scope='Exploratory arithmetic on observed 255 logits. t=0 clean, t=1 actual patch; t>1 untested affine extrapolation, not model behavior or a proposed activation scale.',groups=groups,rows=out)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audit',type=Path,required=True);p.add_argument('--ledger',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    x=evaluate(json.loads(a.audit.read_text()),[json.loads(line) for line in a.ledger.read_text().splitlines()],json.loads(a.manifest.read_text()));x['ledger_sha256']=hashlib.sha256(a.ledger.read_bytes()).hexdigest();a.out.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');print(json.dumps(x['groups'],indent=2))
