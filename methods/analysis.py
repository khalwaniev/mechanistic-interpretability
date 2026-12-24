"""Frozen paired analysis; never loads a model. All missing/invalid assignments fail closed."""
import numpy as np

LEFT, RIGHT = 3, 4
ARMS = ("self", "target", "nuisance", "rand_plus", "rand_minus")

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def stats(raw, temperature):
    z = np.asarray(raw, dtype=np.float64)
    require(z.shape == (255,) and np.isfinite(z).all(), "invalid logits")
    require(np.isfinite(temperature) and temperature > 0, "invalid temperature")
    q = z / temperature
    require(np.isfinite(q).all(), "nonfinite scaled logits")
    centered = q - q[0]
    p = np.exp(q - q.max()); p /= p.sum()
    nz = p > 0
    # Stable first-index tie break, exactly like the source max(range(...)).
    rank = np.argsort(-q, kind="stable")
    return dict(margin=float(q[RIGHT] - q[LEFT]), argmax=int(rank[0]),
                ranks=[int(np.where(rank == k)[0][0])+1 for k in (LEFT,RIGHT)],
                unrelated_mass=float(p[(np.arange(255)!=LEFT)&(np.arange(255)!=RIGHT)].sum()),
                entropy=float(-(p[nz]*np.log(p[nz])).sum()), centered=centered)

def parity(a, b, tolerance=0.02):
    return bool(a["argmax"] == b["argmax"] and
                abs(a["margin"]-b["margin"]) <= tolerance and
                np.max(np.abs(a["centered"]-b["centered"])) <= tolerance)

def label_idx(scene):
    return {"hold ArrowLeft": LEFT, "hold ArrowRight": RIGHT}[scene["label"]]

def sign_for(idx):
    return {LEFT:-1, RIGHT:1}[idx]

def clean_report(cases, clean, partition):
    expected = {(c["seed"], s["sign"], s["arm"]) for c in cases for s in c["scenes"]}
    require(set(clean) == expected, "missing or extra clean assignments")
    expected_seeds = list(range(101,109)) if partition == "dev" else list(range(201,225))
    require([c["seed"] for c in cases] == expected_seeds, "wrong partition or seed order")
    rows=[]
    for c in cases:
        primary=[]; nuisance=[]
        for scene in c["scenes"]:
            y=label_idx(scene); o=clean[c["seed"],scene["sign"],scene["arm"]]
            rec=dict(sign=scene["sign"], label=y, margin=o["margin"], argmax=o["argmax"], ranks=o["ranks"],
                     correct_sign=sign_for(y)*o["margin"]>0, correct_argmax=o["argmax"]==y)
            (primary if scene["arm"]=="main" else nuisance).append(rec)
        require(len(primary)==2 and len(nuisance)==2, "invalid geometry")
        rows.append(dict(seed=c["seed"], role=c["fixed_role"], style=c["style"],
                         signs=all(r["correct_sign"] for r in primary),
                         argmax=all(r["correct_argmax"] for r in primary),
                         nuisance=sum(r["correct_sign"] for r in nuisance),
                         primary=primary, outward=nuisance))
    def counts(rs):
        return dict(seeds=len(rs), signs=sum(r["signs"] for r in rs), argmax=sum(r["argmax"] for r in rs),
                    nuisance=sum(r["nuisance"] for r in rs))
    total=counts(rows)
    roles={role:counts([r for r in rows if r["role"]==role]) for role in ("player","goal")}
    styles={str(s):counts([r for r in rows if r["style"]==s]) for s in sorted(set(r["style"] for r in rows))}
    if partition=="dev":
        # Operational reading of "at least one correctly signed primary pair and valid same-label nuisance scenes":
        # one such pair with both outward signs correct within each role; retain all errors.
        passed=total["signs"]>=6 and total["argmax"]>=4 and all(
            any(r["role"]==role and r["signs"] and r["nuisance"]==2 for r in rows) for role in roles)
    else:
        passed=(total["signs"]>=18 and total["argmax"]>=12 and total["nuisance"]>=36 and
                all(v["seeds"]==12 and v["signs"]>=9 and v["argmax"]>=6 and v["nuisance"]>=18 for v in roles.values()))
    return dict(passed=bool(passed),total=total,roles=roles,styles=styles,rows=rows)

def dev_site_score(cases, effects, seeds):
    # effects[(seed, recipient_sign, condition)] = full-logit stats.
    # D=(target-self)-(nuisance-self); self cancels exactly during DEV selection.
    subset=[c for c in cases if c["seed"] in seeds]
    require([c["seed"] for c in subset]==list(seeds), "wrong DEV subset")
    expected={(seed,s,arm) for seed in seeds for s in (-1,1) for arm in ("target","nuisance")}
    require(set(effects)==expected, "incomplete localization")
    groups={-1:[],1:[]}
    for c in subset:
        for r in [s for s in c["scenes"] if s["arm"]=="main"]:
            direction=-sign_for(label_idx(r)); key=(c["seed"],r["sign"])
            d=direction*(effects[key+("target",)]["margin"]-effects[key+("nuisance",)]["margin"])
            groups[direction].append(d)
    means={str(k):float(np.mean(v)) for k,v in groups.items()}
    score=float(np.mean(list(means.values())))
    return dict(score=score,directions=means,passed=score>0 and all(v>0 for v in means.values()))

def select_site(cases, by_site, eligible, preferred=31):
    # eligible must be determined and frozen from loader topology, never from outcomes.
    require(len(eligible) in (1,3) and len(set(eligible))==len(eligible) and set(by_site)==set(eligible),
            "invalid prequalified sites")
    reports={site:dev_site_score(cases,by_site[site],range(101,105)) for site in eligible}
    passed=[site for site in eligible if reports[site]["passed"]]
    if not passed:
        return None,reports
    best=max(reports[site]["score"] for site in passed)
    tied=[site for site in passed if best-reports[site]["score"]<=0.02]
    return (preferred if preferred in tied else min(tied)),reports

def validate_site(cases, effects):
    return dev_site_score(cases,effects,range(105,109))

def bootstrap(values, styles, seed=90701):
    values=np.asarray(values,dtype=np.float64); styles=np.asarray(styles)
    require(values.shape==(24,) and np.isfinite(values).all(), "24 complete finite clusters required")
    unique=np.unique(styles)
    require(len(unique)==4 and all(np.sum(styles==s)==6 for s in unique), "four six-seed styles required")
    rng=np.random.Generator(np.random.PCG64(seed))
    means=np.zeros(10000)
    for s in unique:
        v=values[styles==s]; means+=v[rng.integers(0,6,size=(10000,6))].mean(axis=1)/4
    return dict(mean=float(values.mean()), interval=np.percentile(means,[2.5,97.5],method="linear").tolist())

def confirm(cases, clean, patches, qualification_ok):
    if qualification_ok is not True:
        raise ValueError("authentic qualification not established")
    competence=clean_report(cases,clean,"confirmation")
    if not competence["passed"]:
        return dict(verdict="behavioral eligibility failure",competence=competence)
    expected={(c["seed"],s,arm) for c in cases for s in (-1,1) for arm in ARMS}
    require(set(patches)==expected,"missing/extra patched assignments: no confirmatory verdict")
    rows=[]; all_directions=[]
    for c in cases:
        directional=[]
        for r in [s for s in c["scenes"] if s["arm"]=="main"]:
            key=(c["seed"],r["sign"]); obs={arm:patches[key+(arm,)] for arm in ARMS}
            base=obs["self"]; original=clean[key+("main",)]
            require(parity(base,original),"self parity failure")
            donor=RIGHT if label_idx(r)==LEFT else LEFT; direction=sign_for(donor)
            dif={k:v["margin"]-base["margin"] for k,v in obs.items()}
            A=direction*dif["target"]; N=direction*dif["nuisance"]
            U=(abs(dif["rand_plus"])+abs(dif["rand_minus"]))/2
            flips={k:int(base["argmax"]!=donor and v["argmax"]==donor) for k,v in obs.items()}
            unrelated={k:int(v["argmax"] not in (LEFT,RIGHT)) for k,v in obs.items()}
            directional.append(dict(seed=c["seed"],direction=direction,A=A,N=N,U=U,D=A-N,Q=A-U,
                argmax_flips=flips,unrelated_winners=unrelated,clean_self_drift=base["margin"]-original["margin"],
                arms={k:{f:v[f] for f in ("margin","argmax","ranks","unrelated_mass","entropy")} for k,v in obs.items()},
                flip_n=flips["target"]-flips["nuisance"],
                flip_u=flips["target"]-(flips["rand_plus"]+flips["rand_minus"])/2))
        all_directions+=directional
        row=dict(seed=c["seed"],role=c["fixed_role"],style=c["style"],directions=directional)
        row.update({k:float(np.mean([d[k] for d in directional])) for k in ("A","N","U","D","Q","flip_n","flip_u")})
        rows.append(row)
    styles=[r["style"] for r in rows]
    results={k:bootstrap([r[k] for r in rows],styles) for k in ("D","Q","flip_n","flip_u")}
    grouped={str(s):{k:float(np.mean([r[k] for r in rows if r["style"]==s])) for k in ("A","N","U","D","Q")} for s in sorted(set(styles))}
    directions={str(s):{k:float(np.mean([r[k] for r in all_directions if r["direction"]==s])) for k in ("A","N","U","D","Q")} for s in (-1,1)}
    roles={role:{k:float(np.mean([r[k] for r in rows if r["role"]==role])) for k in ("A","N","U","D","Q")} for role in ("player","goal")}
    loso={str(s):float(np.mean([r["D"] for r in rows if r["style"]!=s])) for s in set(styles)}
    unrelated={arm:sum(r["unrelated_winners"][arm] for r in all_directions) for arm in ARMS}
    flips={arm:sum(r["argmax_flips"][arm] for r in all_directions) for arm in ARMS}
    # Excess unrelated winners under target vs self defeats specificity (conservative operational convention).
    specificity=(all(v["A"]>0 and v["D"]>0 for v in directions.values()) and
        all(v["D"]>0 for v in roles.values()) and all(v>0 for v in loso.values()) and
        unrelated["target"]<=unrelated["self"] and results["Q"]["mean"]>0 and results["Q"]["interval"][0]>0)
    positive=specificity and results["D"]["mean"]>=.20 and results["D"]["interval"][0]>0
    if positive:
        verdict="local donor-consistent control-specific margin effect"
    elif results["D"]["interval"][1]<.20 and specificity:
        verdict="bounded small contrast at tested site"
    elif not specificity:
        verdict="mixed or nonspecific sensitivity"
    else:
        verdict="inconclusive"
    action_transfer=positive and all(results[k]["mean"]>0 and results[k]["interval"][0]>0 for k in ("flip_n","flip_u"))
    return dict(verdict=verdict,competence=competence,positive=bool(positive),action_transfer=bool(action_transfer),
                results=results,direction_means=directions,roles=roles,styles=grouped,leave_one_style_out=loso,
                unrelated_winners=unrelated,donor_action_flips=flips,rows=rows)

def baseline_report(dev, confirmation):
    """Fit only single-coordinate thresholds on DEV main images; report both partitions."""
    def rows(cs):
        return [r for c in cs for r in c["scenes"] if r["arm"]=="main"]
    dr,cr=rows(dev),rows(confirmation)
    require(len(dr)==16 and len(cr)==48,"wrong main counts")
    def error(rs, pred):
        return sum(pred(r)!=label_idx(r) for r in rs)
    records={}
    for role in ("player","goal"):
        xs=sorted({r[role][0] for r in dr})
        ts=[xs[0]-1]+[(a+b)/2 for a,b in zip(xs,xs[1:])]+[xs[-1]+1]
        candidates=[]
        for t in ts:
            for orientation in (-1,1):
                pred=lambda r,t=t,o=orientation: RIGHT if o*(r[role][0]-t)>0 else LEFT
                candidates.append((error(dr,pred),t,orientation))
        e,t,o=min(candidates)
        pred=lambda r:RIGHT if o*(r[role][0]-t)>0 else LEFT
        records[role+"_x_threshold"]=dict(threshold=t,orientation=o,dev_errors=e,confirmation_errors=error(cr,pred))
    baselines={"always_left":lambda r:LEFT,"always_right":lambda r:RIGHT,
               "goal_center":lambda r:RIGHT if r["goal"][0]>320 else LEFT,
               "nearest_to_center_direction":lambda r:RIGHT if min((r["player"][0],r["goal"][0]),key=lambda x:abs(x-320))>320 else LEFT}
    for name,pred in baselines.items():
        records[name]=dict(dev_errors=error(dr,pred),confirmation_errors=error(cr,pred))
    overlaps={}
    for role in ("player","goal"):
        coords={}
        for c in confirmation:
            for r in c["scenes"]:
                if r["arm"]=="main":
                    coords.setdefault(r[role][0],[]).append([c["seed"],r["sign"],r["label"]])
        overlaps[role]={str(x):v for x,v in coords.items() if len({q[2] for q in v})>1}
    return dict(classifiers=records,overlapping_coordinates=overlaps)
