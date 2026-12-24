"""Original pixels only. CPU manifest; NOT a Drex-adapter or launch entrypoint."""
import hashlib
import json
import sys
import numpy as np

W,H=640,480
BRIEF="Steer the filled shape on the central field toward the outlined target. The small object at the edge is decoration."
CONTROLS="ArrowLeft moves left. ArrowRight moves right."
# Geometry, RGB background, glyph, neutral decoration; no game assets.
STYLES=[
 ("block_diamond",(21,30,42),(242,215,118),(153,180,190)),
 ("square",(26,35,50),(120,230,207),(164,178,188)),
 ("circle",(42,24,35),(255,196,150),(180,160,176)),
 ("hexagon",(22,38,28),(211,240,142),(151,174,155)),
 ("octagon",(35,30,55),(222,197,255),(170,170,191)),
]
def require(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b): return hashlib.sha256(b).hexdigest()
def shape(kind,x,y,r):
    X,Y=np.abs(x),np.abs(y)
    if kind=="block_diamond": return (X+Y<=r+4)&(X<=r)&(Y<=r)
    if kind=="square": return (X<=r)&(Y<=r)
    if kind=="circle": return x*x+y*y<=r*r
    if kind=="hexagon": return (X<=r)&(Y<=r)&(X+2*Y<=2*r)
    if kind=="octagon": return (X<=r)&(Y<=r)&(X+Y<=int(1.5*r))
    raise ValueError(kind)
def render(style,player,goal,decor):
    kind,bg,fg,dc=STYLES[style]
    yy,xx=np.ogrid[:H,:W]
    masks=[]
    for cx,cy in (player,goal):
        outer=shape(kind,xx-cx,yy-cy,16)
        inner=shape(kind,xx-cx,yy-cy,11)
        masks.append((outer,inner))
        coords=np.argwhere(outer)
        lo,hi=coords.min(0),coords.max(0)
        require(tuple((lo+hi)//2)==(cy,cx),"render center")
        require(np.all(hi-lo>=30) and lo[0]>0 and lo[1]>0 and hi[0]<H-1 and hi[1]<W-1,"size/clipping")
    dx,dy,orient=decor
    dm=(np.abs(xx-dx)<=(5 if orient==0 else 2))&(np.abs(yy-dy)<=(2 if orient==0 else 5))
    require(not np.any(masks[0][0]&masks[1][0]) and not np.any(dm&(masks[0][0]|masks[1][0])),"overlap")
    image=np.empty((H,W,3),dtype=np.uint8);image[:]=bg
    image[masks[0][0]]=fg; image[masks[1][0]&~masks[1][1]]=fg; image[dm]=dc
    require(tuple(image[player[1],player[0]])==fg and tuple(image[goal[1],goal[0]])==bg,"role fill")
    require(np.max(np.abs(np.array(fg)-np.array(bg)))>=120,"contrast")
    return image
def case(seed,style,d,role,a):
    rng=np.random.Generator(np.random.PCG64(seed))
    y=int(rng.choice([224,240,256])); decor=[int(rng.choice([64,128,192,448,512,576])),int(rng.choice([64,416])),int(rng.integers(2))]
    scenes=[]
    for sign in (-1,1):
        for multiplier in (1,3):
            fixed=[a,y]; moved=[a+sign*multiplier*d,y]
            player,goal=(fixed,moved) if role=="player" else (moved,fixed)
            label="hold ArrowRight" if goal[0]>player[0] else "hold ArrowLeft"
            arr=render(style,player,goal,decor)
            scenes.append(dict(sign=sign,arm="main" if multiplier==1 else "outward",player=player,goal=goal,label=label,rgb_sha256=sha(arr.tobytes())))
    for main,nuis in ((scenes[0],scenes[1]),(scenes[2],scenes[3])):
        movable="goal" if role=="player" else "player"
        require(main[role]==nuis[role] and main["label"]==nuis["label"] and abs(main[movable][0]-nuis[movable][0])==2*d,"bad nuisance")
    require(scenes[0]["label"]!=scenes[2]["label"],"not crossed")
    return dict(seed=seed,style=style,d=d,fixed_role=role,anchor=a,y=y,decoration=decor,scenes=scenes)
def build():
    dev=[];confirm=[]
    for i,seed in enumerate(range(101,109)):
        d=48;role=("player","goal")[i//3] if i<6 else ("player","goal")[i-6]
        a=(320-2*d,320,320+2*d)[i%3] if i<6 else 320
        dev.append(case(seed,0,d,role,a))
    for i,seed in enumerate(range(201,225)):
        st=i//6; k=i%6; d=(40,48,56,48)[st]
        confirm.append(case(seed,st+1,d,("player","goal")[k//3],(320-2*d,320,320+2*d)[k%3]))
    require(len(dev)==8 and len(confirm)==24,"counts")
    allcases=dev+confirm
    require(len({s["rgb_sha256"] for c in allcases for s in c["scenes"]})==128,"duplicate image")
    for style in range(1,5):
        cases=[c for c in confirm if c["style"]==style]
        for role in ("player","goal"):
            subset=[c for c in cases if c["fixed_role"]==role]
            require(len(subset)==3,"role count")
            movable="goal" if role=="player" else "player"
            labels={}
            for c in subset:
                for s in c["scenes"]:
                    if s["arm"]=="main": labels.setdefault(s[movable][0],set()).add(s["label"])
            require(sum(len(v)==2 for v in labels.values())==2,"absolute x conflicts")
    return dict(schema=1,dimensions=[W,H,3],dtype="uint8",pixel_hash="SHA256 raw RGB C-order bytes",numpy_version=np.__version__,brief=BRIEF,controls=CONTROLS,previous_action="none",styles=STYLES,bootstrap={"seed":90701,"generator":"PCG64","resamples":10000,"percentile_method":"linear"},random_control={"seed_formula":"600000 + 10*seed + (1 if recipient_sign==1 else 0)","generator":"PCG64"},dev=dev,confirmation=confirm)
if __name__=="__main__":
    if len(sys.argv)!=2 or sys.argv[1] not in ("dev","confirmation"):
        raise SystemExit("usage: python freeze_geometry.py dev|confirmation")
    data=build(); partition=sys.argv[1]
    cases=data[partition]
    del data["dev"],data["confirmation"]
    data.update(partition=partition,cases=cases)
    print(json.dumps(data,sort_keys=True,separators=(",",":")))
