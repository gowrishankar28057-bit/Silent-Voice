"""Offline AU development. One predetermined outer holdout and grouped inner validation."""
from pathlib import Path
from .runtime import options,resolve
import csv,json,argparse,math
import torch
from .models import AU,SCALE
from .train import compare

def load(file,hz,splits=("train","val","test")):
    if not math.isfinite(hz) or hz<=0: raise ValueError("Hz")
    clips={}
    groups={}
    owners={}
    with file.open(encoding="utf-8-sig",newline="") as stream:
        reader=csv.DictReader(stream)
        fields=reader.fieldnames
        if not fields or len(fields)!=len(set(fields)): raise ValueError("header")
        for row in reader:
            s,c,part=[row[k].strip() for k in ("subject","clip","split")]
            if not s or not c or part not in splits or groups.setdefault(s,part)!=part:
                raise ValueError("invalid subject or leakage")
            if owners.setdefault(c,s)!=s: raise ValueError("clip IDs must be globally unique")
            if row["source"]!="video_estimate" or row["reference"]!="human_pspi":
                raise ValueError("independent labels required")
            f=int(row["frame"])
            t=float(row["timestamp_s"])
            y=float(row["target"])
            a=torch.tensor([float(row[k]) for k in AU])
            q=torch.tensor([float(row["q_"+k]) for k in AU])
            if f<0 or not math.isfinite(t) or t<0 or not 0<=y<=16 or not ((a>=0)&(a<=SCALE)&(q>=0)&(q<=1)).all():
                raise ValueError("range/units")
            clips.setdefault((part,s,c),[]).append((f,t,a.masked_fill(q==0,0),q,y))
    ids={s:i for i,s in enumerate(sorted(groups))}
    parts={k:[] for k in splits}
    counts=dict(frames=0,warmup=0,gaps=0,missing_last=0,missing_channels=0)
    for (part,s,c),rows in clips.items():
        rows.sort(key=lambda r:r[0])
        window=[]
        for f,t,a,q,y in rows:
            counts["frames"]+=1
            counts["missing_channels"]+=int((q==0).sum())
            if window:
                if f<=prev or t<=last: raise ValueError("duplicate or reversed")
                if f!=prev+1 or abs((t-last)*hz-1)>.1:
                    counts["gaps"]+=1
                    window=[]
            prev,last=f,t
            window=(window+[(a,q)])[-16:]
            if len(window)<16: counts["warmup"]+=1
            elif not q.any(): counts["missing_last"]+=1
            else:
                x,r=zip(*window)
                parts[part].append((torch.stack(x),torch.stack(r),torch.tensor(y),torch.tensor(ids[s])))
    if any(not part for part in parts.values()): raise ValueError("empty split")
    if len({int(w[-1]) for part in parts.values() for w in part})!=len(ids): raise ValueError("subject without eligible window")
    return {k:tuple(torch.stack(x) for x in zip(*part)) for k,part in parts.items()},counts

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--hz",type=float,required=True)
    p.add_argument("--authorized-reviewed",action="store_true",required=True)
    args=options(p)
    root=Path(__file__).resolve().parents[2]
    if any(path.resolve().is_relative_to(root) for path in (args.csv,args.out)):
        p.error("use private storage separate from software")
    data,counts=load(args.csv,args.hz)
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"counts.json").write_text(json.dumps(counts))
    for seed in (311,419,521):
        compare(data,args.out/str(seed),seed,rates=(.001,.002),device=args.device,batch=args.batch)
if __name__=="__main__": main()
