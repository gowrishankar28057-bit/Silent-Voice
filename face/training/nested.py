"""Grouped outer CV, averaged inner models. Development cohort only."""
import json,hashlib,argparse
from pathlib import Path
from .runtime import options,resolve
import numpy as np
import torch
from .train import names,fit,predict,macro,summary,pspi
from .offline import load

def folds(g,n):
    ids=g.unique()
    if len(ids)<n or n<2: raise ValueError("insufficient subjects")
    for subset in ids[torch.randperm(len(ids),generator=torch.Generator().manual_seed(712))].tensor_split(n):
        test=torch.isin(g,subset)
        yield ~test,test

def take(data,mask):
    return tuple(x[mask] for x in data)

def run(data,out,seed,outer=5,inner=3,epochs=15,rates=(.001,.002),device='cpu',batch=32):
    out.mkdir(exist_ok=True,parents=True)
    fingerprint=hashlib.sha256(str((seed,outer,inner,epochs,rates,device,batch)).encode())
    for path in sorted(Path(__file__).parent.glob("*.py")): fingerprint.update(path.read_bytes())
    for x in data: fingerprint.update(x.numpy().tobytes())
    key=out/"fingerprint"
    if key.exists() and key.read_text()!=fingerprint.hexdigest(): raise ValueError("use new output")
    key.write_text(fingerprint.hexdigest())
    predictions={k:torch.zeros_like(data[2]) for k in names+["mean","median","fixed","blend","selected"]}
    accepted=torch.zeros_like(data[2],dtype=torch.bool)
    for i,(dev,test) in enumerate(folds(data[-1],outer)):
        train=take(data,dev)
        a,q,y,g=train
        cache={}
        info={}
        oof={}
        for k in names:
            trials=[]
            for lr in rates:
                pred=torch.empty_like(y)
                models=[]
                logs=[]
                for j,(tr,va) in enumerate(folds(g,inner)):
                    net,log=fit(k,take(train,tr),take(train,va),out/f"{i}_{j}_{k}_{lr}.pt",seed,epochs,lr,device,batch)
                    pred[va]=predict(net,a[va],q[va])
                    models.append(net)
                    logs.append(log)
                trials.append((float(macro(pred,y,g).mean()),lr,pred,models,logs))
            _,lr,oof[k],cache[k],_=min(trials,key=lambda z:z[0])
            info[k]=dict(lr=lr,trials={z[1]:[z[0],z[4]] for z in trials})
        for k in ("mean","median"):
            oof[k]=torch.empty_like(y)
            for tr,va in folds(g,inner): oof[k][va]=getattr(y[tr],k)()
        oof["fixed"]=pspi(a[:,-1].masked_fill(q[:,-1]==0,0))
        beta=min(range(11),key=lambda n:macro(oof["gru"].lerp(oof["hybrid"],n/10),y,g).mean())/10
        oof["blend"]=oof["gru"].lerp(oof["hybrid"],beta)
        winner=min(oof,key=lambda k:macro(oof[k],y,g).mean())
        cut=max(n/20 for n in range(21) if float((q[:,-1].mean(1)>=n/20).float().mean())>=.90)
        (out/f"lock_{i}.json").write_text(json.dumps(dict(winner=winner,beta=beta,cut=cut,info=info),indent=2))
        b,r=data[0][test],data[1][test]
        accepted[test]=r[:,-1].mean(1)>=cut
        for k,models in cache.items():
            predictions[k][test]=torch.stack([predict(m,b,r) for m in models]).mean(0)
        predictions["mean"][test]=y.mean()
        predictions["median"][test]=y.median()
        predictions["fixed"][test]=pspi(b[:,-1].masked_fill(r[:,-1]==0,0))
        predictions["blend"][test]=predictions["gru"][test].lerp(predictions["hybrid"][test],beta)
        predictions["selected"][test]=predictions[winner][test]
    y,g=data[2:]
    results={}
    for k,p in predictions.items():
        delta=macro(p,y,g)-macro(predictions["gru"],y,g)
        boot=np.random.default_rng(23).choice(delta,(5000,len(delta))).mean(1)
        results[k]=dict(full=summary(p,y,g),coverage=float(accepted.float().mean()),
            accepted=summary(p[accepted],y[accepted],g[accepted]) if accepted.any() else None,
            paired_vs_gru=np.quantile(boot,[.025,.975]).tolist())
    (out/"metrics.json").write_text(json.dumps(results,indent=2))
    return results

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("csv",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--hz",type=float,required=True)
    p.add_argument("--authorized-reviewed",action="store_true",required=True)
    args=options(p)
    if any(x.resolve().is_relative_to(Path(__file__).resolve().parents[2]) for x in (args.csv,args.out)): p.error("private storage required")
    parts,counts=load(args.csv,args.hz,("train","val"))
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"counts.json").write_text(json.dumps(counts))
    # Preserve the preassigned test cohort. Never evaluate it in this script.
    dev=tuple(torch.cat(pair) for pair in zip(parts["train"],parts["val"]))
    for seed in (311,419,521): run(dev,args.out/str(seed),seed,device=args.device,batch=args.batch)
