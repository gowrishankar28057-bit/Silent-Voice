"""Restricted private feature benchmark. No image access or network."""
from .runtime import resolve
from pathlib import Path
from collections import Counter
from xml.etree import ElementTree as ET
import json,hashlib,re,zipfile,time
import numpy as np
import torch
from torch import nn
from .train import macro,summary
from .nested import folds
root=Path("cache/dpd")
report=Path("reports/dpd")
digest="2f75799c3eab4f1f783b603f846b881c2060acf2b2549ef300b3d112965df7df"
cols="BS BT BU BV BW BX BY BZ CA CB CC CD CE CF CG CH CI CJ".split()
seeds=[311,419,521]

def read():
    book=root/"codebook.xlsx"
    if hashlib.sha256(book.read_bytes()).hexdigest()!=digest: raise ValueError("wrong workbook")
    with zipfile.ZipFile(book) as z:
        strings=["".join(s.itertext()) for s in ET.fromstring(z.read("xl/sharedStrings.xml"))]
        rows=[]
        for row in ET.fromstring(z.read("xl/worksheets/sheet1.xml")).findall(".//{*}row"):
            r={}
            for c in row.findall("{*}c"):
                v=c.findtext("{*}v")
                if v:r[re.sub("[0-9]","",c.get("r"))]=strings[int(v)] if c.get("t")=="s" else v
            if r.get("A"): rows.append(r)
    header=rows.pop(0)
    assert header["AU"]=="Pain_Expression" and all(header[k].endswith("_OF") for k in cols)
    counts=Counter()
    groups={}
    data=[]
    ids=Counter(r["A"].lower() for r in rows)
    for r in rows:
        match=re.fullmatch(r"dpd_1_([a-z]{2})([0-9]+)_p[0-9][a-z]?",r["A"].lower())
        if r.get("B")!="full" or r.get("BP")!=".": counts["permission"]+=1
        elif r["BO"]!="1": counts["edit"]+=1
        elif r["AU"]=="." or r["BN"]=="1": counts["no_expression"]+=1
        elif not match or ids[r["A"].lower()]!=1: counts["ambiguous"]+=1
        elif float(r["BQ"])<.90: counts["low_quality"]+=1
        else:
            group=groups.setdefault((match[1],int(match[2])),len(groups))
            x=[float(r[c]) for c in cols]
            y=float(r["AU"])
            assert set(x)<={0.,1.} and 1<=y<=7
            data.append((x,y,group))
    assert len(rows)==len(data)+sum(counts.values())
    return (*[torch.tensor(v) for v in zip(*data)],dict(rows=len(rows),included=len(data),groups=len(groups),excluded=dict(counts),features=[header[k] for k in cols]))

def fit(x,y,g,tr,va,seed,width):
    torch.manual_seed(seed)
    layers=[nn.Linear(18,width),nn.GELU(),nn.Linear(width,1)] if width else [nn.Linear(18,1)]
    net=nn.Sequential(*layers).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.01)
    features=x.cuda()
    labels=y.cuda()
    idx=torch.where(tr)[0]
    curve=[]
    best=float("inf")
    for epoch in range(60):
        total=0
        for j in idx[torch.randperm(len(idx))].split(32):
            pred=1+6*net(features[j.cuda()]).flatten().sigmoid()
            loss=nn.functional.smooth_l1_loss(pred,labels[j.cuda()])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total+=loss.item()*len(j)
        with torch.no_grad():
            p=1+6*net(features[va.cuda()]).flatten().sigmoid().cpu()
        score=float(macro(p,y[va],g[va]).mean())
        curve.append([total/len(idx),score])
        if score<best:
            best,at=score,epoch
            state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        if epoch-at>=8: break
    net.load_state_dict(state)
    return net.eval(),dict(curve=curve,epoch=at+1,mae=best,state=state)

def main():
    resolve("cuda")
    torch.use_deterministic_algorithms(True)
    x,y,g,info=read()
    report.mkdir(exist_ok=True)
    plan=dict(endpoint="Observer-rated perceived pain expression 1-7",outer=5,inner=3,seed=712,training_seeds=seeds,widths=[0,16],selection="inner mean subject MAE",batch=32,epochs=60,patience=8,device=torch.cuda.get_device_name(),data=info)
    (report/"plan.json").write_text(json.dumps(plan,indent=2))
    print(info,flush=True)
    out=root/"private_runs"
    out.mkdir(exist_ok=False)
    start=time.monotonic()
    predictions={k:torch.zeros_like(y) for k in ["median","mean","linear","mlp","selected"]}
    winners=[]
    seen=torch.zeros_like(g)
    for i,(dev,test) in enumerate(folds(g,5)):
        seen[test]+=1
        assert not torch.isin(g[test],g[dev]).any()
        models={}
        scores={}
        for k,width in [("linear",0),("mlp",16)]:
            models[k]=[]
            scores[k]=[]
            for j,(a,b) in enumerate(folds(g[dev],3)):
                for seed in seeds:
                    model,log=fit(x[dev],y[dev],g[dev],a,b,seed,width)
                    torch.save(dict(**log,seed=seed,outer=i,inner=j,width=width,mode="dpd_observer_rating",reviewed=False),out/f"{i}_{j}_{seed}_{k}.pt")
                    models[k].append(model)
                    scores[k].append(log["mae"])
        winner=min(scores,key=lambda k:np.mean(scores[k]))
        winners.append(winner)
        (out/f"selection_{i}.json").write_text(json.dumps(dict(scores=scores,winner=winner)))
        with torch.no_grad():
            for k in models:
                predictions[k][test]=torch.stack([1+6*m(x[test].cuda()).flatten().sigmoid().cpu() for m in models[k]]).mean(0)
        predictions["selected"][test]=predictions[winner][test]
        predictions["median"][test]=y[dev].median()
        predictions["mean"][test]=y[dev].mean()
        print("outer",i,"locked",winner,flush=True)
    assert (seen==1).all()
    results=dict(winners=winners,seconds=time.monotonic()-start,peak_tensor_MiB=torch.cuda.max_memory_allocated()/2**20,metrics={})
    for k,p in predictions.items():
        delta=macro(p,y,g)-macro(predictions["median"],y,g)
        ci=np.quantile(np.random.default_rng(22).choice(delta,(5000,len(delta))).mean(1),[.025,.975])
        stats=summary(p,y,g)
        results["metrics"][k]={key:stats[key] for key in ["n","subjects","macro","mae","rmse","bias","pearson"]}
        results["metrics"][k]["paired_vs_median"]=ci.tolist()
    (report/"results.json").write_text(json.dumps(results,indent=2))
    print(results)
if __name__=="__main__":main()
