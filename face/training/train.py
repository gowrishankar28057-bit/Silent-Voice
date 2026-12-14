from .runtime import options,resolve
import json,time,copy,hashlib
from pathlib import Path
import numpy as np
import torch
from .models import Network,names,pspi,synthetic
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)

def macro(p,y,g):
    return np.array([float((p[g==s]-y[g==s]).abs().mean()) for s in g.unique()])

def summary(p,y,g):
    e=p-y
    def group(m):
        return [int(m.sum()),float(e[m].abs().mean()) if m.any() else None]
    return dict(n=len(y),subjects=len(g.unique()),macro=float(macro(p,y,g).mean()),
        mae=float(e.abs().mean()),bias=float(e.mean()),rmse=float(e.square().mean().sqrt()),
        pearson=float(torch.corrcoef(torch.stack([p,y]))[0,1]) if len(y)>1 and p.std()>0 and y.std()>0 else None,
        zero=group(y==0),positive=group(y>0),bins=[group((y>i)&(y<=i+4)) for i in range(0,16,4)])

def fit(k,train,val,dest,seed,epochs,lr,device='cpu',batch=32):
    device=resolve(device)
    start=time.perf_counter()
    torch.manual_seed(seed)
    net=Network(k).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=lr)
    a,q,y,g=(x.to(device) for x in train)
    b,r,t,h=val
    best=float("inf")
    history=[]
    if dest.exists():
        c=torch.load(dest,weights_only=True,map_location='cpu')
        if (c.get('device','cpu'),c.get('batch',32))!=(device,batch): raise ValueError('device or batch mismatch')
        if (c["seed"],c["lr"],c["model"])!=(seed,lr,k): raise ValueError("run mismatch")
        net.load_state_dict(c["last"])
        opt.load_state_dict(c["optimizer"])
        state,best,history=c["state"],c["best"],c["history"]
        start-=c["elapsed"]
    for epoch in range(len(history),epochs):
        if len(history)>=4 and min(row[1] for row in history[-3:])>=min(row[1] for row in history[:-3]): break
        net.train()
        total=0
        for idx in torch.randperm(len(y),generator=torch.Generator().manual_seed(seed+epoch)).split(batch):
            idx=idx.to(device)
            loss=torch.nn.functional.smooth_l1_loss(net(a[idx],q[idx]),y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
            opt.step()
            total+=loss.item()*len(idx)
        net.eval()
        with torch.no_grad():
            pred=predict(net,b,r)
            score=float(macro(pred,t,h).mean())
        if score<best:
            state=copy.deepcopy(net.state_dict())
            best=score
        history.append([total/len(y),score])
        c=dict(device=device,batch=batch,model=k,seed=seed,lr=lr,history=history,best=best,state=state,last=net.state_dict(),
               optimizer=opt.state_dict(),elapsed=time.perf_counter()-start)
        tmp=dest.with_suffix(".tmp")
        torch.save(c,tmp)
        tmp.replace(dest)
    net.load_state_dict(state)
    net.eval()
    with torch.no_grad():
        b,r=b[:1].to(device),r[:1].to(device)
        if device=='cuda': torch.cuda.synchronize()
        tick=time.perf_counter()
        for _ in range(20): net(b[:1],r[:1])
        if device=='cuda': torch.cuda.synchronize()
        latency=(time.perf_counter()-tick)*50
    return net,dict(curve=history,params=sum(v.numel() for v in net.parameters()),seconds=c["elapsed"],ms_window=latency)

@torch.no_grad()
def predict(net,a,q):
    device=next(net.parameters()).device
    return torch.cat([net(x.to(device),r.to(device)).cpu() for x,r in zip(a.split(128),q.split(128))])

def compare(data,out,seed,epochs=15,rates=(.002,),device='cpu',batch=32):
    out.mkdir(exist_ok=True,parents=True)
    fingerprint=hashlib.sha256(str((seed,epochs,rates,names,device,batch)).encode())
    for path in [Path(__file__),Path(__file__).parents[1]/"models/models.py"]: fingerprint.update(path.read_bytes())
    for part in data.values():
        for x in part: fingerprint.update(x.numpy().tobytes())
    key=out/"fingerprint"
    if key.exists() and key.read_text()!=fingerprint.hexdigest(): raise ValueError("use new output folder")
    key.write_text(fingerprint.hexdigest())
    train,val=data["train"],data["val"]
    b,r,t,h=val
    models={}
    log={}
    for k in names:
        trials=[]
        for lr in rates:
            net,info=fit(k,train,val,out/f"{k}_{lr}.pt",seed,epochs,lr,device,batch)
            trials.append((min(v[1] for v in info["curve"]),lr,net,info))
        score,lr,models[k],_=min(trials,key=lambda x:x[0])
        log[k]=dict(selected=lr,trials={x[1]:x[3] for x in trials},val=score)
    u,v=[predict(models[k],b,r) for k in ("gru","hybrid")]
    beta=min(range(11),key=lambda i:macro(u.lerp(v,i/10),t,h).mean())/10
    log["blend"]=dict(beta=beta,val=float(macro(u.lerp(v,beta),t,h).mean()))
    for k,value in [("mean",train[2].mean()),("median",train[2].median())]:
        log[k]=dict(val=float(macro(value.expand_as(t),t,h).mean()))
    log["fixed"]=dict(val=float(macro(pspi(b[:,-1].masked_fill(r[:,-1]==0,0)),t,h).mean()))
    winner=min(log,key=lambda k:log[k]["val"])
    # Highest quality cutoff retaining at least 90% of validation windows.
    cutoff=max(i/20 for i in range(21) if float((r[:,-1].mean(1)>=i/20).float().mean())>=.90)
    lock=dict(device=device,batch=batch,winner=winner,threshold=cutoff,models=log)
    (out/"selection.json").write_text(json.dumps(lock,indent=2))
    a,q,y,g=data["test"]
    preds={k:predict(m,a,q) for k,m in models.items()}
    preds.update(blend=preds["gru"].lerp(preds["hybrid"],beta),
        fixed=pspi(a[:,-1].masked_fill(q[:,-1]==0,0)),mean=train[2].mean().expand_as(y),median=train[2].median().expand_as(y))
    keep=q[:,-1].mean(1)>=cutoff
    result=dict(winner=winner,coverage=float(keep.float().mean()),models={})
    for k,p in preds.items():
        delta=macro(p,y,g)-macro(preds["gru"],y,g)
        boot=np.random.default_rng(43).choice(delta,(5000,len(delta))).mean(1)
        entry=dict(full=summary(p,y,g),accepted=summary(p[keep],y[keep],g[keep]) if keep.any() else None,
                   paired_vs_gru=np.quantile(boot,[.025,.975]).tolist())
        if k in models:
            drop=q.clone()
            drop[:,:15:3]=0
            entry["history_dropout_mae"]=float((predict(models[k],a,drop)-y).abs().mean())
        result["models"][k]=entry
    (out/"metrics.json").write_text(json.dumps(result,indent=2))
    print(seed,winner,{k:round(m["full"]["macro"],5) for k,m in result["models"].items()},flush=True)

if __name__=="__main__":
    import argparse
    args=options(argparse.ArgumentParser())
    for seed in (311,419,521):
        data={s:(*d.tensors,torch.arange(len(d))//40) for s,d in synthetic(16,seed).items()}
        compare(data,Path("runs")/f"{args.device}_{args.batch}"/str(seed),seed,device=args.device,batch=args.batch)
