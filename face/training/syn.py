"""Synthetic pair classifier, never a measurement of subjective pain."""
from .runtime import resolve
from .camera import encoder,feature,detector,crop,contract,torch,cv2,np,nn
from pathlib import Path
import json,hashlib,time
from collections import Counter
folder=Path("reports/syn")
folder.mkdir(exist_ok=True,parents=True)
mode="SynPAIN synthetic expression demo v1"
def difference(a,b):
    return b-a

def prepare():
    net=encoder().cuda()
    det=detector()
    rows=json.loads(Path("reports/syn_selection.json").read_text())
    assert len(rows)==len({r["sha"] for r in rows})==400
    counts=Counter()
    features=[]
    for i,r in enumerate(rows):
        p=Path("cache/syn")/Path(r["path"]).name
        if not p.exists(): continue
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r["sha"]
        dest=Path("cache/syn")/(p.stem+".npz")
        if not dest.exists():
            pair=cv2.imread(str(p))
            vectors=[]
            for half in np.hsplit(pair,2):
                patch,status,_=crop(half,det)
                if patch is None: break
                z=feature(net,patch)[0].cpu().numpy()
                vectors.append(z/np.linalg.norm(z))
            np.savez(dest,status=status,z=np.array(vectors))
        with np.load(dest) as data:
            status=str(data["status"])
            counts[f"{r['fold']}/{r['y']}/{status}"]+=1
            if status=="ready":
                a,b=data["z"]
                features.append((difference(a,b),r['fold'],r['y']))
    (folder/"coverage.json").write_text(json.dumps(counts,indent=2))
    print("processed",sum(counts.values()),"accepted",len(features),flush=True)
    if sum(counts.values())!=400: return None
    x,f,y=zip(*features)
    return torch.tensor(np.stack(x),device="cuda"),torch.tensor(f,device="cuda"),torch.tensor(y,device="cuda",dtype=torch.float32)

def metrics(s,y):
    p=s>=.5
    pos=y==1
    def rate(a):return float(a.float().mean()) if a.numel() else None
    tpr=rate(p[pos])
    tnr=rate(~p[~pos])
    keep=(s>=.65)|(s<=.35)
    return dict(n=len(y),positive=int(pos.sum()),accuracy=rate(p==pos),sensitivity=tpr,specificity=tnr,
        balanced_accuracy=(tpr+tnr)/2,accepted=int(keep.sum()),accepted_accuracy=rate(p[keep]==pos[keep]),
        false_positive=int((p&~pos).sum()),false_negative=int((~p&pos).sum()))

def train(data):
    x,f,y=data
    tr,val=f<=3,f==4
    mu=x[tr].mean(0)
    sd=x[tr].std(0).clamp_min(.005)
    x=(x-mu)/sd
    out=[]
    for seed in (311,419,521):
        torch.manual_seed(seed)
        model=nn.Linear(512,1).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.05)
        loss=nn.BCEWithLogitsLoss()
        curve=[]
        best=float("inf")
        for epoch in range(40):
            model.train()
            idx=torch.where(tr)[0]
            total=0.
            for j in idx[torch.randperm(len(idx),device="cuda")].split(32):
                l=loss(model(x[j]).flatten(),y[j])
                opt.zero_grad()
                l.backward()
                opt.step()
                total+=float(l.detach())*len(j)
            with torch.no_grad():
                v=float(loss(model(x[val]).flatten(),y[val]))
            curve.append([total/len(idx),v])
            if v<best:
                best=v
                state={k:z.detach().cpu().clone() for k,z in model.state_dict().items()}
                at=epoch
            if epoch-at>=6: break
        out.append(state)
        (folder/f"curve_{seed}.json").write_text(json.dumps(dict(best_epoch=at+1,loss=curve)))
    weights=torch.cat([m["weight"] for m in out])
    bias=torch.cat([m["bias"] for m in out])
    checkpoint=dict(mode=mode,contract=contract,mean=mu.cpu(),sd=sd.cpu(),weights=weights,bias=bias,
                    training_folds=[1,2,3],validation_fold=4,holdout=5)
    torch.save(checkpoint,folder/"demo.pt")
    s=torch.sigmoid(x.cpu()@weights.T+bias).mean(1)
    result={k:metrics(s[m.cpu()],y[m].cpu()) for k,m in [('val',val),('synthetic_holdout',f==5)]}
    print(result)
    (folder/"metrics.json").write_text(json.dumps(result,indent=2))

def load_demo(path):
    c=torch.load(path,weights_only=True,map_location="cpu")
    if c.get("mode")!=mode or c.get("contract")!=contract: raise ValueError("unknown demo model")
    def score(a,b):
        x=(torch.from_numpy(difference(a,b))-c["mean"])/c["sd"]
        return float(torch.sigmoid(c["weights"]@x+c["bias"]).mean())
    return score

if __name__=="__main__":
    resolve("cuda")
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    data=prepare()
    if data is not None and not (folder/"metrics.json").exists(): train(data)
    print("seconds",time.monotonic()-start,"peak MiB",torch.cuda.max_memory_allocated()/2**20)
