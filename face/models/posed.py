"""Local Delaware still-expression experiment. No network calls."""
from .runtime import resolve
from .camera import cv2,torch,nn,encoder,crop,feature,detector,np,contract
from pathlib import Path
from collections import Counter
import json,hashlib,time
private=Path("cache/dpd/pairs")
report=Path("reports/posed")
modelpath=private/"expression.pt"
version=contract+"-max640-unit-dpd1"
seeds=(311,419,521)

def resize(f):
    scale=min(1.,640/max(f.shape[:2]))
    return cv2.resize(f,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA) if scale<1 else f

def prepare():
    rows=json.loads((private/"selection.json").read_text())
    assert len(rows)==84 and len(set(f["sha"] for pair in rows for f in pair))==168
    net=encoder().cuda()
    det=detector()
    data=[]
    counts=Counter()
    seen={}
    for i,pair in enumerate(rows):
        split="train" if i<50 else "val" if i<67 else "test"
        for y,f in enumerate(pair):
            path=private/f["sha"]
            if not path.exists():
                counts[(split,y,"missing")]+=1
                continue
            b=path.read_bytes()
            assert hashlib.sha256(b).hexdigest()==f["sha"]
            frame=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
            if frame is None:raise ValueError("decode")
            patch,status,q=crop(resize(frame),det)
            counts[split,y,status]+=1
            if patch is None:continue
            gray=cv2.cvtColor(cv2.resize(patch,(9,8)),cv2.COLOR_BGR2GRAY)
            code=int.from_bytes(np.packbits(gray[:,1:]>gray[:,:-1]).tobytes(),"big")
            if any((code^h).bit_count()<=3 and s!=split for h,s in seen.items()):
                raise ValueError("review possible cross-split duplicate")
            seen[code]=split
            z=feature(net,patch)[0].cpu().numpy()
            data.append((z/np.linalg.norm(z),y,i))
    if any(k[2]=="missing" for k in counts): raise ValueError("incomplete download")
    (report/"coverage.json").write_text(json.dumps({f"{k}/{y}/{s}":v for (k,y,s),v in counts.items()},indent=2))
    x,y,g=zip(*data)
    return torch.tensor(np.stack(x)).cuda(),torch.tensor(y,dtype=torch.float32).cuda(),np.array(g)

def metrics(scores,y,g):
    p=scores>=.5
    correct=p==y
    keep=(scores<=.35)|(scores>=.65)
    per=np.array([correct[g==i].mean() for i in np.unique(g)])
    boot=np.random.default_rng(17).choice(per,(5000,len(per))).mean(1)
    return dict(n=len(y),subjects=len(per),correct=int(correct.sum()),accuracy=float(correct.mean()),
        subject_accuracy=float(per.mean()),subject_interval=np.quantile(boot,[.025,.975]).tolist(),
        false_positive=int((p&(y==0)).sum()),false_negative=int((~p&(y==1)).sum()),positive=int(y.sum()),
        accepted=int(keep.sum()),accepted_correct=int(correct[keep].sum()),accepted_positive=int(y[keep].sum()),
        accepted_false_positive=int((keep&p&(y==0)).sum()),accepted_false_negative=int((keep&~p&(y==1)).sum()))

def load(path=modelpath):
    c=torch.load(path,weights_only=True,map_location="cpu")
    if c.get("contract")!=version or c.get("task")!="posed_vs_neutral":raise ValueError("incompatible model")
    def score(base,z):
        x=(torch.from_numpy(z)-c["mu"])/c["sd"]
        return float((c["weights"]@x+c["bias"]).sigmoid().mean())
    score.posed=True
    return score

def train():
    resolve("cuda")
    torch.use_deterministic_algorithms(True)
    report.mkdir(exist_ok=True)
    if (report/"metrics.json").exists(): raise ValueError("locked test already evaluated")
    plan=dict(split="random seed 8291, first 50 train, next 17 validation, last 17 test",
              inclusion="full permission, posted, clean, neutral rating <=2.5, strongest expression >=4",
              task="posed_vs_neutral",contract=version,threshold=.5,uncertain=[.35,.65],seeds=seeds,
              epochs=60,patience=8,lr=.001,batch=32,selection="validation BCE per seed",device=torch.cuda.get_device_name())
    (report/"plan.json").write_text(json.dumps(plan,indent=2))
    start=time.monotonic()
    x,y,g=prepare()
    train=torch.tensor(g<50,device="cuda")
    val=torch.tensor((g>=50)&(g<67),device="cuda")
    mu=x[train].mean(0)
    sd=x[train].std(0).clamp_min(.005)
    inputs=(x-mu)/sd
    states=[]
    for seed in seeds:
        torch.manual_seed(seed)
        m=nn.Linear(512,1).cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.05)
        loss=nn.BCEWithLogitsLoss()
        curve=[]
        best=float("inf")
        for epoch in range(60):
            idx=torch.where(train)[0]
            total=0.
            for j in idx[torch.randperm(len(idx),device="cuda")].split(32):
                l=loss(m(inputs[j]).flatten(),y[j])
                opt.zero_grad()
                l.backward()
                opt.step()
                total+=l.item()*len(j)
            with torch.no_grad(): v=loss(m(inputs[val]).flatten(),y[val]).item()
            curve.append([total/len(idx),v])
            if v<best:
                state={k:a.detach().cpu().clone() for k,a in m.state_dict().items()}
                best,at=v,epoch
            if epoch-at>=8: break
        states.append(state)
        (report/f"curve_{seed}.json").write_text(json.dumps(dict(epoch=at+1,curve=curve)))
    torch.save(dict(contract=version,task=plan["task"],mu=mu.cpu(),sd=sd.cpu(),
        weights=torch.cat([s["weight"] for s in states]),bias=torch.cat([s["bias"] for s in states])),modelpath)
    fn=load()
    results={}
    for k,mask in [("validation",val.cpu().numpy()),("heldout",g>=67)]:
        scores=np.array([fn(None,z) for z in x.cpu().numpy()[mask]])
        results[k]=metrics(scores,y.cpu().numpy()[mask],g[mask])
    results.update(seconds=time.monotonic()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20)
    (report/"metrics.json").write_text(json.dumps(results,indent=2))
    print(results)
if __name__=="__main__":train()


def guarded():
    """Exploratory agreement rule. No pain claim from appearance alone."""
    from .syn import load_demo,folder
    single=load()
    change=load_demo(folder/"demo.pt")
    def vote(a,z):
        p=single(a,z)
        q=change(a,z)
        if not all(np.isfinite([p,q])): return float("nan")
        if p>=.65 and q>=.65:return min(p,q)
        if q<=.35:return q
        return .5
    vote.paired=True
    vote.posed=True
    return vote
