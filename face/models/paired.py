"""Exploratory mixed-source change model, no clinical endpoint."""
from .posed import *
from .live import Viewer
path=private/"change.pt"

def load_change():
    c=torch.load(path,map_location="cpu",weights_only=True)
    if c["contract"]!=version or c["task"]!="expression_change": raise ValueError("contract")
    def fn(a,z):
        x=torch.from_numpy(z-a)
        return float(((c["weights"]@((x-c["mu"])/c["sd"]))+c["bias"]).sigmoid().mean())
    fn.posed=fn.paired=True
    return fn

def main():
    resolve("cuda")
    torch.use_deterministic_algorithms(True)
    net=encoder().cuda()
    d=detector()
    rows=[]
    def add(pair,split,source,y):
        vec=[]
        for im in pair:
            patch,_,_=crop(resize(im),d)
            if patch is None:return
            z=feature(net,patch)[0].cpu().numpy()
            vec.append(z/np.linalg.norm(z))
        rows.append((vec[1]-vec[0],split,source,y))
    for i,pair in enumerate(json.loads((private/"selection.json").read_text())):
        add([cv2.imdecode(np.frombuffer((private/r["sha"]).read_bytes(),np.uint8),1) for r in pair],0 if i<50 else 1 if i<67 else 2,"delaware",1)
    for r in json.loads(Path("reports/syn_selection.json").read_text()):
        data=(Path("cache/syn")/Path(r["path"]).name).read_bytes()
        assert hashlib.sha256(data).hexdigest()==r["sha"]
        add(np.hsplit(cv2.imdecode(np.frombuffer(data,np.uint8),1),2),max(0,r["fold"]-3),"synthetic",r["y"])
    x,s,o,y=zip(*rows)
    x=torch.tensor(np.stack(x),device="cuda")
    y=torch.tensor(y,dtype=torch.float32,device="cuda")
    s,o=np.array(s),np.array(o)
    tr,va=s==0,s==1
    mu=x[tr].mean(0)
    sd=x[tr].std(0).clamp_min(.005)
    inputs=(x-mu)/sd
    states=[]
    curves=[]
    for seed in seeds:
        torch.manual_seed(seed)
        m=nn.Linear(512,1).cuda()
        opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.05)
        loss=nn.BCEWithLogitsLoss()
        best=float("inf")
        curve=[]
        for ep in range(60):
            ids=torch.tensor(np.flatnonzero(tr),device="cuda")
            total=0.
            for j in ids[torch.randperm(len(ids),device="cuda")].split(32):
                l=loss(m(inputs[j]).flatten(),y[j])
                opt.zero_grad()
                l.backward()
                opt.step()
                total+=l.item()*len(j)
            with torch.no_grad():vl=loss(m(inputs[va]).flatten(),y[va]).item()
            curve.append([total/len(ids),vl])
            if vl<best:
                state={k:t.detach().cpu().clone() for k,t in m.state_dict().items()}
                at,best=ep,vl
            if ep-at>=8:break
        states.append(state)
        curves.append(curve)
    torch.save(dict(contract=version,task="expression_change",mu=mu.cpu(),sd=sd.cpu(),weights=torch.cat([m["weight"] for m in states]),bias=torch.cat([m["bias"] for m in states])),path)
    v=Viewer.__new__(Viewer)
    v.demo=load_change()
    counts=Counter()
    for z,split,source,target in rows:
        v.reset()
        v.limit=.025
        v.base=np.zeros_like(z)
        for _ in range(5):result=v.classify(z,float(z@z)/2)
        counts[f"{split}/{source}/{target}/{result}"]+=1
    (report/"mixed.json").write_text(json.dumps(dict(counts=dict(counts),curves=curves),indent=2))
    print(counts)
if __name__=="__main__":main()
