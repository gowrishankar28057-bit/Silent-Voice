"""Frozen-feature video study. Binary prompt labels only, never PSPI."""
from .sequence_data import *
from torch.nn import functional as F
kinds=["gru","cnn","lstm","transformer","hybrid","adaptive","no_attention","no_prior"]
lock=store/"locked.pt"

class Temporal(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.k=k
        self.head=nn.Linear(16,1)
        if k=="cnn":
            self.core=nn.Sequential(nn.Conv1d(3,16,5),nn.GELU(),nn.Conv1d(16,16,5),nn.GELU(),nn.AdaptiveAvgPool1d(1))
        elif k=="transformer":
            self.embed=nn.Linear(3,16)
            self.pos=nn.Parameter(torch.randn(1,16,16)*.02)
            self.core=nn.TransformerEncoder(nn.TransformerEncoderLayer(16,4,32,0.,batch_first=True),1)
        elif k=="lstm": self.core=nn.LSTM(3,16,batch_first=True)
        else:
            self.core=nn.GRU(3,16,batch_first=True)
            if k!="gru":
                self.log_rate=nn.Parameter(torch.tensor([.2,.65,2.]).log(),requires_grad=k=="adaptive")
                self.head=nn.Sequential(nn.Linear(35,16),nn.GELU(),nn.Linear(16,1))
    def forward(self,x):
        if x.shape[1:]!=(16,3):raise ValueError("16 frames required")
        if self.k=="cnn":return self.head(self.core(x.transpose(1,2)).squeeze(-1)).flatten()
        if self.k=="transformer":return self.head(self.core(self.embed(x)+self.pos)[:,-1]).flatten()
        h,_=self.core(x)
        end=h[:,-1]
        if self.k in ("lstm","gru"):return self.head(end).flatten()
        q=x[:,:,2].clamp_min(1e-6)
        age=torch.arange(15,-1,-1,device=x.device)
        weights=(q.log()[:,None,:]-self.log_rate.exp()[:,None]*age).softmax(-1)
        pooled=(weights*x[:,None,:,0]).sum(-1)
        attn=((h*end[:,None]).sum(-1)/4+q.log()).softmax(-1)
        ctx=(attn[:,:,None]*h).sum(1)
        if self.k=="no_attention":ctx=torch.zeros_like(ctx)
        residual=self.head(torch.cat((end,ctx,pooled),1)).flatten()
        if self.k=="no_prior":return residual
        return torch.logit(pooled[:,1],eps=.01)+residual

def dataset(split):
    items=[(np.load(store/(sha+".npy")),y) for sha,y,s in plan() if s==split]
    return torch.tensor(np.stack([i[0] for i in items]),device="cuda"),torch.tensor([i[1] for i in items],device="cuda",dtype=torch.float32)

def fit(k,seed,x,y,a,b):
    torch.manual_seed(seed)
    model=Temporal(k).cuda()
    opt=torch.optim.AdamW(model.parameters(),lr=.005)
    best=float("inf")
    curve=[]
    start=time.monotonic()
    for ep in range(60):
        model.train()
        loss=F.binary_cross_entropy_with_logits(model(x),y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        model.eval()
        with torch.no_grad():v=F.binary_cross_entropy_with_logits(model(a),b).item()
        curve.append([loss.item(),v])
        if v<best:
            at=ep
            state={n:p.cpu().clone() for n,p in model.state_dict().items()}
            best=v
        if ep-at>=8:break
    model.load_state_dict(state)
    return model,state,dict(curve=curve,best_epoch=at+1,seconds=time.monotonic()-start,parameters=sum(p.numel() for p in model.parameters()))

def measurements(p,y,threshold):
    pos=p>=threshold
    neg=p<=1-threshold
    keep=pos|neg
    return dict(n=len(y),positive=int(y.sum()),false_alerts=int((pos&(y==0)).sum()),missed_to_negative=int((neg&(y==1)).sum()),
                detected=int((pos&(y==1)).sum()),clear_negative=int((neg&(y==0)).sum()),unclear=int((~keep).sum()),
                binary_correct=int(((p>=.5)==y).sum()),brier=float(((p-y)**2).mean()))

def main():
    resolve("cuda")
    torch.use_deterministic_algorithms(True)
    if lock.exists():raise ValueError("Already locked")
    x,y=dataset("train")
    a,b=dataset("val")
    runs={}
    records={}
    for k in kinds:
        trials=[fit(k,seed,x,y,a,b) for seed in seeds]
        with torch.no_grad():
            logits=torch.stack([m(a) for m,_,_ in trials]).mean(0)
        runs[k]=([m for m,_,_ in trials],[s for _,s,_ in trials],logits)
        records[k]=dict(trials=[r for _,_,r in trials],val_loss=F.binary_cross_entropy_with_logits(logits,b).item())
    winner=min(kinds,key=lambda k:records[k]["val_loss"])
    logits=runs[winner][2]
    temp=min([1.,1.5,2.,.75],key=lambda t:float(((torch.sigmoid(logits/t)-b)**2).mean()))
    prob=torch.sigmoid(logits/temp)
    cut=next((t for t in [.65,.70,.75,.80,.85,.90] if not ((prob>=t)&(b==0)).any()),.9)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    c=dict(winner=winner,temp=temp,cut=cut,version=version,base_sha=sha(private/"change.pt"),states={k:v[1] for k,v in runs.items()})
    torch.save(c,lock)
    selection=dict(winner=winner,temp=temp,cut=cut,sha=sha(lock),val=measurements(prob,b,cut),raw_val=measurements(logits.sigmoid(),b,.65),records=records)
    (out/"selection.json").write_text(json.dumps(selection,indent=2))
    print(winner,temp,cut,selection["val"])
    t,u=dataset("test")
    with torch.no_grad():
        results={k:measurements(torch.stack([m(t) for m in v[0]]).mean(0).sigmoid(),u,.65) for k,v in runs.items()}
        results["selected"]=measurements((torch.stack([m(t) for m in runs[winner][0]]).mean(0)/temp).sigmoid(),u,cut)
        results["last_frame"]=measurements(t[:,-1,0],u,.65)
    (out/"test.json").write_text(json.dumps(results,indent=2))
    print(results)
if __name__=="__main__":main()
