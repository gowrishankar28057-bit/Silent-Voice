"""ARPT v0.1: AU-input research prototype, not a clinical tool."""
import argparse, csv, json, math, random
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

AU = ['au4','au6','au7','au9','au10','au43']
GROUPS = [[0],[1,2],[3,4],[5]]
SCALE = torch.tensor([5.,5.,5.,5.,5.,1.])

def pspi(a):
    return a[...,0]+torch.maximum(a[...,1],a[...,2])+torch.maximum(a[...,3],a[...,4])+a[...,5]

def inputs(a,q):
    return torch.cat([a/SCALE.to(a),q],dim=-1)

class GRUBaseline(nn.Module):
    def __init__(self,d=48):
        super().__init__(); self.rnn=nn.GRU(12,d,batch_first=True); self.out=nn.Linear(d,1)
    def forward(self,a,q):
        h,_=self.rnn(inputs(a,q)); return 16*torch.sigmoid(self.out(h[:,-1]).squeeze(-1))

class ARPT(nn.Module):
    def __init__(self,window=16,d=48):
        super().__init__(); self.window=window; self.d=d
        self.regions=nn.ModuleList([nn.Sequential(nn.Linear(2*len(g),d),nn.GELU(),nn.Linear(d,d)) for g in GROUPS])
        self.region_score=nn.Linear(d,1)
        self.pos=nn.Parameter(torch.zeros(1,window,d)); nn.init.normal_(self.pos,std=.02)
        self.qkv=nn.Linear(d,3*d); self.proj=nn.Linear(d,d)
        self.norm1=nn.LayerNorm(d); self.norm2=nn.LayerNorm(d)
        self.ff=nn.Sequential(nn.Linear(d,2*d),nn.GELU(),nn.Linear(2*d,d))
        self.head=nn.Linear(d,1); nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)
    def forward(self,a,q):
        z=inputs(a,q); rs=[]; rq=[]
        for g,enc in zip(GROUPS,self.regions):
            rs.append(enc(torch.cat([z[...,g],q[...,g]],-1)))
            rq.append(q[...,g].mean(-1))
        r=torch.stack(rs,-2); quality=torch.stack(rq,-1)
        weights=self.region_score(r).squeeze(-1)+torch.log(quality.clamp_min(1e-6))
        weights=weights.masked_fill(quality<=0,-1e9).softmax(-1)*(quality>0)
        weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-6)
        h=(r*weights.unsqueeze(-1)).sum(-2)+self.pos[:,:a.shape[1]]
        query,key,value=self.qkv(h).chunk(3,-1)
        fq=quality.mean(-1); logits=query@key.transpose(-2,-1)/math.sqrt(self.d)
        logits=logits+torch.log(fq.clamp_min(1e-6)).unsqueeze(1)
        logits=logits.masked_fill(fq.unsqueeze(1)<=0,-1e9)
        attn=logits.softmax(-1)*(fq.unsqueeze(1)>0)
        attn=attn/attn.sum(-1,keepdim=True).clamp_min(1e-6)
        h=self.norm1(h+self.proj(attn@value)); h=self.norm2(h+self.ff(h))
        prior=pspi(a[:,-1]); delta=4*torch.tanh(self.head(h[:,-1]).squeeze(-1))
        return (prior+delta).clamp(0,16)

def synthetic(window,seed):
    rng=np.random.default_rng(seed); parts={k:[] for k in ['train','val','test']}
    for subject in range(30):
        split='train' if subject<20 else 'val' if subject<25 else 'test'
        bias=rng.normal(0,.12,6)
        for _ in range(40):
            t=np.arange(window); level=rng.uniform(0,1); center=rng.uniform(0,window)
            activation=level*np.exp(-.5*((t-center)/rng.uniform(3,10))**2)
            true=np.clip(activation[:,None]*rng.uniform(.4,1.2,(1,6))+rng.normal(0,.06,(window,6)),0,1)
            true[:,-1]=(true[:,-1]>.45).astype(float)
            scales=np.array([5,5,5,5,5,1]); target=pspi(torch.tensor(true*scales,dtype=torch.float32))[-1]
            q=rng.uniform(.45,1,(window,6)); q[rng.random(q.shape)<.15]=0
            if not q[-1].any(): q[-1,0]=.8
            obs=np.clip(true+bias+rng.normal(0,.24*(1-q)+.06,q.shape),0,1)*scales
            obs[q==0]=0
            parts[split].append((obs,q,float(target)))
    return pack(parts)

def pack(parts):
    out={}
    for k,rows in parts.items():
        if not rows: raise ValueError(f'No windows in {k}; check split and sequence length')
        a,q,y=zip(*rows); out[k]=TensorDataset(torch.tensor(np.array(a),dtype=torch.float32),torch.tensor(np.array(q),dtype=torch.float32),torch.tensor(y,dtype=torch.float32))
    return out

def load_csv(path,window,stride):
    groups=defaultdict(list); subjects={}; parts={k:[] for k in ['train','val','test']}
    with open(path,newline='',encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            subject,clip,split=r['subject'],r['clip'],r['split']
            if split not in parts: raise ValueError('split must be train/val/test')
            if subjects.setdefault(subject,split)!=split: raise ValueError('Subject leakage across splits')
            a=np.array([float(r[k]) for k in AU]); q=np.array([float(r['q_'+k]) for k in AU]); y=float(r['target'])
            if not np.isfinite(np.r_[a,q,y]).all() or (a<0).any() or (a>np.array([5,5,5,5,5,1])).any() or (q<0).any() or (q>1).any() or not 0<=y<=16: raise ValueError('Invalid AU, quality or target')
            a[q==0]=0; groups[(subject,clip,split)].append((int(r['frame']),a,q,y))
    for (_,_,split),rows in groups.items():
        rows.sort(key=lambda r:r[0]); frames=[r[0] for r in rows]
        if len(frames)!=len(set(frames)): raise ValueError('Duplicate frames')
        for i in range(window,len(rows)+1,stride):
            w=rows[i-window:i]
            if w[-1][0]-w[0][0]!=window-1: continue
            if not w[-1][2].any(): continue
            parts[split].append((np.stack([r[1] for r in w]),np.stack([r[2] for r in w]),w[-1][3]))
    return pack(parts)

@torch.no_grad()
def evaluate(model,data,device):
    if model is not None: model.eval()
    pred=[]; ref=[]
    for a,q,y in DataLoader(data,batch_size=64):
        a,q=a.to(device),q.to(device); p=pspi(a[:,-1]) if model is None else model(a,q)
        pred.append(p.cpu()); ref.append(y)
    p,y=torch.cat(pred),torch.cat(ref); e=p-y; pos=y>0
    return {'mae':float(e.abs().mean()),'rmse':float(e.square().mean().sqrt()),'positive_mae':float(e[pos].abs().mean()) if pos.any() else None,'n_windows':len(y)}

def train(model,data,epochs,device,seed):
    model.to(device); opt=torch.optim.AdamW(model.parameters(),lr=.002); best=math.inf; state=None
    loader=DataLoader(data['train'],batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(seed))
    for epoch in range(epochs):
        model.train()
        for a,q,y in loader:
            a,q,y=a.to(device),q.to(device),y.to(device); p=model(a,q)
            loss=nn.functional.smooth_l1_loss(p,y,beta=1.)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.); opt.step()
        val=evaluate(model,data['val'],device)['mae']
        if val<best: best=val; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state); return model

@torch.no_grad()
def predict(model,a,q,min_quality=.35):
    """One trailing window, heuristic gate only (not calibrated confidence)."""
    a=torch.as_tensor(a,dtype=torch.float32); q=torch.as_tensor(q,dtype=torch.float32)
    if a.shape!=q.shape or a.ndim!=2 or a.shape[1]!=6 or a.shape[0]!=model.window: raise ValueError('Expected [window,6] arrays')
    if not torch.isfinite(a).all() or not torch.isfinite(q).all() or (q<0).any() or (q>1).any() or (a<0).any() or (a>SCALE).any(): raise ValueError('Invalid AU inputs')
    quality=float(q[-1].mean()); coverage=sum(bool((q[-1,g]>0).any()) for g in GROUPS)
    if quality<min_quality or coverage<3: return {'status':'insufficient_input','score':None,'input_quality':quality}
    a=a.masked_fill(q==0,0); model.eval(); device=next(model.parameters()).device
    score=float(model(a[None].to(device),q[None].to(device))[0]); return {'status':'research_estimate','score':score,'input_quality':quality}

def main():
    p=argparse.ArgumentParser(); g=p.add_mutually_exclusive_group(required=True); g.add_argument('--demo',action='store_true'); g.add_argument('--csv'); p.add_argument('--epochs',type=int,default=8); p.add_argument('--window',type=int,default=16); p.add_argument('--stride',type=int,default=4); p.add_argument('--seed',type=int,default=42); p.add_argument('--out',default='runs/arpt'); args=p.parse_args()
    if min(args.epochs,args.window,args.stride)<1: p.error('epochs/window/stride must be positive')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.set_num_threads(2)
    device='cuda' if torch.cuda.is_available() else 'cpu'; data=synthetic(args.window,args.seed) if args.demo else load_csv(args.csv,args.window,args.stride)
    mode='synthetic_demo' if args.demo else 'user_supplied_data_unverified'; results={'mode':mode,'seed':args.seed,'window':args.window,'metrics':{}}
    results['metrics']['fixed_pspi']=evaluate(None,data['test'],device)
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    for name,model in [('gru',GRUBaseline()),('arpt',ARPT(args.window))]:
        model=train(model,data,args.epochs,device,args.seed); results['metrics'][name]=evaluate(model,data['test'],device)
        torch.save({'state_dict':model.state_dict(),'window':args.window,'mode':mode},out/(name+'.pt'))
        if name=='arpt':
            a,q,_=data['test'][0]; results['example_inference']=predict(model,a,q); results['missing_input_test']=predict(model,a,torch.zeros_like(q)); assert results['missing_input_test']['score'] is None
    (out/'metrics.json').write_text(json.dumps(results,indent=2)); print(json.dumps(results,indent=2))
if __name__=='__main__': main()
