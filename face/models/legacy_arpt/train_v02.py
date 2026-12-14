"""Synthetic AU reconstruction benchmark. Not a clinical tool."""
import argparse, json, math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from v01 import pspi,SCALE,GRUBaseline,ARPT,pack,evaluate,train

class ARPTv2(nn.Module):
    def __init__(self,window=16,d=32):
        super().__init__(); self.window=window
        self.embed=nn.Linear(12,d); self.pos=nn.Parameter(torch.zeros(1,window,d))
        self.qkv=nn.Linear(d,3*d)
        self.head=nn.Sequential(nn.Linear(d+12+36+1,64),nn.LayerNorm(64),nn.GELU(),nn.Linear(64,32),nn.GELU(),nn.Linear(32,1))
        self.register_buffer('scales',SCALE.clone()); self.register_buffer('decay',torch.tensor([.2,.65,2.]))
    def forward(self,a,q):
        x=(a/self.scales).masked_fill(q<=0,0); n=x.shape[1]
        age=torch.arange(n-1,-1,-1,device=x.device,dtype=x.dtype)
        wt=torch.exp(-age[None,:,None]*self.decay[:,None,None])[None]*q[:,None]
        den=wt.sum(2); pooled=(wt*x[:,None]).sum(2)/den.clamp_min(1e-6)
        prior=pspi(pooled[:,1]*self.scales)
        z=self.embed(torch.cat((x,q),-1))+self.pos[:,:n]
        query,key,value=self.qkv(z).chunk(3,-1); fq=q.mean(-1)
        logits=query[:,-1:]@key.transpose(-1,-2)/math.sqrt(z.shape[-1])+fq.clamp_min(1e-6).log()[:,None]
        weights=logits.masked_fill(fq[:,None]<=0,-1e9).softmax(-1)*(fq[:,None]>0)
        ctx=(weights@value).squeeze(1)
        f=torch.cat((ctx,x[:,-1],q[:,-1],pooled.flatten(1),(den/den.amax(1,keepdim=True).clamp_min(1e-6)).flatten(1),prior[:,None]/16),-1)
        return (prior+4*self.head(f).squeeze(-1)).clamp(0,16)

def synthetic(window,seed):
    rng=np.random.default_rng(seed); parts={k:[] for k in ('train','val','test')}
    for subject in range(45):
        split='train' if subject<30 else 'val' if subject<37 else 'test'; bias=rng.normal(0,.12,6)
        for _ in range(40):
            t=np.arange(window); level=rng.uniform(0,1); center=rng.uniform(0,window)
            if rng.random()<.2: true=np.zeros((window,6))
            else:
                activation=level*np.exp(-.5*((t-center)/rng.uniform(3,10))**2)
                true=np.clip(activation[:,None]*rng.uniform(.4,1.2,(1,6))+rng.normal(0,.06,(window,6)),0,1)
                true[:,-1]=(true[:,-1]>.45).astype(float)
            scales=np.array([5,5,5,5,5,1]); target=float(pspi(torch.tensor(true*scales,dtype=torch.float32))[-1])
            q=rng.uniform(.45,1,(window,6)); q[rng.random(q.shape)<.15]=0
            if not q[-1].any(): q[-1,0]=.8
            obs=np.clip(true+bias+rng.normal(0,.24*(1-q)+.06,q.shape),0,1)*scales; obs[q==0]=0
            parts[split].append((obs,q,target))
    return pack(parts)

@torch.no_grad()
def metrics(model,data):
    result=evaluate(model,data,'cpu'); pred=[]; ref=[]
    for a,q,y in DataLoader(data,batch_size=64):
        pred.append(pspi(a[:,-1]) if model is None else model(a,q)); ref.append(y)
    p,y=torch.cat(pred),torch.cat(ref); zero=y==0
    result['zero_reference_n']=int(zero.sum()); result['zero_reference_mae']=float(p[zero].abs().mean()) if zero.any() else None
    return result

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--seeds',nargs='+',type=int,default=[73,137,233]); parser.add_argument('--epochs',type=int,default=15); parser.add_argument('--out',default='results'); parser.add_argument('--dev-only',action='store_true'); args=parser.parse_args()
    torch.set_num_threads(2); out=Path(args.out); out.mkdir(parents=True,exist_ok=True); results=[]
    for seed in args.seeds:
        data=synthetic(16,seed); record={'seed':seed,'epochs':args.epochs,'mode':'synthetic','split_subjects':[30,7,8],'models':{}}
        split='val' if args.dev_only else 'test'; record['split']=split; record['models']['fixed_pspi']=metrics(None,data[split])
        for name,cls in [('gru',GRUBaseline),('arpt_v01',ARPT),('arpt_v02',ARPTv2)]:
            torch.manual_seed(seed); model=train(cls(),data,args.epochs,'cpu',seed); m=metrics(model,data[split]); m['parameters']=sum(p.numel() for p in model.parameters()); record['models'][name]=m
            torch.save({'state_dict':model.state_dict(),'window':16,'mode':'synthetic','model':name},out/f'{name}_{seed}.pt'); print(seed,name,split,m,flush=True)
        results.append(record); (out/'metrics.json').write_text(json.dumps(results,indent=2))
if __name__=='__main__': main()
