"""Hybrid GRU + reliability prior + attention benchmark on fresh synthetic subjects."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader
from v01 import GRUBaseline,train,pspi,SCALE
from train_v02 import ARPTv2,synthetic,metrics

class Hybrid(nn.Module):
    def __init__(self,window=16,d=48):
        super().__init__(); self.window=window
        self.gru=nn.GRU(12,d,batch_first=True)
        self.key=nn.Linear(d,16); self.query=nn.Linear(d,16)
        self.head=nn.Sequential(nn.Linear(2*d+12+18+1,48),nn.GELU(),nn.Linear(48,1))
        self.register_buffer('scales',SCALE.clone()); self.register_buffer('decay',torch.tensor([.2,.65,2.]))
    def forward(self,a,q):
        x=(a/self.scales).masked_fill(q<=0,0); h,_=self.gru(torch.cat((x,q),-1)); last=h[:,-1]
        age=torch.arange(x.shape[1]-1,-1,-1,device=x.device,dtype=x.dtype)
        wt=torch.exp(-age[None,:,None]*self.decay[:,None,None])[None]*q[:,None]
        pooled=(wt*x[:,None]).sum(2)/wt.sum(2).clamp_min(1e-6)
        prior=pspi(pooled[:,1]*self.scales)
        fq=q.mean(-1); logits=(self.key(h)*self.query(last)[:,None]).sum(-1)/4+fq.clamp_min(1e-6).log()
        weights=logits.masked_fill(fq<=0,-1e9).softmax(-1)*(fq>0)
        context=(weights[:,:,None]*h).sum(1)
        feat=torch.cat((last,context,x[:,-1],q[:,-1],pooled.flatten(1),prior[:,None]/16),-1)
        return (prior+4*self.head(feat).squeeze(-1)).clamp(0,16)

class Blend(nn.Module):
    def __init__(self,gru,hybrid,weight):
        super().__init__(); self.gru=gru; self.hybrid=hybrid; self.weight=weight
    def forward(self,a,q): return (1-self.weight)*self.gru(a,q)+self.weight*self.hybrid(a,q)

@torch.no_grad()
def select_blend(gru,hybrid,val):
    gru.eval(); hybrid.eval(); g,h,y=[],[],[]
    for a,q,t in DataLoader(val,batch_size=64): g.append(gru(a,q));h.append(hybrid(a,q));y.append(t)
    g,h,y=map(torch.cat,(g,h,y)); candidates=[i/10 for i in range(11)]
    return min(candidates,key=lambda w:((1-w)*g+w*h-y).abs().mean().item())

def main():
    p=argparse.ArgumentParser(); p.add_argument('--seeds',nargs='+',type=int,default=[311,419,521]);p.add_argument('--epochs',type=int,default=15);p.add_argument('--out',default='hybrid_results');args=p.parse_args()
    torch.set_num_threads(2);out=Path(args.out);out.mkdir(exist_ok=True,parents=True);records=[]
    for seed in args.seeds:
        data=synthetic(16,seed); models={}; record={'seed':seed,'epochs':args.epochs,'mode':'synthetic','split_subjects':[30,7,8],'models':{'fixed_pspi':metrics(None,data['test'])}}
        for name,cls in [('gru',GRUBaseline),('hybrid',Hybrid),('gru_wide',lambda: GRUBaseline(67))]:
            torch.manual_seed(seed); model=train(cls(),data,args.epochs,'cpu',seed); models[name]=model
            m=metrics(model,data['test']);m['parameters']=sum(x.numel() for x in model.parameters());record['models'][name]=m
            torch.save({'state_dict':model.state_dict(),'mode':'synthetic','window':16},out/f'{name}_{seed}.pt')
        w=select_blend(models['gru'],models['hybrid'],data['val']); record['hybrid_blend_weight']=w
        record['models']['blend']=metrics(Blend(models['gru'],models['hybrid'],w),data['test']);records.append(record)
        print(json.dumps(record),flush=True);(out/'metrics.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':main()
