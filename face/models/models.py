import sys
from pathlib import Path
import torch
from torch import nn
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"models/legacy_arpt"))
from train_hybrid import Hybrid, GRUBaseline, pspi, SCALE
from train_v02 import synthetic
from v01 import AU
sys.path.pop(0)

names="gru wide matched lstm cnn transformer hybrid no_prior no_attention no_quality_bias single_scale adaptive".split()

class Variant(Hybrid):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=="adaptive":
            self.log_rate=nn.Parameter(self.decay.log().clone())

    def forward(self,a,q):
        k=self.kind
        x=a/self.scales
        h,_=self.gru(torch.cat([x,q],-1))
        last=h[:,-1]
        age=torch.arange(15,-1,-1,device=a.device)
        rate=self.log_rate.exp() if k=="adaptive" else self.decay
        if k=="single_scale":
            rate=rate[1].expand(3)
        w=(-rate[:,None,None]*age[:,None]).exp()*q[:,None]
        pool=(w*x[:,None]).sum(2)/w.sum(2).clamp_min(1e-6)
        prior=pspi(pool[:,1]*self.scales)
        fq=q.mean(-1)
        logits=(self.key(h)*self.query(last)[:,None]).sum(-1)/4
        if k!="no_quality_bias":
            logits=logits+fq.clamp_min(1e-6).log()
        ctx=(logits.masked_fill(fq==0,-1e9).softmax(1)[:,:,None]*h).sum(1)
        if k=="no_attention":
            ctx=torch.zeros_like(ctx)
        if k=="no_prior":
            prior=torch.zeros_like(prior)
        z=self.head(torch.cat([last,ctx,x[:,-1],q[:,-1],pool.flatten(1),prior[:,None]/16],1)).flatten()
        return 16*z.sigmoid() if k=="no_prior" else (prior+4*z).clamp(0,16)

class Network(nn.Module):
    def __init__(self,k):
        super().__init__()
        self.k=k
        if k in ("gru","wide","matched"):
            self.core=GRUBaseline(dict(gru=48,wide=67,matched=85)[k])
        elif k=="hybrid":
            self.core=Hybrid()
        elif k=="lstm":
            self.core=nn.LSTM(12,48,batch_first=True)
            self.head=nn.Linear(48,1)
        elif k=="cnn":
            self.core=nn.Sequential(nn.Conv1d(12,48,5),nn.GELU(),nn.Conv1d(48,48,5),nn.GELU(),nn.Flatten(),nn.Linear(384,1))
        elif k=="transformer":
            self.pos=nn.Parameter(torch.randn(1,16,32)*.02)
            self.embed=nn.Linear(12,32)
            self.core=nn.TransformerEncoder(nn.TransformerEncoderLayer(32,4,64,0.,batch_first=True),2)
            self.head=nn.Linear(32,1)
        elif k in names:
            self.core=Variant(k)
        else:
            raise ValueError(k)

    def forward(self,a,q):
        if a.shape!=q.shape or a.ndim!=3 or a.shape[1:]!=(16,6):
            raise ValueError("expected batch x 16 x 6")
        a=a.masked_fill(q==0,0)
        if self.k not in ("lstm","cnn","transformer"):
            return self.core(a,q)
        x=torch.cat([a/SCALE.to(a),q],2)
        if self.k=="cnn":
            z=self.core(x.transpose(1,2))
        elif self.k=="lstm":
            z=self.head(self.core(x)[0][:,-1])
        else:
            z=self.head(self.core(self.embed(x)+self.pos)[:,-1])
        return 16*z.flatten().sigmoid()
