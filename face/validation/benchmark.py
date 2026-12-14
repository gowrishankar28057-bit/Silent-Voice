"""FP32 synthetic timings. No camera, downloads or biomedical data."""
import argparse,json,time,statistics,gc
from pathlib import Path
import torch
from torch import nn
from .models import names,Network,synthetic,pspi
from .camera import encoder,regressor
from v01 import ARPT
from train_v02 import ARPTv2
from train_hybrid import Blend
from .experimental_image_baseline import FaceModel

class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=encoder()
        self.head=regressor()
    def forward(self,x):
        return 16*self.head(self.net(x)).flatten()

class Constant(nn.Module):
    def __init__(self,value):
        super().__init__()
        self.register_buffer("value",value)
    def forward(self,a,q):
        return self.value.expand(len(a))

class Fixed(nn.Module):
    def forward(self,a,q):
        return pspi(a[:,-1].masked_fill(q[:,-1]==0,0))

def network(k):
    if k in names:
        model=Network(k)
        path=Path("reports/corrected/311")/f"{k}_0.002.pt"
        model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["state"])
        return model
    if k=="blend": return Blend(network("gru"),network("hybrid"),.2)
    if k=="legacy_clip":
        m=FaceModel(pretrained=False)
        m.encoder=encoder()
        return m
    return dict(fixed=Fixed,legacy_v1=ARPT,legacy_v2=ARPTv2,resnet18=Direct)[k]()

def bench(k,dev,data,reference,batch=32):
    torch.manual_seed(733)
    a,q,y=data

    if k=="resnet18":
        batch=8
        args=(torch.randn(batch,3,224,224),)
    elif k=="legacy_clip":
        batch=2
        args=(torch.randn(batch,8,3,224,224),)
    else: args=(a[:batch],q[:batch])
    model=Constant(getattr(y,k)()) if k in ("mean","median") else network(k)
    cuda=dev=="cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    sync=torch.cuda.synchronize if cuda else lambda:None
    args=tuple(x.to(dev) for x in args)
    target=y[:batch].to(dev)
    model.to(dev).eval()
    def measure(fn,n):
        for _ in range(3): fn()
        sync()
        samples=[]
        for _ in range(n):
            t=time.perf_counter()
            result=fn()
            sync()
            samples.append((time.perf_counter()-t)*1000)
        if not torch.isfinite(result).all(): raise ValueError(k)
        return statistics.median(samples)
    slow=k in ("legacy_clip","resnet18")
    row=dict(batch=batch,params=sum(p.numel() for p in model.parameters()))
    with torch.inference_mode():
        out=model(*args)
        assert out.shape==(batch,) and torch.isfinite(out).all()
        row["output"]=out.cpu().tolist()
        if reference:
            ref=torch.tensor(reference[k]["output"])
            row["max_diff"]=float((ref-out.cpu()).abs().max())
            torch.testing.assert_close(out.cpu(),ref,atol=1e-4,rtol=1e-5)
        single=tuple(x[:1] for x in args)
        row["ms_one"]=measure(lambda:model(*single),9 if slow else 51)
        row["inference_per_s"]=batch*1000/measure(lambda:model(*args),7 if slow else 31)
    if k not in ("blend","mean","median","fixed"):
        model.train()
        if slow: model.encoder.eval() if k=="legacy_clip" else model.net.eval()
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.002)
        def step():
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.smooth_l1_loss(model(*args),target)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            return loss.detach()
        row["train_per_s"]=batch*1000/measure(step,7 if slow else 21)
        assert all(torch.isfinite(p).all() for p in model.parameters())
    if cuda: row["peak_allocated_MiB"]=torch.cuda.max_memory_allocated()/2**20
    return row

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("device",choices=["cpu","cuda"])
    parser.add_argument("--large",action="store_true")
    args=parser.parse_args()
    dev=args.device
    folder=Path("reports/compute") / ("large" if args.large else ".")
    folder.mkdir(exist_ok=True,parents=True)
    reference=None
    if dev=="cuda":
        assert torch.cuda.is_available()
        reference=json.loads((folder/"cpu.json").read_text())["results"]
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    data=synthetic(16,311)["train"].tensors
    report=dict(torch=str(torch.__version__),device=torch.cuda.get_device_name() if reference else "CPU 2 threads",results={})
    for k in names+["blend","fixed","mean","median","legacy_v1","legacy_v2","resnet18","legacy_clip"]:
        gc.collect()
        if args.large and k in ("legacy_clip","resnet18"): continue
        row=bench(k,dev,data,reference,256 if args.large else 32)
        report["results"][k]=row
        (folder/f"{dev}.json").write_text(json.dumps(report,indent=2))
        print(k,round(row["ms_one"],4),round(row.get("train_per_s",0),1),flush=True)
