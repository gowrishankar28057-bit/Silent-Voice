"""Non-face synthetic tiles for a frozen encoder pipeline check only."""
from .runtime import resolve
from .sweep import root,seeds,sizes
from .image import fit,encoder
from .models import synthetic,SCALE
import json,time,torch
from torch.nn.functional import interpolate

@torch.no_grad()
def tiles(net,part):
    a,q,y=part.tensors
    # Two rows encode observed final intensities and quality. Never encode labels.
    x=torch.stack([a[:,-1]/SCALE,q[:,-1]],1).unsqueeze(1)
    features=[]
    for z in x.split(16):
        rgb=interpolate(z.cuda(),(224,224)).expand(-1,3,-1,-1)
        mean=rgb.new_tensor([.485,.456,.406])[None,:,None,None]
        std=rgb.new_tensor([.229,.224,.225])[None,:,None,None]
        features.append(net((rgb-mean)/std).cpu())
    return torch.cat(features),y,torch.arange(len(y))//40

def main():
    resolve("cuda")
    net=encoder().cuda()
    for seed in seeds:
        raw=synthetic(16,seed)
        torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        data={k:tiles(net,raw[k]) for k in ("train","val")}
        extract=time.perf_counter()-start
        peak=torch.cuda.max_memory_allocated()/2**20
        for b in sizes:
            out=root/str(seed)/str(b)
            out.mkdir(exist_ok=True,parents=True)
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            info=fit(data,out/"tiles.pt",seed,15,"cuda",b,True)
            torch.cuda.synchronize()
            info.update(wall=time.perf_counter()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                        best=min(info["val_curve"]),extract_seconds=extract,extract_MiB=peak)
            (out/"tiles.json").write_text(json.dumps(info))
            print(seed,b,info["best"])
if __name__=="__main__": main()
