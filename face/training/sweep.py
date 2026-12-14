"""Development only. No test evaluation."""
from .runtime import resolve
from .train import fit,predict,macro,names,synthetic
from pathlib import Path
import torch,json,random,time,gc,hashlib
root=Path("reports/batches")
seeds=[311,419,521]
sizes=[32,64,128,256]
def main():
    resolve("cuda")
    root.mkdir(exist_ok=True,parents=True)
    plan=dict(seeds=seeds,batches=sizes,epochs=15,patience=3,lr=.002,models=names,
              selection="minimum mean best validation subject MAE per model, then median elapsed time",
              default="minimum equal-weight mean across 12 standalone architectures",
              version=str(torch.__version__),gpu=torch.cuda.get_device_name(),
              code={k:hashlib.sha256(next(Path("face").glob("*/"+k+".py")).read_bytes()).hexdigest() for k in ["runtime","train","models","sweep"]})
    file=root/"plan.json"
    if file.exists() and json.loads(file.read_text())!=plan: raise ValueError("plan changed")
    file.write_text(json.dumps(plan,indent=2))
    for seed in seeds:
        raw=synthetic(16,seed)
        def part(k):
            d=raw[k]
            return (*d.tensors,torch.arange(len(d))//40)
        train,val=part("train"),part("val")
        jobs=[(k,b) for k in names for b in sizes]
        random.Random(seed).shuffle(jobs)
        for k,batch in jobs:
            out=root/str(seed)/str(batch)
            out.mkdir(exist_ok=True,parents=True)
            dest=out/(k+".json")
            if dest.exists(): continue
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            net,info=fit(k,train,val,out/(k+".pt"),seed,15,.002,"cuda",batch)
            torch.cuda.synchronize()
            info.update(wall=time.perf_counter()-start,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                        reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
            pred=predict(net,*val[:2])
            info["best"]=min(x[1] for x in info["curve"])
            assert abs(macro(pred,*val[2:]).mean()-info["best"])<1e-5
            if k in ("gru","hybrid"): info["val_pred"]=pred.tolist()
            dest.write_text(json.dumps(info))
            print(seed,k,batch,len(info["curve"]),round(info["best"],5),flush=True)
            del net
        for b in sizes:
            folder=root/str(seed)/str(b)
            u,v=[torch.tensor(json.loads((folder/(k+".json")).read_text())["val_pred"]) for k in ("gru","hybrid")]
            scores=[float(macro(u.lerp(v,i/10),*val[2:]).mean()) for i in range(11)]
            (folder/"blend.json").write_text(json.dumps(dict(best=min(scores),beta=scores.index(min(scores))/10)))
if __name__=="__main__": main()
