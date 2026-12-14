"""Frame-level frozen ResNet regression. No network or automatic deployment."""
import csv,hashlib,json,argparse,time
from collections import Counter
from pathlib import Path
from .runtime import options,resolve
from .camera import encoder,detector,crop,feature,regressor,contract,cv2,torch
from .train import summary,macro

def read(path,device='cpu'):
    net,det=encoder().to(device),detector()
    groups,clips,seen,hashes={},{},set(),set()
    parts={k:[] for k in ("train","val","test")}
    count={k:Counter() for k in parts}
    with path.open(encoding="utf-8-sig",newline="") as stream:
        for row in csv.DictReader(stream):
            s,c,k=[row[key].strip() for key in ("subject","clip","split")]
            if k not in parts or not s or not c or groups.setdefault(s,k)!=k or clips.setdefault(c,s)!=s:
                raise ValueError("split or clip leakage")
            f=int(row["frame"])
            y=float(row["target"])
            if (c,f) in seen or f<0 or not 0<=y<=16 or row["reference"]!="human_pspi": raise ValueError("frame/target")
            seen.add((c,f))
            file=(path.parent/row["image"]).resolve()
            if not file.is_relative_to(path.parent.resolve()) or file.suffix.lower() not in {".png",".jpg",".jpeg"}:
                raise ValueError("image location")
            digest=hashlib.sha256(file.read_bytes()).digest()
            if digest in hashes: raise ValueError("duplicate image")
            hashes.add(digest)
            patch,status,_=crop(cv2.imread(str(file)),det)
            count[k][status]+=1
            if patch is not None:
                parts[k].append((feature(net,patch)[0].cpu(),torch.tensor(y),s))
    ids={s:i for i,s in enumerate(sorted(groups))}
    if any(not v for v in parts.values()) or set(ids)!={r[2] for v in parts.values() for r in v}:
        raise ValueError("missing eligible subjects")
    return {k:(torch.stack(x),torch.stack(y),torch.tensor([ids[s] for s in g]))
            for k,v in parts.items() for x,y,g in [list(zip(*v))]},count

def fit(data,out,seed,epochs=30,device='cpu',batch=32,synthetic=False):
    device=resolve(device)
    torch.manual_seed(seed)
    model=regressor().to(device)
    x,y,_=data["train"]
    v,t,h=data["val"]
    x,y,v=x.to(device),y.to(device),v.to(device)
    best=float("inf")
    curve=[]
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    for i in range(epochs):
        for j in torch.randperm(len(x)).split(batch):
            j=j.to(device)
            loss=torch.nn.functional.smooth_l1_loss(16*model(x[j]).flatten(),y[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            score=float(macro(16*model(v).flatten().cpu(),t,h).mean())
        curve.append(score)
        if score<best:
            best=score
            torch.save(dict(state={k:z.cpu() for k,z in model.state_dict().items()},device=device,batch=batch,mode="synthetic" if synthetic else "authorized_frame_pspi",reviewed=False,
                            contract=contract,epoch=i+1,seed=seed),out)
        elif len(curve)-1-curve.index(best)>=4: break
    model.load_state_dict(torch.load(out,weights_only=True)["state"])
    if synthetic: return dict(val_curve=curve)
    b,r,g=data["test"]
    with torch.no_grad():
        return dict(val_curve=curve,test=summary(16*model(b.to(device)).flatten().cpu(),r,g),
                    median=summary(y.cpu().median().expand_as(r),r,g))

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("manifest",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--authorized-reviewed",action="store_true",required=True)
    args=options(parser)
    if any(p.resolve().is_relative_to(Path(__file__).resolve().parents[2]) for p in (args.manifest,args.out)):
        parser.error("private paths required")
    args.out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    data,counts=read(args.manifest,args.device)
    result=dict(device=args.device,batch=args.batch,counts=counts,extract_seconds=time.perf_counter()-start)
    for seed in (311,419,521):
        result[seed]=fit(data,args.out/f"image_{seed}.pt",seed,device=args.device,batch=args.batch)
    (args.out/"report.json").write_text(json.dumps(result,indent=2))
