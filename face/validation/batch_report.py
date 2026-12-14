from .sweep import root,seeds,sizes,names
import csv,json,statistics as st
from PIL import Image,ImageDraw,ImageFont

def save(file,rows):
    with (root/file).open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def main():
    trials=[]
    stats=[]
    chosen={}
    for k in names+["blend","tiles"]:
        for b in sizes:
            group=[]
            for seed in seeds:
                obj=json.loads((root/str(seed)/str(b)/(k+".json")).read_text())
                vals=obj.get("val_curve") or [v[1] for v in obj.get("curve",[])]
                t=dict(model=k,batch=b,seed=seed,mae=obj["best"],best_epoch=vals.index(min(vals))+1 if vals else None,
                    epochs=len(vals),initial=vals[0] if vals else None,last=vals[-1] if vals else None,
                    seconds=obj.get("wall"),peak_MiB=obj.get("peak_MiB"),beta=obj.get("beta"))
                trials.append(t)
                group.append(t)
            def agg(key,fn=st.mean):
                return fn([v[key] for v in group]) if group[0][key]!=None else None
            stats.append(dict(model=k,batch=b,mae=agg("mae"),sd=agg("mae",st.stdev),mean_best_epoch=agg("best_epoch"),
                capped=sum(v["epochs"]==15 for v in group),median_seconds=agg("seconds",st.median),max_MiB=agg("peak_MiB",max)))
        chosen[k]=min(stats[-4:],key=lambda t:(t["mae"],t["median_seconds"] or 0))
    save("trials.csv",trials)
    save("summary.csv",stats)
    overall=[]
    for b in sizes:
        group=[t for t in trials if t["batch"]==b and t["model"] in names]
        overall.append(dict(batch=b,mae=st.mean(t["mae"] for t in group),seconds=sum(t["seconds"] for t in group),
            peak_MiB=max(t["peak_MiB"] for t in group),mean_best_epoch=st.mean(t["best_epoch"] for t in group),
            hit_limit=sum(t["epochs"]==15 for t in group),best_at_limit=sum(t["best_epoch"]==15 for t in group)))
    save("overall.csv",overall)
    default=min(overall,key=lambda t:t["mae"])
    (root/"selected.json").write_text(json.dumps(dict(default=default,per_model=chosen),indent=2))
    print(overall)
    print({k:v["batch"] for k,v in chosen.items()})
    print([v for v in stats if v["model"]=="hybrid"])
    im=Image.new("RGB",(1260,1100),"#f6f8fa")
    d=ImageDraw.Draw(im)
    def label(x,y,text,size=17,color="#183652"):
        d.text((x,y),text,fill=color,font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",size))
    label(35,18,"GPU training   /   Synthetic validation MAE by epoch",31)
    label(35,66,"Average of three seeds. Best validation value so far, held after stopping. Each panel has its own scale.",18)
    colors=["#00689e","#e26c12","#098267","#933f90"]
    for j,b in enumerate(sizes): label(35+175*j,100,f"Batch {b}",19,colors[j])
    for i,k in enumerate(names):
        x,y=35+i%3*410,150+i//3*235
        label(x,y,k+"    /    best batch "+str(chosen[k]["batch"]),18)
        curves=[]
        for b in sizes:
            series=[]
            for seed in seeds:
                rows=json.loads((root/str(seed)/str(b)/(k+".json")).read_text())["curve"]
                series.append([min(r[1] for r in rows[:n]) for n in range(1,16)])
            curves.append(list(map(st.mean,zip(*series))))
        high=max(map(max,curves))
        low=min(map(min,curves))
        label(x,y+32,f"{high:.2f}",14)
        label(x,y+178,f"{low:.2f}",14)
        for j,row in enumerate(curves):
            d.line([(x+46+n*22,y+40+145*(high-v)/(high-low)) for n,v in enumerate(row)],fill=colors[j],width=3)
        label(x+40,y+193,"1",14)
        label(x+337,y+193,"15",14)
    im.save(root/"convergence.png")
if __name__=="__main__": main()
