import json,statistics
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
r=Path("reports")
dirs=sorted((r/"corrected").glob("*/metrics.json"))
runs=[json.loads(p.read_text()) for p in dirs]
sel=[json.loads(p.with_name("selection.json").read_text()) for p in dirs]
assert len(runs)==3
table=[]
for k in runs[0]["models"]:
    vals=[d["models"][k]["full"]["macro"] for d in runs]
    rec=[d["models"][k].get("trials",{}).get("0.002") for d in sel]
    costs=[round(sum(x["seconds"] for x in rec),2),round(statistics.mean(x["ms_window"] for x in rec),3),rec[0]["params"]] if rec[0] else ["","",""]
    table.append([k,*map(lambda x:round(x,6),[*vals,statistics.mean(vals)]),*costs])
text="model,311,419,521,mean_macro,seconds_all_seeds,ms_window,parameters\n"+"\n".join(",".join(map(str,v)) for v in table)
print(text)
(r/"synthetic.csv").write_text(text)
print("coverage",[d["coverage"] for d in runs])
im=Image.new("RGB",(1230,1050),"white")
draw=ImageDraw.Draw(im)
def label(x,y,s,size=17,color="#162f47"):
    draw.text((x,y),s,font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",size),fill=color)
label(36,20,"Synthetic AU reconstruction   /   Training history",30)
label(36,68,"Seed 311     Blue  419     Orange  521     Green      |      Left to right: epochs 1–15. Early stops end the line.",18)
for j,k in enumerate(sel[0]["models"]):
    if k=="blend": break
    x,y=38+j%3*400,110+j//3*230
    label(x,y,k,20)
    for col,title in enumerate(["Smooth L1 loss","Validation MAE"]):
        a=x+col*190
        curves=[[p[col] for p in d["models"][k]["trials"]["0.002"]["curve"]] for d in sel]
        top=max(map(max,curves))
        label(a,y+30,title,15)
        label(a,y+52,f"{top:.2f}",13)
        draw.line([(a,y+72),(a,y+196),(a+160,y+196)],fill="#bbcad5")
        for series,color in zip(curves,["#2464b8","#d85a19","#098463"]):
            draw.line([(a+i*11,y+196-120*v/top) for i,v in enumerate(series)],fill=color,width=2)
        label(a,y+198,"0",13)
im.save(r/"curves.png")
