from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import torch,json,numpy as np
def main():
    root=Path("reports/dpd")
    files=list(Path("cache/dpd/private_runs").glob("*.pt"))
    assert len(files)==90
    im=Image.new("RGB",(1060,475),"#f8fafb")
    draw=ImageDraw.Draw(im)
    def label(x,y,s,size=16):
        draw.text((x,y),s,font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",size),fill="#173750")
    label(34,22,"Delaware   /   Observer ratings of posed expressions",26)
    label(34,72,"Inner validation MAE (rating points)   •   Each line is one fit. Thick line shows median best error so far.")
    for i,k in enumerate(["linear","mlp"]):
        runs=[torch.load(p,weights_only=True,map_location="cpu") for p in files if p.stem.endswith(k)]
        assert len(runs)==45
        matrix=[]
        x=72+506*i
        label(x,118,["Linear head","Neural network · 16 hidden units"][i],19)
        for j in range(5):
            y=398-j*59
            label(x-37,y-9,str(j/2))
            draw.line((x,y,x+413,y),fill="#d5dfe3")
        for t in runs:
            v=np.array(t["curve"])[:,1]
            assert np.isfinite(v).all() and abs(v.min()-t["mae"])<1e-6
            matrix.append(np.minimum.accumulate(np.pad(v,(0,60-len(v)),mode="edge")))
            draw.line([(x+7*j,398-118*s) for j,s in enumerate(v)],fill="#b2ccdd",width=1)
        draw.line([(x+7*j,398-118*s) for j,s in enumerate(np.median(matrix,0))],fill="#007366",width=4)
        for j in [1,15,30,45,60]:label(x+7*(j-1)-6,412,str(j))
        label(x+180,439,"Epoch")
    im.save(root/"curves.png")
if __name__=="__main__": main()
