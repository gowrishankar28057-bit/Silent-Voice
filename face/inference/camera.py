"""Local preview and optional reviewed frame-level regression."""
import argparse,time,hashlib
from pathlib import Path
import numpy as np
import cv2
import torch
from torch import nn
from torchvision.models import resnet18,ResNet18_Weights
from PIL import Image

root=Path.cwd()/"checkpoints"
encoder_id="f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
detector_id="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
contract=encoder_id+detector_id+"-single-face-v1"
torch.set_num_threads(2)

def checked(name,digest):
    path=root/name
    if hashlib.sha256(path.read_bytes()).hexdigest()!=digest: raise ValueError("weights mismatch")
    return path

def detector():
    return cv2.FaceDetectorYN.create(str(checked("yunet.onnx",detector_id)),"",(320,320),.8)

def crop(frame,det):
    if not isinstance(frame,np.ndarray) or frame.dtype!=np.uint8 or frame.ndim!=3 or frame.shape[2]!=3 or min(frame.shape[:2])<64:
        return None,"invalid",0.
    height,width=frame.shape[:2]
    det.setInputSize((width,height))
    _,faces=det.detect(frame)
    if faces is None or not len(faces): return None,"no face",0.
    if len(faces)!=1: return None,"multiple faces",0.
    if not np.isfinite(faces).all(): return None,"invalid",0.
    x,y,w,h=map(int,faces[0][:4])
    if min(w,h)<80 or min(x,y)<0 or x+w>width or y+h>height: return None,"framing",0.
    patch=frame[y:y+h,x:x+w]
    gray=cv2.cvtColor(cv2.resize(patch,(160,160)),cv2.COLOR_BGR2GRAY)
    sharp=cv2.Laplacian(gray,cv2.CV_64F).var()
    if not 45<gray.mean()<210 or sharp<55: return None,"lighting or blur",0.
    return patch,"ready",float(min(sharp/140,1))

def encoder():
    net=resnet18(weights=None)
    net.load_state_dict(torch.load(checked("resnet18.pth",encoder_id),weights_only=True,map_location="cpu"))
    net.fc=nn.Identity()
    return net.eval().requires_grad_(False)

transform=ResNet18_Weights.IMAGENET1K_V1.transforms()
@torch.no_grad()
def feature(net,patch):
    return net(transform(Image.fromarray(cv2.cvtColor(patch,cv2.COLOR_BGR2RGB)))[None].to(next(net.parameters()).device))

def regressor():
    return nn.Sequential(nn.Linear(512,1),nn.Sigmoid())

def reviewed(path):
    c=torch.load(path,map_location="cpu",weights_only=True)
    if c.get("mode")!="authorized_frame_pspi" or c.get("contract")!=contract or c.get("reviewed") is not True:
        raise ValueError("requires reviewed video checkpoint")
    head=regressor()
    head.load_state_dict(c["state"])
    net=encoder()
    return lambda patch:float((16*head.eval()(feature(net,patch))).detach().item())

def assess(frame,det,start,model=None):
    patch,status,q=crop(frame,det)
    score=None
    if patch is not None and model is not None:
        score=model(patch)
        if not 0<=score<=16: return "invalid",0.,None
    if not 0<=time.monotonic()-start<=.5: return "stale",0.,None
    return status,q,score

def draw(frame,result,enabled):
    status,q,score=result
    label="EXPRESSION RESEARCH" if enabled else "PREVIEW ONLY"
    value="--" if score is None else f"{score:.2f}"
    for i,line in enumerate([label+" | Q to quit",f"{status} | quality {q:.2f} | PSPI {value}"]):
        cv2.putText(frame,line,(8,25+26*i),cv2.FONT_HERSHEY_SIMPLEX,.56,(0,255,255),2)
    return frame

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",type=int,default=0)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    det=detector()
    model=reviewed(args.checkpoint) if args.checkpoint else None
    if args.self_test:
        frame=np.zeros((480,640,3),np.uint8)
        result=assess(frame,det,time.monotonic(),model)
        assert result==("no face",0.,None)
        assert draw(frame,result,False).any() and cv2.currentUIFramework()
        print("PASS offline detector, abstention, overlay",cv2.currentUIFramework())
        return
    cam=cv2.VideoCapture(args.device)
    try:
        if not cam.isOpened(): raise RuntimeError("camera unavailable")
        first=True
        while True:
            start=time.monotonic()
            ok,frame=cam.read()
            if not ok or frame is None: break
            result=assess(frame,det,start,model)
            cv2.imshow("VIT Face",draw(frame,result,model is not None))
            if first:
                print("Preview opened. Q or Escape closes it.",flush=True)
                first=False
            if cv2.waitKey(1)&255 in (27,113) or cv2.getWindowProperty("VIT Face",cv2.WND_PROP_VISIBLE)<1: break
    finally:
        cam.release()
        cv2.destroyAllWindows()
if __name__=="__main__": main()
