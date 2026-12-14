"""Local feature visualization. No file writes, identity tracking or pain predictions."""
import time,argparse
import numpy as np
from .camera import torch,cv2,encoder,feature,detector,crop

class Trace:
    def __init__(self,det):
        self.det=det
    def setInputSize(self,size):
        self.det.setInputSize(size)
    def detect(self,frame):
        result=self.det.detect(frame)
        self.faces=result[1]
        return result

class Viewer:
    def __init__(self,det,device,demo=None):
        self.demo=demo
        self.det=Trace(det)
        self.net=encoder().to(device)
        self.device=device
        self.net.layer3.register_forward_hook(self.capture)
        self.reset()

    def capture(self,module,inputs,output):
        self.grid=output.detach().mean(1)[0].cpu().numpy()

    def reset(self):
        if getattr(getattr(self,"demo",None),"temporal",False):self.demo.reset()
        self.votes=[]
        self.message="Waiting for reference"
        self.base=None
        self.samples=[]
        self.grid=None
        self.last=None
        self.box=None
        self.curve=[]

    def update(self,frame,start):
        patch,status,q=crop(frame,self.det)
        if patch is None or not 0<=time.monotonic()-start<=.5:
            self.reset()
            return status if patch is None else "stale",0,None
        f=self.det.faces[0]
        x,y,w,h=map(int,f[:4])
        if self.box is not None:
            a,b,c,d=self.box
            if start-self.last>.55 or abs(x-a)>.4*w or abs(y-b)>.4*h or not .6<w/c<1.6:
                self.reset()
        z=feature(self.net,patch)[0].cpu().numpy()
        norm=np.linalg.norm(z)
        if not np.isfinite(norm) or norm<1e-6 or not np.isfinite(self.grid).all() or time.monotonic()-start>.5:
            self.reset()
            return "stale or invalid",0,None
        self.box=(x,y,w,h)
        self.last=start
        z=z/norm
        if getattr(self.demo,"temporal",False):
            self.message=self.demo.push(z,q,start)
            if time.monotonic()-start>.5:
                self.reset()
                return "stale",0,None
            if self.message=="Waiting for reference":return "hold still",q,None
            return "ready",q,0.
        if getattr(self.demo,"posed",False) and not getattr(self.demo,"paired",False):
            self.message=self.classify(z,None)
            return "ready",q,0.
        if self.base is None:
            self.samples.append(z)
            if len(self.samples)<24: return "hold still",q,None
            avg=np.mean(self.samples,axis=0)
            self.base=avg/np.linalg.norm(avg)
            noise=np.array([1-v@self.base for v in self.samples])
            self.limit=max(.025,float(noise.mean()+4*noise.std()))
            self.samples.clear()
        delta=max(0.,float(1-z@self.base))
        if self.demo is not None:
            self.message=self.classify(z,delta)
        self.curve=(self.curve+[delta])[-120:]
        return ("appearance changed" if delta>self.limit else "near baseline"),q,delta

    def classify(self,z,delta):
        if delta is not None and delta<=self.limit:
            self.votes.clear()
            return "Near resting reference"
        score=self.demo(self.base,z)
        if not np.isfinite(score) or not 0<=score<=1:
            self.votes.clear()
            return "Insufficient input"
        self.votes=(self.votes+[score])[-5:]
        if len(self.votes)<5: return "Checking expression..."
        if min(self.votes)>=.65: return "Pain-like expression"
        if max(self.votes)<=.35: return "Resting expression" if delta is None and getattr(self.demo,"posed",False) else "Other expression"
        return "Expression unclear"

    def display(self,status,delta):
        if delta is None:
            return {
                "hold still":("Hold still","Relax your face for a moment."),
                "no face":("No face in view","Look toward the camera."),
                "multiple faces":("Multiple faces","One person at a time."),
                "framing":("Adjust position","Center your face in the frame."),
                "lighting or blur":("Image unclear","Check lighting and focus.")
            }.get(status,("View unavailable","Waiting for a clear frame."))
        if self.demo is None:
            return "Face in view","Preview only"
        return {
            "Resting expression":("Resting expression","Similar to a neutral pose."),
            "Near resting reference":("Resting expression","Similar to your starting pose."),
            "Pain-like expression":("Pain-like expression","Visible expression only."),
            "Other expression":("Other expression","Different from your resting pose."),
            "Checking expression...":("Checking...","Hold your expression briefly.")
        }.get(self.message,("Expression unclear","Try facing the camera directly."))

    def render(self,frame,result,overlay):
        status,q,delta=result
        ink=(237,239,233)
        mint=(163,232,73)
        dim=(190,174,149)
        canvas=np.full((540,1000,3),(30,23,17),np.uint8)
        def label(x,y,s,color=ink,size=.52):
            cv2.putText(canvas,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
        label(18,32,"VIT   /   FACE LAB",mint,.69)
        label(690,31,"LIVE    /    PRIVATE",mint)
        image=frame.copy()
        if self.grid is not None:
            x,y,w,h=self.box
            grid=cv2.normalize(self.grid,None,0,255,cv2.NORM_MINMAX).astype(np.uint8)
            color=cv2.applyColorMap(grid,cv2.COLORMAP_VIRIDIS)
            canvas[114:254,692:832]=cv2.resize(color,(140,140),interpolation=cv2.INTER_NEAREST)
            if overlay:
                # Project the 224 center crop of the 256-short-side resize back onto the face.
                side=round(min(w,h)*224/256)
                u,v=x+(w-side)//2,y+(h-side)//2
                roi=image[v:v+side,u:u+side]
                cv2.addWeighted(roi,.61,cv2.resize(color,(side,side),interpolation=cv2.INTER_NEAREST),.39,0,roi)
            cv2.rectangle(image,(x,y),(x+w,y+h),mint,2)
            for px,py in self.det.faces[0][4:14].reshape(5,2):
                cv2.circle(image,(int(px),int(py)),3,mint,-1)
        height,width=image.shape[:2]
        scale=min(646/width,435/height)
        w,h=int(width*scale),int(height*scale)
        x,y=16+(646-w)//2,49+(435-h)//2
        canvas[y:y+h,x:x+w]=cv2.resize(cv2.flip(image,1),(w,h))
        label(692,80,"FACE ACTIVITY",dim)
        label(850,169,"Local only",mint)
        label(850,198,"No recording",dim,.47)
        label(692,300,"EXPRESSION",dim)
        title,detail=self.display(status,delta)
        color=(112,193,255) if title=="Pain-like expression" else mint
        scale=min(.78,282/cv2.getTextSize(title,cv2.FONT_HERSHEY_SIMPLEX,1,2)[0][0])
        cv2.putText(canvas,title,(690,344),cv2.FONT_HERSHEY_SIMPLEX,scale,color,2,cv2.LINE_AA)
        label(692,378,detail,ink,.48)
        cv2.line(canvas,(692,412),(976,412),(72,62,57),1)
        label(692,447,"Temporal research" if getattr(self.demo,"temporal",False) else "Mixed-data demo" if getattr(self.demo,"posed",False) else ("Synthetic demo" if self.demo is not None else "Preview only"),dim)
        label(692,474,"Cannot tell if you feel pain.",ink,.49)
        label(18,518,"R   Reset resting face     H   Heatmap     Q   Close",ink,.51)
        return canvas

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",type=int,default=0)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--synthetic-demo",action="store_true")
    modes.add_argument("--delaware",action="store_true")
    modes.add_argument("--temporal",action="store_true")
    args=p.parse_args()
    demo=None
    if args.delaware:
        from .posed import resize
        from .paired import load_change
        demo=load_change()
    if args.temporal:
        from .stream import Stream
        from .posed import resize
        demo=Stream()
    if args.synthetic_demo:
        from .syn import load_demo,folder
        demo=load_demo(folder/"demo.pt")
    view=Viewer(detector(),"cuda" if torch.cuda.is_available() else "cpu",demo)
    feature(view.net,np.zeros((160,160,3),np.uint8))
    view.reset()
    cam=cv2.VideoCapture(args.device)
    name="VIT Face Lab"
    overlay=False
    first=True
    check=None
    try:
        if not cam.isOpened(): raise RuntimeError("camera unavailable")
        while True:
            start=time.monotonic()
            ok,frame=cam.read()
            if not ok or frame is None: break
            if args.delaware or args.temporal: frame=resize(frame)
            result=view.update(frame,start)
            canvas=view.render(frame,result,overlay)
            if args.delaware or args.temporal:
                if check is None:
                    cv2.putText(canvas,"T   Check my poses",(691,518),cv2.FONT_HERSHEY_SIMPLEX,.5,(163,232,73),1,cv2.LINE_AA)
                else:
                    check.draw(canvas,time.monotonic(),view.message)
            cv2.imshow(name,canvas)
            if first:
                print("Live viewer opened",view.device,flush=True)
                first=False
            key=cv2.waitKey(1)&255
            if key in (27,113,81) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1: break
            if (args.delaware or args.temporal) and key in (116,84):
                from .pose_check import PoseCheck
                check=PoseCheck(time.monotonic()) if check is None else None
                view.reset()
            if key in (114,82): view.reset()
            if key in (104,72): overlay=not overlay
    finally:
        cam.release()
        cv2.destroyAllWindows()
if __name__=="__main__": main()
