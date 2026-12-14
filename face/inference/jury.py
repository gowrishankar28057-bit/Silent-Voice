"""Presentation viewer. Local memory only. No images or scores saved."""
from .camera import detector,crop,encoder,transform,Image,torch,np,cv2
from .stream import Stream,vector
from .posed import resize
import time,math
from PIL import ImageFont,ImageDraw
from functools import lru_cache

regions=("upper face","middle of the face","lower face")
@lru_cache(None)
def font(size,bold=False):
    return ImageFont.truetype("C:/Windows/Fonts/"+("seguisb" if bold else "segoeui")+".ttf",size)

def describe(m,alts):
    if m.message=="Near resting reference":
        return "Resting expression","Your face stayed close to your resting reference over the last four samples.","This cannot rule out pain."
    p=m.predict(m.history)
    if not math.isfinite(p):return "Unclear","The model could not evaluate this view.","Reset and try again."
    if p>=m.cut:
        title="Pain-like expression"
        reason="The last two seconds resemble the posed pain expressions used in training."
    elif p<=1-m.cut:
        title="Other expression"
        reason="Your expression changed, but the model found little evidence of a pain-like pattern."
    else:
        title="Unclear"
        reason="Your expression changed, but the model score is between the two decision thresholds."
    if len(alts)!=16:return title,reason,"Waiting for a full comparison."
    trials=np.array(alts)
    diffs=np.array([p-m.predict(trials[:,j,:]) for j in range(3)])
    j=int(np.argmax(np.abs(diffs)))
    detail="No single region strongly changed the model score."
    if np.isfinite(diffs).all() and abs(diffs[j])>=.05:
        change="lowered" if diffs[j]>0 else "raised"
        detail=f"Restoring the {regions[j]} to its resting appearance {change} the score most."
    return title,reason,detail

class Panel:
    def __init__(self):
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        self.net=encoder().to(self.device)
        self.det=detector()
        self.m=Stream()
        with torch.no_grad():self.net(torch.zeros(4,3,224,224,device=self.device))
        self.reset()
    def reset(self):
        self.m.reset()
        self.ref=None
        self.alts=[]
        self.since=None
        self.box=None
        self.state=("Find your face","Look toward the camera in even light.","")
    def clear(self,reason):
        self.reset()
        msg={"multiple faces":"Only one person should be in view.","no face":"Face the camera and center your head.",
             "lighting or blur":"Use even lighting and hold still.","framing":"Move slightly back and center your face.",
             "stale":"The camera paused. Wait for a fresh frame."}
        self.state=("Waiting for a face" if reason=="no face" else "Check camera view",msg.get(reason,"Waiting for clear input."),"No result available.")
    @torch.no_grad()
    def step(self,frame,t):
        patch,status,q=crop(frame,self.det)
        if patch is None or time.monotonic()-t>.5:
            self.clear(status if patch is None else "stale")
            return
        y,x=divmod(patch.ctypes.data-frame.ctypes.data,frame.strides[0])
        x//=3
        h,w=patch.shape[:2]
        m=self.m
        if self.box is not None:
            a,b,c,d=self.box
            if abs(x-a)>.35*w or abs(y-b)>.35*h or not .65<w/c<1.5 or (m.last is not None and t-m.last>.21):
                self.reset()
        self.box=(x,y,w,h)
        if self.since is None:self.since=t
        if t-self.since<1.25:
            self.state=("Relax your face","Look straight ahead. Hold your resting expression for a moment.","Your reference stays in memory only.")
            return
        if m.due is not None and t<m.due:return
        z=transform(Image.fromarray(cv2.cvtColor(patch,cv2.COLOR_BGR2RGB))).to(self.device)
        base=m.base
        if base is None:
            self.ref=z.clone() if self.ref is None else self.ref+z
            batch=z[None]
        else:
            batch=z.repeat(4,1,1,1)
            for i,(lo,hi) in enumerate(((0,75),(75,149),(149,224))):
                batch[i+1,:,lo:hi]=self.ref[:,lo:hi]
        values=self.net(batch).cpu().numpy()
        norms=np.linalg.norm(values,axis=1,keepdims=True)
        if not np.isfinite(norms).all() or (norms<1e-6).any():
            self.clear("invalid")
            return
        values/=norms
        m.push(values[0],q,t)
        if base is None:
            if m.base is not None:self.ref/=4
            self.state=("Learning your baseline","Hold your resting expression briefly.","No video is saved.")
        else:
            self.alts=(self.alts+[[vector(m.score,base,v,q) for v in values[1:]]])[-16:]
            self.state=describe(m,self.alts) if len(m.history)==16 else ("Reading expression","You can change your expression now.","Collecting two seconds of movement.")
        if time.monotonic()-t>.5:self.clear("stale")

    def render(self,frame):
        image=Image.new("RGB",(1160,670),"#0c1821")
        draw=ImageDraw.Draw(image)
        white="#edf5f7"; muted="#aac2cc"; mint="#61e4c2"
        def text(x,y,s,size=18,color=white,bold=False):
            draw.text((x,y),s,font=font(size,bold),fill=color)
        def block(y,s,size=19):
            line=""
            for word in s.split():
                new=(line+" "+word).strip()
                if draw.textlength(new,font=font(size))>360:
                    text(768,y,line,size); y+=27
                    line=word
                else:line=new
            text(768,y,line,size)
        text(28,18,"VIT   /   Face",25,white,True)
        text(763,24,getattr(self,"banner","RESEARCH DEMO     •     LOCAL ONLY"),16,mint,True)
        draw.rounded_rectangle((24,78,735,606),16,fill="#071015")
        if self.box:
            x,y,w,h=self.box
            for a,b,s,t in [(x,y,1,1),(x+w,y,-1,1),(x,y+h,1,-1),(x+w,y+h,-1,-1)]:
                cv2.line(frame,(a,b),(a+s*18,b),(194,228,97),2)
                cv2.line(frame,(a,b),(a,b+t*18),(194,228,97),2)
        pic=Image.fromarray(cv2.cvtColor(cv2.flip(frame,1),cv2.COLOR_BGR2RGB))
        scale=min(702/pic.width,520/pic.height)
        pic=pic.resize((int(pic.width*scale),int(pic.height*scale)))
        image.paste(pic,(380-pic.width//2,342-pic.height//2))
        title,reason,detail=self.state
        color="#ffbc7a" if title=="Pain-like expression" else mint if title=="Resting expression" else white
        text(768,99,"FACIAL EXPRESSION",15,muted,True)
        size=33
        while draw.textlength(title,font=font(size,True))>365:size-=1
        text(768,130,title,size,color,True)
        text(768,202,getattr(self,"heading","Why this result?"),20,mint,True)
        block(238,reason)
        if detail:block(342,detail,18)
        draw.line((768,448,1128,448),fill="#36515a")
        text(768,466,"Expression alone cannot establish",18,muted)
        text(768,492,"pain or its severity.",18,muted)
        if getattr(self,"button",True):draw.rounded_rectangle((766,548,1128,604),12,fill="#20434c")
        button=getattr(self,"button","Reset baseline")
        if button:
            text(int(947-draw.textlength(button,font=font(20,True))/2),560,button,20,white,True)
        text(28,625,"Live camera    •    No recording",17,muted)
        text(768,625,getattr(self,"footer","Resting reference resets if tracking is lost."),16,muted)
        return cv2.cvtColor(np.asarray(image),cv2.COLOR_RGB2BGR)

def main(panel=None):
    p=panel if panel is not None else Panel()
    cam=cv2.VideoCapture(0)
    name="VIT Face"
    try:
        if not cam.isOpened():raise RuntimeError("Camera unavailable")
        cv2.namedWindow(name,cv2.WINDOW_AUTOSIZE)
        def click(event,x,y,flags,arg):
            if event==cv2.EVENT_LBUTTONUP and getattr(p,"scale",1)!=1:
                x,y=int(x/p.scale),int(y/p.scale)
            if event==cv2.EVENT_LBUTTONUP and 766<=x<=1128 and 548<=y<=604:getattr(p,"click",p.reset)()
        cv2.setMouseCallback(name,click)
        first=True
        while True:
            t=time.monotonic()
            ok,f=cam.read()
            if not ok:break
            f=resize(f)
            p.step(f,t)
            cv2.imshow(name,p.render(f))
            if first:
                print("Dashboard open",p.device,flush=True)
                first=False
            key=cv2.waitKey(1)&255
            if key in (27,113) or cv2.getWindowProperty(name,cv2.WND_PROP_VISIBLE)<1:break
            if key==32 and hasattr(p,"click"):p.click()
    finally:
        cam.release()
        cv2.destroyAllWindows()
if __name__=="__main__":main()
