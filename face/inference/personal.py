"""Session-only personalization. No identity matching or persistent examples."""
from .jury import Panel,main,encoder,detector,feature,torch,cv2,np,time
from .camera import crop

poses=[
 ("Resting expression","Relax your face and look straight ahead."),
 ("Smile","Smile comfortably, as you would for a photo."),
 ("Frown","Draw your eyebrows together gently."),
 ("Raised eyebrows","Lift your eyebrows with your eyes open."),
 ("Gentle squint","Narrow your eyes slightly and keep your mouth relaxed."),
 ("Pain-like expression","Pose a gentle grimace. Never cause yourself pain.")
]
order=(0,1,2,3,4,5,0,4,3,1,5,2)
def unit(x):
    return x/max(float(np.linalg.norm(x)),1e-8)

class Profile:
    def __init__(self):
        self.examples=[]
        self.recent=[]
    @property
    def ready(self):return len(self.examples)==len(order)
    def add(self,samples):
        a=np.asarray(samples)
        if a.shape!=(12,512) or not np.isfinite(a).all():raise ValueError("invalid samples")
        center=unit(a.mean(0))
        if np.min(a@center)<.94:return "Hold your head still and repeat this pose."
        i=len(self.examples)
        k=order[i]
        if i>=6:
            scores=np.stack(self.examples[:6])@center
            if scores[k]<.84 or scores.max()-scores[k]>.035:
                return "This differs from your first example. Repeat the pose in the same light."
        elif any(1-float(v@center)<.002 for v in self.examples):
            return "That looks too similar to an earlier pose. Try a distinct, comfortable expression."
        self.examples.append(center)
        if self.ready:
            self.centers=np.stack([unit(np.mean([v for v,j in zip(self.examples,order) if j==k],0)) for k in range(6)])
            self.radius=np.array([np.clip(.018+1.5*(1-float(self.examples[k]@self.examples[order.index(k,6)])),.035,.13) for k in range(6)])
            self.examples.clear()
            self.examples.extend(self.centers)
            self.examples.extend(self.centers)
        return None
    def classify(self,z):
        distances=1-self.centers@z
        k,b=np.argsort(distances)[:2]
        gap=distances[b]-distances[k]
        accepted=distances[k]<=self.radius[k] and gap>=max(.004,.12*distances[b])
        self.recent=(self.recent+[int(k) if accepted else -1])[-6:]
        if not accepted:return ("Unclear","The pose is unfamiliar or too similar to several examples.","Face the camera in the same lighting as setup.")
        if self.recent.count(k)<5:return ("Reading expression","Hold your expression briefly.","")
        name=poses[k][0]
        return (name,"At least five recent samples matched your "+["resting face","smile","frown","raised eyebrows","squint","posed grimace"][k]+" most closely.",
                "A match to a pose cannot tell us how you feel." if k==5 else "Compared with the six poses you demonstrated in this session.")

class Personal(Panel):
    banner="PERSONAL DEMO    /    LOCAL ONLY"
    footer="Close this window to clear the session."
    def __init__(self):
        self.device="cuda" if torch.cuda.is_available() else "cpu"
        self.net=encoder().to(self.device)
        self.det=detector()
        feature(self.net,np.zeros((160,160,3),np.uint8))
        self.reset()
    def reset(self):
        self.profile=Profile()
        self.box=None
        self.last=None
        self.due=0
        self.active=False
        self.collect=[]
        self.confirm=False
        self.retry=""
        self.prompt()
    def prompt(self):
        i=len(self.profile.examples)
        k=order[i]
        self.heading=f"Round {1+i//6} of 2    /    Pose {1+i%6} of 6"
        self.state=(poses[k][0],poses[k][1],self.retry or "Click below when ready. Hold the pose for about two seconds.")
        self.button="Capture this pose"
    def click(self):
        if self.profile.ready:
            if self.confirm:self.reset()
            else:
                self.confirm=time.monotonic()+3
                self.button="Confirm new setup"
        elif self.box and not self.active:
            self.active=True
            self.collect=[]
            self.retry=""
            self.due=time.monotonic()+.65
            self.button="Hold still..."
    def pause(self,status):
        self.collect=[]
        self.active=False
        self.profile.recent.clear()
        self.box=None
        self.last=None
        self.due=0
        self.button=""
        self.heading="Camera guidance"
        self.state=("Waiting for a clear view",{"multiple faces":"Only the presenter should be in view.","lighting or blur":"Improve lighting and focus.","framing":"Move back slightly."}.get(status,"Center one face in the camera."),"No expression result is being shown.")
    @torch.no_grad()
    def step(self,frame,t):
        patch,status,_=crop(frame,self.det)
        if patch is None or time.monotonic()-t>.5:
            self.pause(status)
            return
        y,x=divmod(patch.ctypes.data-frame.ctypes.data,frame.strides[0])
        x//=3
        h,w=patch.shape[:2]
        if self.box:
            a,b,c,d=self.box
            if abs(x-a)>.4*w or abs(y-b)>.4*h or not .6<w/c<1.6 or t-self.last>.5:
                self.pause("motion")
                return
        self.box=x,y,w,h
        self.last=t
        if not self.profile.ready and not self.active:
            self.prompt()
            return
        if t<self.due:return
        z=unit(feature(self.net,patch)[0].cpu().numpy())
        if not np.isfinite(z).all() or time.monotonic()-t>.5:
            self.pause("invalid")
            return
        if self.profile.ready:
            self.due=t+.09
            self.heading="Why this result?"
            self.state=self.profile.classify(z)
            if self.confirm and t>=self.confirm:self.confirm=False
            self.button="Confirm new setup" if self.confirm else "New setup"
            return
        self.collect.append(z)
        self.due=t+.10
        self.button=f"Learning   {len(self.collect)} / 12"
        if len(self.collect)==12:
            self.active=False
            self.retry=self.profile.add(self.collect) or ""
            self.collect=[]
            if not self.profile.ready:self.prompt()
            else:
                self.state=("Ready","Your six expressions are ready.","Try a different pose.")
                self.heading="Your personal profile"
                self.button="New setup"

if __name__=="__main__": main(Personal())
