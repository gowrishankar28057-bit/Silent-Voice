"""Temporal camera adapter. No image or prediction persistence."""
from .temporal import Temporal,lock,out,private,version,vector,load_change,torch,np,json,hashlib

class Stream:
    posed=True
    paired=True
    temporal=True
    def __init__(self):
        plan=json.loads((out/"selection.json").read_text())
        if hashlib.sha256(lock.read_bytes()).hexdigest()!=plan["sha"]:raise ValueError("model changed")
        c=torch.load(lock,map_location="cpu",weights_only=True)
        if c["version"]!=version or hashlib.sha256((private/"change.pt").read_bytes()).hexdigest()!=c["base_sha"]:
            raise ValueError("feature contract changed")
        self.models=[]
        for state in c["states"][c["winner"]]:
            m=Temporal(c["winner"])
            m.load_state_dict(state)
            self.models.append(m.eval())
        self.cut=c["cut"]
        self.temp=c["temp"]
        self.score=load_change()
        self.reset()
    def reset(self):
        self.samples=[]
        self.base=None
        self.history=[]
        self.last=self.due=None
        self.message="Waiting for reference"
    @torch.no_grad()
    def predict(self,x):
        a=torch.as_tensor(x,dtype=torch.float32).reshape(1,16,3)
        if not torch.isfinite(a).all():raise ValueError("invalid sequence")
        return float((torch.stack([m(a) for m in self.models]).mean()/self.temp).sigmoid())
    def push(self,z,q,t):
        if self.last is not None and (t-self.last>.21 or t<=self.last):self.reset()
        if self.due is not None and t<self.due:return self.message
        self.last=t
        self.due=t+.125 if self.due is None else max(t+.0625,self.due+.125)
        if self.base is None:
            self.samples.append(z)
            if len(self.samples)==4:
                avg=np.mean(self.samples,axis=0)
                self.base=avg/np.linalg.norm(avg)
                self.samples.clear()
            return self.message
        self.history=(self.history+[vector(self.score,self.base,z,q)])[-16:]
        self.message="Checking expression..."
        if len(self.history)==16:
            p=self.predict(self.history)
            if max(x[1] for x in self.history[-4:])<=.025:self.message="Near resting reference"
            elif p>=self.cut:self.message="Pain-like expression"
            elif p<=1-self.cut:self.message="Other expression"
            else:self.message="Expression unclear"
        return self.message
