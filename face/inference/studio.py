"""Personal pose matching and an independent frozen research model."""
from .personal import Personal
from .jury import main,font,Image,ImageDraw,cv2,np,time
from .mesh import Mesh,channels
from .eyestate import EyeClosureState,label as eye_label
from .stream import Stream

class Studio(Personal):
    scale=.90
    banner="SILENTVOICE    /    PERSONAL MATCH"
    def __init__(self):
        self.mesh=Mesh()
        self.stream=Stream()
        self.fps=0.
        self.tick=None
        self.ms=0.
        self.eyes=EyeClosureState()
        self.eye=None
        super().__init__()
    def flush(self):
        self.stream.reset()
        self.series=[]
        self.bars=self.points=self.quality=None
        self.result=None
        self.eye=None
        self.eyes.reset()
    def reset(self):
        self.flush()
        super().reset()
    def pause(self,status):
        super().pause(status)
        self.flush()
    def step(self,frame,t):
        start=time.monotonic()
        if self.tick is not None:self.fps=.85*self.fps+.15/max(t-self.tick,.001) if self.fps else 1/max(t-self.tick,.001)
        self.tick=t
        obs=self.mesh.read(frame)
        if obs is None:
            self.pause("invalid")
        else:
            super().step(frame,t)
            if self.box is not None:
                self.points,self.bars=obs
                self.eye=self.eyes.push(float(self.bars[4]),t)
                if self.current is not None:
                    z,self.quality=self.current
                    if self.profile.ready:
                        m=self.stream
                        if m.last is not None and t-m.last>.21:self.flush()
                        if m.base is None:m.base=self.profile.centers[0]
                        previous=m.last
                        m.push(z,self.quality,t)
                        if m.last!=previous and len(m.history)==16:
                            self.result=m.message
                            value=m.predict(m.history)
                            self.series=(self.series+[value])[-120:]
        if time.monotonic()-t>.5:self.pause("stale")
        if self.box is None:self.state=("Insufficient input",self.state[1],"No expression score is available.")
        self.ms=1000*(time.monotonic()-start)
    def render(self,frame):
        if self.points is not None:self.mesh.paint(frame,self.points)
        base=super().render(frame)
        image=Image.new("RGB",(1460,782),"#0c1821")
        image.paste(Image.fromarray(cv2.cvtColor(base,cv2.COLOR_BGR2RGB)))
        d=ImageDraw.Draw(image)
        mint="#61e4c2"; white="#edf5f7"; muted="#aac2cc"
        def txt(x,y,s,size=17,c=white,b=False):d.text((x,y),s,font=font(size,b),fill=c)
        d.rounded_rectangle((1160,22,1443,651),16,fill="#142932")
        txt(1180,39,"MOVEMENT PROXIES",16,mint,True)
        txt(1180,68,"FACS action units unavailable",15,muted)
        for i,(name,_) in enumerate(channels):
            y=110+58*i
            txt(1180,y,name)
            d.rounded_rectangle((1180,y+31,1418,y+36),3,fill="#36515a")
            if self.bars is not None:
                d.rounded_rectangle((1180,y+31,1181+237*float(np.clip(self.bars[i],0,1)),y+36),3,fill=mint)
            else:txt(1398,y,"—",16,muted)
        txt(1180,385,"Eye state (proxy):  "+(eye_label(self.eye) if self.eye else "—"),14,muted)
        txt(1180,409,"INPUT QUALITY",15,mint,True)
        txt(1180,436,"Unavailable" if self.quality is None else ("Clear" if self.quality>.7 else "Limited sharpness"))
        txt(1180,485,"UNCERTAINTY",15,mint,True)
        txt(1180,511,"Not validated")
        txt(1180,566,f"{self.fps:.1f} FPS    /    {self.ms:.0f} ms",19,white,True)
        txt(1180,603,"Local inference",16,muted)
        d.line((28,663,1432,663),fill="#36515a")
        txt(28,678,"TEMPORAL MODEL   /   ARPT ADAPTIVE V1",15,mint,True)
        txt(28,710,self.result or ("Collecting samples" if self.profile.ready and self.box else "Waiting for input"),22,white,True)
        txt(425,679,"Expression index",16,muted)
        txt(425,705,f"{self.series[-1]*100:.0f} / 100" if self.series else "—",22,white,True)
        txt(28,750,"Research only   •   Mixed training data   •   Index is neither pain intensity nor probability",15,muted)
        for y in (682,718,754):d.line((707,y,1420,y),fill="#25404e")
        if len(self.series)>1:d.line([(1420-6*(len(self.series)-1-i),754-72*v) for i,v in enumerate(self.series)],fill=mint,width=3)
        return cv2.cvtColor(np.array(image.resize((int(1460*self.scale),int(782*self.scale)))),cv2.COLOR_RGB2BGR)

if __name__=="__main__":
    panel=Studio()
    try:main(panel)
    finally:panel.mesh.model.close()
