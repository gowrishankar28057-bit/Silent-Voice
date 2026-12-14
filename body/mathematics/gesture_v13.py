"""Projected proximity, not pain detection. All coordinates are camera pixels."""
import numpy as np
from collections import deque


def inspect_gesture(p):
    if not all(i in p for i in (11,12)):
        return 'unknown',None,False,'Shoulders not visible'
    sh=(p[11]+p[12])/2
    hip=(p[23]+p[24])/2 if 23 in p and 24 in p else None
    s=max(np.linalg.norm((p[11]-p[12])[:2]), np.linalg.norm((hip-sh)[:2]) if hip is not None else 0)
    if s<18: return 'unknown',None,False,'Body too small'
    anchors={'left_shoulder':p[11],'right_shoulder':p[12]}
    if 0 in p:
        anchors.update(head=p[0],neck=sh+.33*(p[0]-sh))
    if hip is not None: anchors.update(chest=sh+.30*(hip-sh),abdomen=sh+.73*(hip-sh))
    for name,i in [('left_elbow',13),('right_elbow',14),('left_wrist',15),('right_wrist',16),('left_hip',23),('right_hip',24),('left_knee',25),('right_knee',26),('left_ankle',27),('right_ankle',28)]:
        if i in p: anchors[name]=p[i]
    winners=[]; tracked=False; ambiguous=False
    for side,wr,el,shoulder,ids in [('left',15,13,11,(17,19,21)),('right',16,14,12,(18,20,22))]:
        if wr not in p: continue
        tracked=True
        tips=[p[i] for i in ids if i in p]
        palm=(p[wr]+np.mean(tips,axis=0))/2 if tips else p[wr]
        probes=[palm]+tips if tips else [p[wr]]
        straight=False
        if el in p:
            u=p[el][:2]-p[shoulder][:2]; v=p[wr][:2]-p[el][:2]
            straight=np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-6)>.80
        candidates=[]
        for name,anchor in anchors.items():
            if name in (side+'_wrist',side+'_elbow'): continue
            if straight and name.endswith(('_hip','_knee','_ankle')): continue
            distances=[np.linalg.norm((q-anchor)*[1.,1.,.35])/s for q in probes if abs(q[2]-anchor[2])/s<.65]
            if not distances: continue
            d=float(min(distances)); lim=.26 if name.endswith('shoulder') else .22
            if d<=lim: candidates.append((d,name))
        candidates.sort()
        if not candidates: continue
        # A fingertip immediately adjacent to a shoulder is more local evidence than a broad torso anchor.
        shoulder_hits=[x for x in candidates if x[1].endswith('shoulder') and x[0]<=.12]
        if shoulder_hits and (len(shoulder_hits)==1 or shoulder_hits[1][0]-shoulder_hits[0][0]>.04):
            winners.append(shoulder_hits[0]); continue
        if len(candidates)>1 and candidates[1][0]-candidates[0][0]<.035:
            ambiguous=True; continue
        winners.append(candidates[0])
    if not winners:
        return 'unknown',None,tracked,'Competing regions' if ambiguous else 'No clear hand proximity' if tracked else 'Hands not visible'
    winners.sort(); d,name=winners[0]
    # A second resting/weakly associated hand should not cancel a clear gesture.
    if len(winners)>1 and winners[1][1]!=name and winners[1][0]-d<.07:
        return 'unknown',None,True,'Two competing hand regions'
    if ambiguous and d>.12: return 'unknown',None,True,'Competing regions'
    return name,round(d,3),True,'Hand near '+name.replace('_',' ')


class GestureHold:
    def __init__(self,hold=.65,gap=.85): self.hold=hold; self.gap=gap; self.reset()
    def reset(self): self.key='unknown'; self.start=0.; self.last=None; self.count=0; self.missed=0
    def update(self,key,now):
        if self.last is not None and now-self.last>self.gap: self.reset()
        if key=='unknown':
            self.missed+=1
            if self.missed>=3: self.reset()
            return 'unknown'  # never retain red on an unsupported observation
        if key!=self.key: self.reset(); self.key=key; self.start=now
        self.last=now; self.count+=1; self.missed=0
        return key if self.count>=3 and now-self.start>=self.hold else 'unknown'
    def progress(self,now):
        return min(1.,max(0.,(now-self.start)/self.hold)) if self.last is not None and now-self.last<=self.gap else 0.


class PostureVote:
    def __init__(self): self.rows=deque(maxlen=3); self.last=None
    def update(self,key,now,observed=True):
        if key=='unknown': self.rows.clear(); self.last=None; return 'unknown'
        if self.last is not None and now-self.last>1.5: self.rows.clear()
        if observed: self.rows.append(key); self.last=now
        if len(self.rows)<3: return 'unknown'
        # Never hold previous label after a contradictory current prediction.
        return key if self.rows.count(key)>=2 else 'unknown'
