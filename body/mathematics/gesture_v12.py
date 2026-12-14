"""Projected gesture evidence, not pain localization. Coordinates in pixels."""
import numpy as np
from collections import deque


def inspect_gesture(p):
    def out(name='unknown', d=None, tracked=False, reason='No clear hand proximity'):
        return name,d,tracked,reason
    if not all(i in p for i in (11,12)):
        return out(reason='Shoulders not visible')
    sh=(p[11]+p[12])/2
    width=np.linalg.norm((p[11]-p[12])[:2])
    hip=(p[23]+p[24])/2 if 23 in p and 24 in p else None
    s=max(width, np.linalg.norm((hip-sh)[:2]) if hip is not None else width)
    if s<18: return out(reason='Body too small or foreshortened')
    anchors={'left_shoulder':p[11], 'right_shoulder':p[12]}
    if 0 in p:
        anchors['head']=p[0]; anchors['neck']=sh+.33*(p[0]-sh)
    if hip is not None:
        anchors.update(chest=sh+.30*(hip-sh),abdomen=sh+.73*(hip-sh))
    for name,i in [('left_elbow',13),('right_elbow',14),('left_wrist',15),('right_wrist',16),('left_hip',23),('right_hip',24),('left_knee',25),('right_knee',26),('left_ankle',27),('right_ankle',28)]:
        if i in p: anchors[name]=p[i]
    winners=[]; tracked=False; ambiguous=False
    for side,wr,el,ids in [('left',15,13,(17,19,21)),('right',16,14,(18,20,22))]:
        if wr not in p: continue
        tracked=True
        tips=[p[i] for i in ids if i in p]
        palm=(p[wr]+np.mean(tips,axis=0))/2 if tips else p[wr]
        # Use each visible fingertip, not just a centroid that can lie on a different region.
        probes=[palm]+tips if tips else [p[wr]]
        straight=False
        if el in p:
            u=p[el][:2]-p[11 if side=='left' else 12][:2]; v=p[wr][:2]-p[el][:2]
            straight=np.dot(u,v)/max(np.linalg.norm(u)*np.linalg.norm(v),1e-6)>.80
        cand=[]
        for name,anchor in anchors.items():
            if name in (side+'_wrist',side+'_elbow'): continue
            if straight and name in (side+'_hip',side+'_knee',side+'_ankle'): continue
            # Chest/neck cannot win when a fingertip is clearly on a shoulder anchor.
            if name in ('chest','neck') and any(np.linalg.norm((q-a)[:2])/s<.13 and abs(q[2]-a[2])/s<.65 for q in probes for a in (p[11],p[12])): continue
            ds=[np.linalg.norm((q-anchor)*[1.,1.,.4])/s for q in probes if abs(q[2]-anchor[2])/s<.65]
            if not ds: continue
            d=min(ds); lim=.25 if name.endswith('shoulder') else .20
            if d<=lim: cand.append((d,name))
        cand.sort()
        if cand:
            if len(cand)>1 and cand[1][0]-cand[0][0]<.025: ambiguous=True
            else: winners.append(cand[0])
    if not tracked: return out(reason='Hands not visible')
    if ambiguous or len(set(n for _,n in winners))>1: return out(tracked=True,reason='Competing regions')
    if not winners: return out(tracked=True)
    d,n=min(winners); return out(n,round(float(d),3),True,'Hand near '+n.replace('_',' '))

class GestureHold:
    def __init__(self,hold=.65,gap=.30):
        self.hold=hold; self.gap=gap; self.reset()
    def reset(self): self.key='unknown'; self.start=0.; self.last=None; self.count=0
    def update(self,key,now):
        if self.last is not None and now-self.last>self.gap: self.reset()
        if key=='unknown': return 'unknown' # never display stale positive evidence
        if key!=self.key: self.reset(); self.key=key; self.start=now
        self.last=now; self.count+=1
        return key if self.count>=3 and now-self.start>=self.hold else 'unknown'
    def progress(self,now):
        return min(1.,max(0.,(now-self.start)/self.hold)) if self.last is not None and now-self.last<=self.gap else 0.

class PostureVote:
    def __init__(self): self.rows=deque(maxlen=5); self.last=None
    def update(self,key,now,observed=True):
        if key=='unknown': self.rows.clear(); self.last=None; return 'unknown'
        if self.last is not None and now-self.last>1.0: self.rows.clear()
        if observed: self.rows.append(key); self.last=now
        if len(self.rows)<3: return 'unknown'
        return key if sum(x==key for x in self.rows)>=max(3,len(self.rows)-1) else 'unknown'
