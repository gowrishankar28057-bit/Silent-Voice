"""Experimental projected hand proximity, not a clinical pain detector."""
import numpy as np


def inspect_gesture(p):
    def result(region='unknown', distance=None, reason='No hand near a target', tracked=False):
        return region, distance, tracked, reason
    if not all(i in p for i in (11,12)):
        return result(reason='Shoulders not visible')
    sh=(p[11]+p[12])/2
    hip=(p[23]+p[24])/2 if all(i in p for i in (23,24)) else None
    width=np.linalg.norm((p[11]-p[12])[:2])
    s=np.linalg.norm((hip-sh)[:2]) if hip is not None else 1.3*width
    if s<15: return result(reason='Body too small or foreshortened')
    anchors={'left_shoulder':p[11], 'right_shoulder':p[12]}
    if 0 in p:
        anchors.update(head=p[0],neck=sh+.32*(p[0]-sh))
    if hip is not None:
        anchors.update(chest=sh+.33*(hip-sh),abdomen=sh+.72*(hip-sh))
    for name,i in [('left_elbow',13),('right_elbow',14),('left_wrist',15),('right_wrist',16),('left_hip',23),('right_hip',24),('left_knee',25),('right_knee',26),('left_ankle',27),('right_ankle',28)]:
        if i in p: anchors[name]=p[i]
    winners=[]; tracked=False; ambiguous=False
    for side,wrist,elbow,fingers in [('left',15,13,(17,19,21)),('right',16,14,(18,20,22))]:
        if wrist not in p: continue
        tracked=True
        tips=[p[i] for i in fingers if i in p]
        # Palm proxy, fingertip centroid and wrist fallback. Keep all distances in the same scale.
        tip=np.mean(tips,axis=0) if tips else p[wrist]
        hand=.35*p[wrist]+.65*tip
        candidates=[]
        for name,target in anchors.items():
            if name in (side+'_elbow',side+'_wrist'): continue
            # A straight arm hanging beside its own hip is often a neutral pose.
            if name==side+'_hip':
                if elbow not in p or hip is None: continue
                upper=p[elbow][:2]-p[11 if side=='left' else 12][:2]
                lower=p[wrist][:2]-p[elbow][:2]
                alignment=np.dot(upper,lower)/max(np.linalg.norm(upper)*np.linalg.norm(lower),1e-6)
                if alignment>.75 and np.linalg.norm((p[wrist]-sh)[:2])>.95*s:
                    continue
            d=min(np.linalg.norm((q-target)*[1.,1.,.30]) for q in (hand,tip))/s
            dz=min(abs(q[2]-target[2]) for q in (hand,tip))/s
            limit=.27 if name.endswith('_shoulder') else .23 if name in ('chest','abdomen','neck') else .25
            if d<=limit and dz<=.75: candidates.append((float(d),name))
        candidates.sort()
        if candidates:
            # Avoid arbitrarily labelling close competing anatomical regions.
            if len(candidates)>1 and candidates[1][0]-candidates[0][0]<.035:
                ambiguous=True
            else: winners.append(candidates[0])
    if not tracked: return result(reason='Hands not visible')
    if ambiguous or len({n for _,n in winners})>1:
        return result(reason='Competing regions; move hand to clear target',tracked=True)
    if not winners: return result(tracked=True)
    d,region=min(winners)
    return result(region,round(d,3),'Hand near '+region.replace('_',' '),True)


class GestureHold:
    """Confirm repeated observations across time, allow brief gaps but never show a marker on missing input."""
    def __init__(self,hold=.65,gap=1.0):
        self.hold=hold; self.gap=gap; self.key='unknown'; self.start=0.; self.last=None; self.count=0
    def update(self,key,now):
        if self.last is not None and now-self.last>self.gap: self.reset()
        if key=='unknown':
            # Never carry a positive indication into an unknown frame.
            self.reset(); return 'unknown'
        if key!=self.key:
            self.key=key; self.start=now; self.count=0
        self.count+=1; self.last=now
        return key if self.count>=3 and now-self.start>=self.hold else 'unknown'
    def reset(self):
        self.key='unknown'; self.start=0.; self.last=None; self.count=0
    def progress(self,now):
        return min(1.,max(0.,(now-self.start)/self.hold)) if self.key!='unknown' else 0.
