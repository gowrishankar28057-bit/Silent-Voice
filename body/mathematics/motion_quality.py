"""Experimental 2D/estimated-depth geometry; never clinical pain localization."""
import math
import numpy as np


def visible(points, w, h):
    if points is None: return {}
    return {i: np.array([p.x*w,p.y*h,p.z*w],float) for i,p in enumerate(points)
            if p.visibility>=.55 and 0<=p.x<1 and 0<=p.y<1 and np.isfinite([p.x,p.y,p.z]).all()}


def posture_guard(p, label, score):
    """Upright, side/front camera only. Horizontal extended body = lying-like, not proven lying."""
    if not all(i in p for i in (11,12,23,24)): return 'unknown', None, 'tracking', None
    sh=(p[11]+p[12])/2; hip=(p[23]+p[24])/2
    v=sh[:2]-hip[:2]; s=np.linalg.norm(v)
    if s<12: return 'unknown',None,'tracking',None
    tilt=math.degrees(math.atan2(abs(v[0]),abs(v[1])))
    if tilt>=65:
        checks=[]
        for k,a in ((25,27),(26,28)):
            if k in p and a in p:
                leg=p[a][:2]-hip[:2]
                checks.append(abs(leg[0])>=1.0*s and abs(leg[1])<=.85*s and np.dot(leg,v)<0)
        if any(checks): return 'lying_like',None,'geometry',round(tilt,1)
        return 'unknown',None,'geometry conflict',round(tilt,1)
    if tilt>=50 and label=='standing': return 'unknown',None,'geometry conflict',round(tilt,1)
    return label,score if label!='unknown' else None,'random forest',round(tilt,1)


def dist(a,b):
    d=a-b
    return float(np.linalg.norm(d*np.array([1.,1.,.35])))


def hand_region(p):
    if not all(i in p for i in (11,12,23,24)): return 'unknown',None,False
    sh=(p[11]+p[12])/2; hip=(p[23]+p[24])/2; s=np.linalg.norm(sh[:2]-hip[:2])
    if s<12: return 'unknown',None,False
    axis=(hip-sh)/s
    anchors={'left_shoulder':p[11], 'right_shoulder':p[12], 'chest':sh+.35*(hip-sh), 'abdomen':sh+.72*(hip-sh)}
    if 0 in p:
        anchors['head']=p[0]; anchors['neck']=sh+.30*(p[0]-sh)
    for name,i in [('left_elbow',13),('right_elbow',14),('left_hip',23),('right_hip',24),('left_knee',25),('right_knee',26),('left_wrist',15),('right_wrist',16),('left_ankle',27),('right_ankle',28)]:
        if i in p: anchors[name]=p[i]
    choices=[]; any_hand=False
    for side,wrist,elbow,hand_ids in [('left',15,13,(17,19,21)),('right',16,14,(18,20,22))]:
        if wrist not in p: continue
        any_hand=True
        fingers=[p[i] for i in hand_ids if i in p]
        hand=.30*p[wrist]+.70*np.mean(fingers,axis=0) if len(fingers)>=2 else p[wrist]
        candidates=[]
        for name,target in anchors.items():
            if name in (side+'_elbow',side+'_wrist'): continue
            d=dist(hand,target)/s
            if abs(hand[2]-target[2])/s>.60: continue
            # Naturally hanging hands near the same hip are not a review gesture.
            if name==side+'_hip' and np.dot((p[wrist]-sh)[:2],axis[:2])>.85*s:
                if elbow not in p: continue
                u=p[elbow][:2]-p[wrist][:2]; v=sh[:2]-p[elbow][:2]
                if np.dot(u,v)/(max(np.linalg.norm(u)*np.linalg.norm(v),1e-6))>.65: continue
            limit=.21 if name in ('chest','abdomen','neck') else .25
            if d<=limit: candidates.append((d,name))
        candidates.sort()
        if candidates and (len(candidates)==1 or candidates[1][0]-candidates[0][0]>=.055):
            choices.append(candidates[0])
    if not choices: return 'unknown',None,any_hand
    if len({x[1] for x in choices})>1: return 'unknown',None,any_hand
    d,name=min(choices)
    return name,round(d,3),any_hand
