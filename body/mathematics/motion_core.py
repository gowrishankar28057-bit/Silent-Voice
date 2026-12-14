"""Shared 2-D geometry for live MediaPipe and optional NTU Kinect RGB coordinates.
Outputs are behavioral observations, never clinical pain scores.
"""
from collections import deque
import numpy as np

# head, L/R shoulder, L/R elbow, L/R wrist, L/R hip, L/R knee, L/R ankle
MP = [0,11,12,13,14,15,16,23,24,25,26,27,28]
NTU = [3,4,8,5,9,6,10,12,16,13,17,14,18] # zero-based Kinect joints
TARGETS = ['head','neck','chest','hip_area']
REGION = {'head':'head','neck':'neck','chest':'chest','hip_area':'lower_back'}

def normalize(xy):
    xy=np.asarray(xy,dtype=float)
    if xy.shape!=(13,2) or not np.isfinite(xy).all(): return None
    shoulder=xy[[1,2]].mean(0); hip=xy[[7,8]].mean(0)
    scale=np.linalg.norm(shoulder-hip)
    if scale<5: return None
    return (xy-hip)/scale

def from_mp(points,w,h):
    if points is None or len(points)<33: return None
    if any(points[i].visibility<.55 or not (0<=points[i].x<1 and 0<=points[i].y<1) for i in MP): return None
    return normalize([[points[i].x*w, points[i].y*h] for i in MP])

def angle(a,b,c):
    u=a-b; v=c-b; d=np.linalg.norm(u)*np.linalg.norm(v)
    if d<1e-6: return 0.
    return float(np.degrees(np.arccos(np.clip(np.dot(u,v)/d,-1,1))))

def geometry(p):
    sh=p[[1,2]].mean(0); hip=p[[7,8]].mean(0)
    anchors=np.array([p[0],sh+.22*(p[0]-sh),sh+.33*(hip-sh),hip])
    d=np.linalg.norm(p[[5,6],None,:]-anchors[None,:,:],axis=-1)
    angles=np.array([angle(p[a],p[b],p[c]) for a,b,c in [(1,3,5),(2,4,6),(7,9,11),(8,10,12)]])/180
    return np.r_[d.ravel(),angles,p.ravel()]

def describe(seq):
    """Window features: distance, angles, coordinate distributions, motion changes."""
    s=np.asarray(seq,dtype=float)
    if s.shape!=(20,13,2) or not np.isfinite(s).all(): return None
    g=np.asarray([geometry(p) for p in s]); delta=np.linalg.norm(np.diff(s,axis=0),axis=-1)
    return np.r_[g.mean(0),g.std(0),np.quantile(g,.1,axis=0),delta.mean(0),delta.max(0)]

class MotionWindow:
    def __init__(self): self.samples=deque(maxlen=20); self.last=None
    def update(self,p,t):
        if p is None:
            self.samples.clear(); self.last=None; return None
        if self.last is not None and t-self.last>.25: self.samples.clear(); self.last=None
        if self.last is None or t-self.last>=.095:
            self.samples.append(p); self.last=t
        if len(self.samples)<20: return None
        return np.asarray(self.samples)

def observations(seq):
    d=np.asarray([geometry(p)[:8].reshape(2,4) for p in seq])
    # Projected proximity only, not proven physical contact. Ignore the hip region
    # in heuristic review because naturally hanging hands often appear there.
    near=(d.min(axis=1)<.34).mean(axis=0)
    idx=int(np.argmax(near[:3])); target=TARGETS[idx] if near[idx]>=.8 else 'unknown'
    change=np.linalg.norm(np.diff(seq,axis=0),axis=-1)
    angles=geometry(seq[-1])[8:12]*180
    return {'near_region':target,'near_fraction':round(float(near[idx]),2),
            'motion_change':round(float(change.mean()),3),
            'angles_deg':dict(zip(['left_elbow','right_elbow','left_knee','right_knee'],np.round(angles,1).tolist()))}
