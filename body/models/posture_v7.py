"""Shared features and conservative posture decision for an upright side/front camera."""
import numpy as np
import pandas as pd
JOINTS=[0,7,8,11,12,13,14,15,16,23,24,25,26,27,28]
RAW=[f'j{i}_{k}' for i in JOINTS for k in 'xyzv']
LABELS=['lying','sitting','standing']

def angle(a,b):
    n=np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b)/n,-1,1)))) if n>1e-6 else -9.

def tilt(v):
    return float(np.degrees(np.arctan2(abs(v[0]),abs(v[1])))) if np.linalg.norm(v[:2])>.05 else -9.

def describe(f):
    a=np.asarray(f,dtype=float).reshape(15,4)
    p={i:r[:3] for i,r in zip(JOINTS,a) if np.isfinite(r).all() and r[3]>=.55}
    d={}
    torso=all(i in p for i in (11,12,23,24))
    up=(p[11]+p[12]-p[23]-p[24])/2 if torso else None
    d['torso_tilt']=tilt(up) if torso else -9.
    legs=[]
    for side,(s,h,k,n) in zip(('l','r'),((11,23,25,27),(12,24,26,28))):
        ok=all(i in p for i in (s,h,k,n))
        d[side+'_visible']=float(ok)
        keys=('knee2','knee3','hip2','hip3','thigh_tilt','shin_tilt','drop','thigh_depth','knee_drop','span','length')
        vals=[-9.]*len(keys)
        if ok:
            th=p[k]-p[h]; sh=p[n]-p[k]; trunk=p[s]-p[h]; leg=p[n]-p[h]
            vals=[angle(-th[:2],sh[:2]),angle(-th,sh),angle(trunk[:2],th[:2]),angle(trunk,th),tilt(th),tilt(sh),float(leg[1]),abs(float(th[2])),float(th[1]),abs(float(leg[0])),float(np.linalg.norm(leg[:2]))]
            if min(np.linalg.norm(th[:2]),np.linalg.norm(sh[:2]))>.15: legs.append(dict(zip(keys,vals)))
        d.update({side+'_'+key:val for key,val in zip(keys,vals)})
    d['valid_legs']=float(len(legs))
    return d, legs

def transform(df,mode):
    base=df[RAW].astype(float).reset_index(drop=True)
    if mode=='raw': return base
    geo=pd.DataFrame([describe(f)[0] for f in base.to_numpy()])
    return geo if mode=='geometry' else pd.concat([base,geo],axis=1)

def geometry(f):
    d,legs=describe(f); t=d['torso_tilt']
    if t<0 or not legs: return 'unknown',t,'insufficient lower-body visibility'
    if t<=30:
        stands=[l for l in legs if l['knee2']>=155 and l['hip2']>=145 and l['thigh_tilt']<=30 and l['shin_tilt']<=30 and l['drop']>=1.05]
        sits=[l for l in legs if 55<=l['hip2']<=125 and 50<=l['knee2']<=135 and l['thigh_tilt']>=48 and l['shin_tilt']<=40 and l['drop']>.25]
        if len(stands)==len(legs): return 'standing',t,'upright torso and extended legs'
        if len(sits)==len(legs): return 'sitting',t,'upright torso and bent legs'
    if t>=65:
        # Avoid mistaking an upright person's forward bend for a horizontal body.
        a=np.asarray(f).reshape(15,4); p={i:r[:3] for i,r in zip(JOINTS,a)}
        up=(p[11]+p[12]-p[23]-p[24])/2
        matches=[]
        for h,k,n in ((23,25,27),(24,26,28)):
            if any(a[JOINTS.index(i),3]<.55 for i in (h,k,n)): continue
            thigh=p[k]-p[h]; leg=p[n]-p[h]
            matches.append(abs(thigh[0])>.45 and abs(thigh[1])<.55 and np.dot(thigh[:2],up[:2])<-.25 and abs(leg[1])<.85 and abs(leg[0])>.55)
        if matches and all(matches): return 'lying',t,'horizontal torso and lower body'
    return 'unknown',t,'ambiguous geometry'

def decide(f,raw,score,margin):
    if f is None: return 'unknown',None,'tracking',None
    g,t,reason=geometry(f)
    if reason=='insufficient lower-body visibility': return 'unknown',None,reason,t if t>=0 else None
    if g!='unknown':
        return g,(score if raw==g else None),('ML + geometry' if raw==g else 'geometry: '+reason),t
    # Refuse strongly contradictory screen orientation; not a clinical or overhead classifier.
    if (raw=='lying' and t<40) or (raw in ('standing','sitting') and t>=65):
        return 'unknown',None,'orientation conflict',t
    if score<.70 or margin<.15 or raw not in LABELS: return 'unknown',None,'low model separation',t
    return raw,score,'ML',t
