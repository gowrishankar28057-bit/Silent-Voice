"""Experimental observation events. No clinical pain inference or diagnosis."""
from collections import deque
import json, math, time, uuid
from pathlib import Path

class EventTracker:
    def __init__(self, hold=2.0, clear=1.0):
        self.hold=hold; self.clear=clear; self.key=None; self.start=0.; self.last_seen=0.
        self.active=None; self.history=deque(maxlen=60)
    def update(self, now, motion, posture, duration, signal, valid):
        if not valid:
            self.key=None; self.active=None; self.history.clear()
            return None, False
        self.history.append((now, posture, motion.get('near_region','unknown'), motion.get('pose_novelty'), motion.get('motion_change')))
        while self.history and now-self.history[0][0]>30: self.history.popleft()
        key=None
        if signal.get('active') and signal.get('source')=='body_action_ml':
            key=('body_action_ml',signal['region'],motion.get('action','unknown'))
        elif motion.get('near_region') in ('head','neck','chest'):
            key=('proximity_rule',motion['near_region'],'sustained projected hand proximity')
        if key is None:
            self.key=None
            if self.active and now-self.last_seen>=self.clear: self.active=None
            return self.active, False
        self.last_seen=now
        if key!=self.key:
            self.key=key; self.start=now
            self.active=None
        if self.active is not None:
            self.active['observed_duration_seconds']=round(now-self.start,1)
            return self.active,False
        if now-self.start<self.hold: return None,False
        self.active={'event_id':uuid.uuid4().hex[:12], 'timestamp':time.time(),
            'source':key[0], 'region':key[1], 'observed_behavior':key[2],
            'observed_duration_seconds':round(now-self.start,1), 'posture':posture,
            'posture_duration_seconds':round(duration,1), 'pain_status':'undetermined',
            'medical_cause':'undetermined','review_required':True}
        return self.active, True
    def summary(self):
        h=list(self.history); novelty=[x[3] for x in h if x[3] is not None]
        changes=[float(x[4]) for x in h if x[4] is not None and math.isfinite(float(x[4]))]
        return {'window_seconds':round(h[-1][0]-h[0][0],1) if h else 0,
            'observations':len(h),'postures_seen':sorted({x[1] for x in h if x[1]!='unknown'}),
            'regions_seen':sorted({x[2] for x in h if x[2]!='unknown'}),
            'novelty_fraction':round(sum(novelty)/len(novelty),3) if novelty else None,
            'mean_normalized_motion_change':round(sum(changes)/len(changes),4) if changes else None}

def write_latest(path, evidence):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(evidence,indent=2,allow_nan=False),encoding='utf-8'); tmp.replace(path)

def append_event(path,evidence):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f: f.write(json.dumps(evidence,allow_nan=False)+'\n')
