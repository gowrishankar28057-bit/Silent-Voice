"""Body-only temporal context. Experimental observation rules, not a pain classifier."""
from collections import deque
import math

LABELS = {'lying', 'sitting', 'standing'}

class ContextEngine:
    def __init__(self, window=30., gap=1.5):
        self.window = window
        self.gap = gap
        self.reset()

    def reset(self):
        self.last = None
        self.label = None
        self.since = None
        self.changes = deque()
        self.events = deque()
        self.active_id = None
        self.active_context = None
        self.started = None

    def update(self, now, posture, valid, event, motion):
        if not valid or (self.last is not None and now-self.last > self.gap):
            self.reset()
        if not valid:
            return self._result('tracking_unavailable', None, None, 0, 0)
        self.last = now
        if self.started is None: self.started = now
        if posture not in LABELS:
            self.label = self.since = None
        elif self.label != posture:
            if self.label is not None: self.changes.append(now)
            self.label, self.since = posture, now
        while self.changes and now-self.changes[0] > self.window: self.changes.popleft()
        while self.events and now-self.events[0][0] > self.window: self.events.popleft()
        duration = None if self.since is None else now-self.since
        if not event:
            self.active_id = self.active_context = None
            out = self._result('no_stable_gesture', posture, duration, len(self.changes), 0)
        else:
            eid, region = event['event_id'], event['region']
            if eid != self.active_id:
                self.active_id = eid
                prior = sum(r==region for _,r in self.events)
                self.events.append((now,region))
                # Freeze context at first confirmation; never substitute later observations for earlier evidence.
                self.active_context = {'posture_at_confirmation': posture if posture in LABELS else None,
                    'posture_seconds_at_confirmation': round(duration,1) if duration is not None else None,
                    'posture_changes_before_confirmation': len(self.changes),
                    'prior_same_region_events': prior,
                    'history_seconds_at_confirmation': round(min(self.window,now-self.started),1)}
            ctx = self.active_context
            state = 'gesture_with_posture_context' if ctx['posture_at_confirmation'] else 'gesture_posture_unknown'
            out = self._result(state, posture, duration, len(self.changes), ctx['prior_same_region_events'])
            out.update(event_id=eid, region=region, event_context=dict(ctx))
            out['review'] = 'Assess comfort and positioning against the existing care plan; check other possible explanations. Do not reposition solely on this result.'
        out['history_seconds'] = round(min(self.window,now-self.started),1)
        val = motion.get('motion_change')
        if isinstance(val,(float,int)) and math.isfinite(val): out['normalized_motion_change'] = round(float(val),4)
        if isinstance(motion.get('pose_novelty'),bool): out['pose_novelty'] = motion['pose_novelty']
        return out

    def _result(self, state, posture, duration, changes, prior):
        return {'state':state,'source':'local_temporal_rules','window_seconds':self.window,
                'current_posture':posture if posture in LABELS else None,
                'current_posture_seconds':round(duration,1) if duration is not None else None,
                'observed_posture_changes':changes,'prior_same_region_events':prior,
                'pain_status':'undetermined','medical_cause':'undetermined',
                'association_status':'not_established',
                'review':'No automatic intervention. Continue observation; no alert does not exclude pain.'}
