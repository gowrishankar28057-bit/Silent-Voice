"""SilentVoice V13: V8 ML-only posture with body-only temporal context."""
import argparse, time, threading, json, uuid
from collections import deque
from pathlib import Path
import cv2, numpy as np, pandas as pd, joblib
from motion_quality import visible
from gesture_v13 import inspect_gesture, GestureHold, PostureVote
from posture_v7 import transform, RAW
from live_v8 import decide
from association_v9 import ContextEngine
from motion_core import MotionWindow, from_mp, observations, describe
from motion_events import write_latest, append_event
import live_intelligence as ui

# V4 display anchors expanded; no change to original files on disk.
ui.REGIONS.update({'abdomen':(11,12,23,24),'left_ankle':(27,), 'right_ankle':(28,)})
old_region_point=ui.region_point
def region_point(points,region):
    if region=='chest' and all(i in points for i in (11,12,23,24)):
        sh=np.mean([points[11],points[12]],0); hip=np.mean([points[23],points[24]],0)
        return tuple(np.rint(sh+.30*(hip-sh)).astype(int))
    if region=='abdomen' and all(i in points for i in (11,12,23,24)):
        sh=np.mean([points[11],points[12]],0); hip=np.mean([points[23],points[24]],0)
        return tuple(np.rint(sh+.72*(hip-sh)).astype(int))
    if region=='neck' and all(i in points for i in (0,11,12)):
        sh=np.mean([points[11],points[12]],0)
        return tuple(np.rint(sh+.30*(np.array(points[0])-sh)).astype(int))
    return old_region_point(points,region)
ui.region_point=region_point

class VideoAdapter:
    def __init__(self, detector): self.detector=detector; self.last=-1
    def detect(self,image):
        self.last=max(self.last+1,time.monotonic_ns()//1_000_000)
        return self.detector.detect_for_video(image,self.last)

class Stable:
    def __init__(self,hold): self.hold=hold; self.key='unknown'; self.start=0.; self.last=None
    def update(self,key,now):
        if key!=self.key or (self.last is not None and now-self.last>.65): self.key=key; self.start=now
        self.last=now
        return key if key!='unknown' and now-self.start>=self.hold else 'unknown'

def fast_model(m):
    if hasattr(m,'n_jobs'): m.n_jobs=1
    return m

def local_review(region):
    return {'source':'local_rules','observation':('Hand near '+region.replace('_',' ')+'; possible discomfort-related gesture.' if region!='unknown' else 'No localized gesture established.'),'review':'Assess patient comfort and positioning using the existing care plan.','pain_status':'undetermined','medical_cause':'undetermined'}


def main():
    from features import extract,MODEL,make_detector
    import mediapipe as mp
    p=argparse.ArgumentParser(); p.add_argument('--posture-model',default='models/posture_v13.joblib'); p.add_argument('--camera',type=int,default=0); p.add_argument('--gemini',action='store_true'); p.add_argument('--auto-gemini',action='store_true'); p.add_argument('--cooldown',type=float,default=30); p.add_argument('--width',type=int,default=640); p.add_argument('--hold',type=float,default=.65); p.add_argument('--video-tracking',action='store_true',help='Use VIDEO tracking instead of the training-matched IMAGE detector'); p.add_argument('--diagnose',choices=['lying','sitting','standing']); p.add_argument('--seconds',type=float,default=15); p.add_argument('--score-threshold',type=float,default=.55); p.add_argument('--margin-threshold',type=float,default=.10); a=p.parse_args()
    if not (0<=a.score_threshold<=1 and 0<=a.margin_threshold<=1 and a.seconds>0): p.error('Invalid diagnostic settings')
    if a.auto_gemini and not a.gemini: p.error('--auto-gemini requires --gemini')
    obj=joblib.load(a.posture_model); model=fast_model(obj['model']); print('Loaded posture model:',a.posture_model, 'classes:',model.classes_)
    if obj.get('mode','raw')!='raw' or list(obj['columns'])!=list(RAW): raise SystemExit('Expected a compatible raw 60-feature posture model.')
    nov=joblib.load('models/novelty.joblib') if Path('models/novelty.joblib').exists() else None
    if nov:
        for m in nov['models'].values(): fast_model(m)
    behavior=fast_model(joblib.load('models/behavior.joblib')['model']) if Path('models/behavior.joblib').exists() else None
    if not MODEL.exists():
        with make_detector(): pass
    detector=mp.tasks.vision.PoseLandmarker.create_from_options(mp.tasks.vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),running_mode=mp.tasks.vision.RunningMode.VIDEO if a.video_tracking else mp.tasks.vision.RunningMode.IMAGE,num_poses=1))
    cap=cv2.VideoCapture(a.camera); cap.set(cv2.CAP_PROP_FRAME_WIDTH,a.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,480)
    if not cap.isOpened(): detector.close(); cap.release(); raise SystemExit('Cannot open camera')
    posture_stable=PostureVote(); gesture_stable=GestureHold(max(.4,a.hold)); tracker=ui.DisplayTracker(); win=MotionWindow(); context=ContextEngine()
    rf='unknown'; rfscore=0.; margin=0.; last_rf=-1e9; last_action=-1e9; last_export=-1e9; last_request=-1e9
    last_label='unknown'; since=time.monotonic(); prev=since; fps=0.; event=None; motion={}; worker=None; cloud={'state':'idle','event_id':None}; lock=threading.Lock()
    diagnostic=[]; diagnostic_start=time.monotonic()+5; diagnostic_last=-1e9
    if a.diagnose: print('Diagnostic:',a.diagnose,'- assume the posture within 5 seconds and hold it.')
    def send(evidence):
        t=time.monotonic(); result=None; error=None
        try:
            from gemini_fast import report
            # Compact body-only event; avoid sending raw landmarks or images.
            payload={k:evidence[k] for k in ('posture','posture_source','observed_seconds','body_motion','event','posture_context','pain_status','medical_cause')}
            payload['body_motion']={k:v for k,v in payload['body_motion'].items() if k not in ('action','action_model_score') or payload['body_motion'].get('action_model_agrees')}
            result=report(payload)
        except Exception as e: error=type(e).__name__; print('Gemini request failed:',error)
        record={'event_id':evidence['event_id'],'timestamp':time.time(),'latency_seconds':round(time.monotonic()-t,2),'status':'ready' if result is not None else 'error','report':result,'error':error}
        try: write_latest('output/gemini_report.json',record)
        except OSError as e: print('Gemini output error:',e)
        with lock: cloud.update(state=record['status'],event_id=record['event_id'],latency=record['latency_seconds'])
        if result is not None: print(json.dumps(record,indent=2))
    try:
        cv2.namedWindow('SilentVoice V13',cv2.WINDOW_NORMAL); cv2.resizeWindow('SilentVoice V13',1280,720)
        with detector:
            adapter=VideoAdapter(detector) if a.video_tracking else detector
            while True:
                ok,frame=cap.read()
                if not ok: break
                if frame.shape[1]>a.width: frame=cv2.resize(frame,(a.width,round(frame.shape[0]*a.width/frame.shape[1])))
                f,pts=extract(adapter,frame); now=time.monotonic(); h,w=frame.shape[:2]; points=visible(pts,w,h)
                new_prediction=False
                lower_visible=all(i in points for i in (11,12,23,24)) and any(all(i in points for i in chain) for chain in ((23,25,27),(24,26,28)))
                if f is None or not lower_visible: rf='unknown'; rfscore=0.; margin=0.; last_rf=-1e9
                elif now-last_rf>=.20:
                    new_prediction=True
                    probs=model.predict_proba(transform(pd.DataFrame([f],columns=RAW),obj.get('mode','raw')))[0]
                    order=np.argsort(probs); i=int(order[-1]); rfscore=float(probs[i]); margin=rfscore-float(probs[order[-2]]); rf=str(model.classes_[i]); last_rf=now
                candidate,score,source,tilt=decide(f,rf,rfscore,margin)
                if not lower_visible: candidate,score,source='unknown',None,'lower body not visible'
                elif rfscore<a.score_threshold or margin<a.margin_threshold: candidate,score,source='unknown',None,'ambiguous ML score'
                label=posture_stable.update(candidate,now,new_prediction)
                if a.diagnose and now>=diagnostic_start and now-diagnostic_last>=.25:
                    diagnostic.append({'truth':a.diagnose,'raw':rf,'final':label,'score':round(rfscore,3),'margin':round(margin,3),'lower_visible':lower_visible,'timestamp':time.time()}); diagnostic_last=now
                if label!=last_label: since=now; last_label=label
                elapsed=now-since if label!='unknown' else 0.
                region,distance,hand_ok,gesture_reason=inspect_gesture(points)
                active=gesture_stable.update(region,now); new_event=False
                if active=='unknown': event=None
                elif event is None or active!=event['region']:
                    event={'event_id':uuid.uuid4().hex[:12],'region':active,'source':'proximity_rule','observed_behavior':'sustained projected hand proximity','timestamp':time.time(),'pain_status':'undetermined','medical_cause':'undetermined','review_required':True}; new_event=True
                if event: event['observed_duration_seconds']=round(now-gesture_stable.start,2)
                seq=win.update(from_mp(pts,w,h),now)
                if seq is None: motion={}; last_action=-1e9
                elif now-last_action>=.5:
                    motion=observations(seq); motion.pop('near_region',None); motion.pop('near_fraction',None)
                    if nov and f is not None and label in nov['models']:
                        motion['pose_novelty']=bool(nov['models'][label].predict(pd.DataFrame([f],columns=nov['columns']))[0]==-1)
                    if behavior is not None:
                        probs=behavior.predict_proba([describe(seq)])[0]; i=int(np.argmax(probs)); motion.update(action=str(behavior.classes_[i]),action_model_score=round(float(probs[i]),3))
                    last_action=now
                # NTU cannot classify shoulders. Its action labels remain separate evidence,
                # and never override the regional geometry or establish actual pain.
                if f is None or label=='unknown': motion.pop('pose_novelty',None)
                motion.update(raw_posture=rf,raw_posture_score=round(rfscore,3),posture_decision_reason=source,near_region=active,projected_distance=distance if active!='unknown' else None,hand_tracking_available=hand_ok,torso_tilt_deg=tilt)
                if 'action' in motion:
                    motion['action_model_agrees']=bool(active!='unknown' and motion['action']==('touch_'+active) and motion['action_model_score']>=.75)
                motion['candidate_region']=region; motion['gesture_reason']=gesture_reason; motion['gesture_hold_progress']=round(gesture_stable.progress(now),2)
                motion['display']='Motion: '+('near '+active.replace('_',' ') if active!='unknown' else 'no stable region')
                motion['novelty_display']='Novelty: '+('unusual pose' if motion['pose_novelty'] else 'within baseline') if 'pose_novelty' in motion else 'Novelty: unavailable'
                signal={'active':True,'source':'gesture_review','region':active,'note':'Possible discomfort; pain unconfirmed'} if event else ui.empty_signal('No stable gesture; pain unknown')
                instant=1/max(now-prev,.001); prev=now; fps=instant if not fps else .9*fps+.1*instant
                ev_id=event['event_id'] if event else None
                evidence={'timestamp':time.time(),'event_id':ev_id,'posture':label,'posture_source':source if label!='unknown' else 'undetermined','posture_model_score':round(score,3) if label!='unknown' and score is not None else None,'observed_seconds':round(elapsed,1),'tracking_available':bool(points),'behavior_model_loaded':behavior is not None,'novelty_model_loaded':nov is not None,'body_motion':{k:v for k,v in motion.items() if not k.endswith('display')},'event':dict(event) if event else None,'local_review':local_review(active),'pain_status':'undetermined','medical_cause':'undetermined'}
                evidence['discomfort_indication']={'status':'possible_discomfort_behavior' if event else 'not_observed','region':active if event else None,'source':'projected_hand_proximity_rule','pain_confirmed':None}
                evidence['posture_context']=context.update(now,label,bool(points),event,motion)
                evidence['local_review']['review']=evidence['posture_context']['review']
                display_signal=signal if event or region=='unknown' else {'active':True,'source':'proximity_rule','region':region,'note':'Candidate only; pain unknown'}
                canvas=ui.dashboard(frame,pts,tracker,label,score or 0,elapsed,fps,display_signal,False,a.gemini,now,f is not None,motion)
                # Explicit visual semantics: a red review marker is not a pain measurement.
                if event:
                    cv2.rectangle(canvas,(211,94),(870,119),(27,27,80),-1)
                    ui.text(canvas,'POSSIBLE DISCOMFORT BEHAVIOR - PAIN UNCONFIRMED',222,112,.49,ui.WHITE)
                    cv2.rectangle(canvas,(905,432),(1249,585),ui.PANEL,-1)
                    ui.text(canvas,'POSSIBLE DISCOMFORT',910,456,.66,ui.RED,2)
                    ui.text(canvas,'Region: '+active.replace('_',' ').title(),910,487,.55,ui.WHITE)
                    ui.text(canvas,'Sustained hand proximity (rule)',910,515,.48,ui.MUTED)
                    ui.text(canvas,'Pain: unconfirmed',910,545,.55,ui.WHITE)
                    ui.text(canvas,'Review, not a diagnosis',910,572,.49,ui.WHITE)
                else:
                    cv2.rectangle(canvas,(905,432),(1249,585),ui.PANEL,-1)
                    ui.text(canvas,'NO STABLE GESTURE',910,456,.66,ui.AMBER,2)
                    ui.text(canvas,('Candidate: '+region.replace('_',' ').title())[:39],910,487,.49,ui.WHITE)
                    ui.text(canvas,gesture_reason[:44],910,514,.40,ui.MUTED)
                    cv2.rectangle(canvas,(910,528),(1235,536),ui.BORDER,-1)
                    if region!='unknown': cv2.rectangle(canvas,(910,528),(910+int(325*gesture_stable.progress(now)),536),ui.AMBER,-1)
                    ui.text(canvas,'Pain: unknown (not ruled out)',910,564,.50,ui.WHITE)
                # Replace RF score area so geometry is not mislabeled as ML confidence.
                cv2.rectangle(canvas,(902,161),(1248,216),ui.PANEL,-1)
                ui.text(canvas,('Raw ML: %s %.0f%%'%(rf,100*rfscore)),910,181,.48,ui.CYAN)
                ui.text(canvas,('Final: '+label+' | margin %.0f%%'%(100*margin))[:43],910,204,.38,ui.MUTED)
                ctx=evidence['posture_context']
                cv2.rectangle(canvas,(900,598),(1250,651),ui.PANEL,-1)
                ui.text(canvas,'30s posture changes: '+str(ctx['observed_posture_changes']),910,620,.44,ui.CYAN)
                ui.text(canvas,'Prior same-region events: '+str(ctx['prior_same_region_events']),910,641,.44,ui.MUTED)
                with lock: status=dict(cloud)
                cloud_text='OFF' if not a.gemini else status['state'].upper()+(' %.1fs'%status['latency'] if status['state'] in ('ready','error') and 'latency' in status else '')
                if status['state'] in ('ready','error') and status['event_id']!=ev_id: cloud_text+=' (previous event)'
                ui.text(canvas,'GEMINI: '+cloud_text+'  |  Local result independent',560,686,.46,ui.MUTED)
                cv2.imshow('SilentVoice V13',canvas); key=cv2.waitKey(1)&255
                if key in (ord('q'),27) or (a.diagnose and now>=diagnostic_start+a.seconds): break
                if now-last_export>=.5 or new_event:
                    try: write_latest('output/body_latest.json',evidence)
                    except OSError as e: print('Local output error:',e)
                    last_export=now
                if new_event:
                    try: append_event('output/body_events.jsonl',evidence)
                    except OSError as e: print('Event log error:',e)
                    print('Local gesture:',active,'| Pain unknown')
                if a.gemini and (key==ord('g') or (a.auto_gemini and new_event and now-last_request>=max(10,a.cooldown))):
                    if not(worker and worker.is_alive()):
                        last_request=now
                        with lock: cloud.update(state='pending',event_id=ev_id)
                        worker=threading.Thread(target=send,args=(evidence,),daemon=True); worker.start()
                    else: print('Gemini busy; local results continue. Press G after completion for current evidence.')
    finally:
        cap.release(); cv2.destroyAllWindows()
        if a.diagnose and diagnostic:
            from collections import Counter
            Path('output').mkdir(exist_ok=True)
            name=Path('output')/('diagnose_v13_'+a.diagnose+'.json')
            result={'model':a.posture_model,'truth':a.diagnose,'samples':len(diagnostic),'raw_counts':dict(Counter(r['raw'] for r in diagnostic)),'final_counts':dict(Counter(r['final'] for r in diagnostic)),'tracking_rejected':sum(not r['lower_visible'] for r in diagnostic),'rows':diagnostic}
            name.write_text(json.dumps(result,indent=2)); print('Diagnostic:', {k:v for k,v in result.items() if k!='rows'},'Saved',name)

if __name__=='__main__': main()
