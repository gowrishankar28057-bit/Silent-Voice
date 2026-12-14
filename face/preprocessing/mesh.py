"""Optional local movement visualization. Blendshapes are not calibrated FACS."""
import mediapipe as mp
from .camera import checked,cv2,np

channels=[
 ("Brow contraction",("browDownLeft","browDownRight")),
 ("Orbital tightening",("eyeSquintLeft","eyeSquintRight","cheekSquintLeft","cheekSquintRight")),
 ("Nose wrinkling",("noseSneerLeft","noseSneerRight")),
 ("Upper lip raise",("mouthUpperUpLeft","mouthUpperUpRight")),
 ("Eye closure",("eyeBlinkLeft","eyeBlinkRight"))]

class Mesh:
    def __init__(self):
        file=checked("face_landmarker.task","64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff")
        v=mp.tasks.vision
        opts=v.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(file)),
            num_faces=2,output_face_blendshapes=True)
        self.model=v.FaceLandmarker.create_from_options(opts)
        self.edges=np.array([(e.start,e.end) for e in v.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION])
    def read(self,frame):
        data=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        result=self.model.detect(data)
        if len(result.face_landmarks)!=1 or len(result.face_blendshapes)!=1:return None
        points=np.array([(p.x,p.y) for p in result.face_landmarks[0]])
        if not np.isfinite(points).all():return None
        scores={s.category_name:s.score for s in result.face_blendshapes[0]}
        bars=np.array([np.mean([scores.get(n,np.nan) for n in names]) for _,names in channels])
        if not np.isfinite(bars).all():return None
        return (points*np.array(frame.shape[1::-1])).astype(np.int32),bars
    def paint(self,frame,points):
        layer=frame.copy()
        cv2.polylines(layer,points[self.edges],False,(195,255,132),1,cv2.LINE_AA)
        cv2.addWeighted(layer,.32,frame,.68,0,frame)
