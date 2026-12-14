import unittest
from unittest.mock import patch
from face.jury import Panel,cv2,np
from face.sequence_data import plan,store
class Jury(unittest.TestCase):
    def test_replay(self):
        p=Panel()
        sha=next(a for a,y,s in plan() if s=="train" and y==1)
        cap=cv2.VideoCapture(str(store/(sha+".mp4")))
        from face.posed import resize
        ok,f=cap.read()
        f=resize(f)
        with patch("face.jury.time.monotonic",return_value=0):
            for i in range(16):p.step(f,i/8)
            for i in range(1,121):
                ok,frame=cap.read()
                if ok and i%3==0:p.step(resize(frame),2+i/24)
        cap.release()
        self.assertEqual(len(p.alts),16)
        print("Synthetic replay",p.state)
        self.assertIn(p.state[0],["Unclear","Pain-like expression","Other expression","Resting expression"])
        panel=p.render(np.zeros((480,640,3),np.uint8))
        self.assertEqual(panel.shape,(670,1160,3))
        p.clear("multiple faces")
        self.assertIsNone(p.ref)
        self.assertEqual(len(p.m.history),0)
        self.assertEqual(p.state[0],"Check camera view")
    def test_close(self):
        p=Panel.__new__(Panel)
        p.box=None
        p.state=("Pain-like expression","The last two seconds resemble the posed pain expressions used in training.","Restoring the middle of the face to its resting appearance lowered the score most.")
        self.assertTrue(cv2.imencode(".png",p.render(np.full((480,640,3),65,np.uint8)))[0])
