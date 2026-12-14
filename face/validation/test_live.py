import unittest,time
import numpy as np
from face.live import Viewer,torch

class Mock:
    n=1
    def setInputSize(self,size): pass
    def detect(self,frame): return 1,np.tile([5,5,150,150]+[40,40]*5+[.98],(self.n,1))

class LiveTest(unittest.TestCase):
    def test_no_carryover(self):
        d=Mock()
        v=Viewer(d,"cuda" if torch.cuda.is_available() else "cpu")
        x=np.random.default_rng(1).integers(0,255,(160,160,3),dtype=np.uint8)
        for _ in range(27): result=v.update(x,time.monotonic())
        self.assertEqual(result[0],"near baseline")
        self.assertEqual(v.grid.shape,(14,14))
        self.assertEqual(v.render(x,result,True).shape,(540,1000,3))
        y=x.copy()
        y[:80]=0
        self.assertEqual(v.update(y,time.monotonic())[0],"appearance changed")
        for n,delay in [(2,0),(0,0),(1,1)]:
            d.n=n
            result=v.update(x,time.monotonic()-delay)
            self.assertIsNone(result[2])
            self.assertIsNone(v.grid)
            self.assertFalse(v.curve)
            v.render(x,result,False)

    def test_demo(self):
        from face.syn import load_demo,folder
        score=load_demo(folder/"demo.pt")
        a=np.ones(512,dtype=np.float32)/np.float32(np.sqrt(512))
        self.assertTrue(0<=score(a,a)<=1)
        v=Viewer(Mock(),"cpu",lambda a,b:.95)
        v.base=a
        v.limit=.025
        for _ in range(4): self.assertEqual(v.classify(a,.1),"Checking expression...")
        self.assertEqual(v.classify(a,.1),"Pain-like expression")
        self.assertEqual(v.classify(a,0),"Near resting reference")
        self.assertFalse(v.votes)
        v.demo=lambda a,b:.1
        for _ in range(5): text=v.classify(a,.1)
        self.assertEqual(text,"Other expression")
        v.reset()
        self.assertEqual(v.message,"Waiting for reference")
    def test_plain_labels(self):
        viewer=Viewer.__new__(Viewer)
        viewer.demo=True
        viewer.message="Pain-like expression"
        self.assertEqual(viewer.display("appearance changed",.2)[0],"Pain-like expression")
        for status in ("multiple faces","stale","no face","lighting or blur","framing"):
            self.assertNotIn("Pain-like",viewer.display(status,None)[0])
        viewer.message="Near resting reference"
        self.assertEqual(viewer.display("near baseline",0)[0],"Resting expression")
