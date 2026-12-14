import unittest
import numpy as np
from face.pose_check import PoseCheck
from face.live import Viewer
from face.posed import load,metrics,resize
from pathlib import Path

class Tests(unittest.TestCase):
    def test_check(self):
        check=PoseCheck(0)
        for i in range(12):
            output="Pain-like expression" if "grimace" in check.prompts[i] else "Resting expression"
            for t in range(10): check.step(i*4+2+.1*t,output)
            check.step((i+1)*4,"unknown")
        self.assertEqual(check.correct,12)
        self.assertEqual(check.false_alarms,0)
        self.assertEqual(check.unclear,0)
    def test_absent(self):
        check=PoseCheck(0)
        for i in range(12): check.step(4*(i+1),"unknown")
        self.assertEqual(check.unclear,12)
    def test_score(self):
        r=metrics(np.array([.75,.3,.51,.49]),np.array([1,0,0,1]),np.array([1,1,2,2]))
        self.assertEqual((r["correct"],r["accepted"],r["accepted_correct"]),(2,2,2))
        self.assertEqual(resize(np.zeros((720,1280,3),dtype=np.uint8)).shape,(360,640,3))
    def test_gates(self):
        v=Viewer.__new__(Viewer)
        v.reset()
        def fn(base,z): return z
        fn.posed=True
        v.demo=fn
        for i in range(5): title=v.classify(1,None)
        self.assertEqual(title,"Pain-like expression")
        self.assertEqual(v.classify(0,None),"Expression unclear")
        for i in range(4):title=v.classify(0,None)
        self.assertEqual(title,"Resting expression")
        v.reset()
        self.assertEqual(v.classify(1,None),"Checking expression...")
        with self.assertRaises(ValueError):load(Path("reports/syn/demo.pt"))

    def test_change(self):
        from face.paired import load_change
        m=load_change()
        z=np.zeros(512,dtype=np.float32)
        self.assertTrue(0<=m(z,z)<=1)
        self.assertTrue(m.paired)
        v=Viewer.__new__(Viewer)
        v.demo=m
        v.reset()
        v.limit=.025
        v.base=z
        self.assertEqual(v.classify(z,0),"Near resting reference")
        self.assertEqual(v.classify(z,.1),"Checking expression...")
