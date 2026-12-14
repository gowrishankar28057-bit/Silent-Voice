import unittest
import numpy as np
from gesture_v13 import inspect_gesture,GestureHold,PostureVote
class Test(unittest.TestCase):
    def points(self): return {i:np.array([x,y,0.]) for i,x,y in [(0,100,45),(11,65,100),(12,135,100),(23,75,200),(24,125,200),(13,60,145),(14,140,145),(15,60,195),(16,140,195)]}
    def test_shoulder(self):
        p=self.points(); p[16]=np.array([70,110,0.]); p[18]=np.array([65,100,0.]); self.assertEqual(inspect_gesture(p)[0],'left_shoulder')
    def test_chest(self):
        p=self.points(); p[16]=np.array([105,135,0.]); p[18]=np.array([100,130,0.]); self.assertEqual(inspect_gesture(p)[0],'chest')
    def test_relaxed(self): self.assertEqual(inspect_gesture(self.points())[0],'unknown')
    def test_missing(self): self.assertEqual(inspect_gesture({})[0],'unknown')
    def test_slow(self):
        h=GestureHold(); self.assertEqual(h.update('head',0),'unknown'); h.update('head',.4); self.assertEqual(h.update('head',.8),'head'); self.assertEqual(h.update('unknown',.9),'unknown'); self.assertEqual(h.update('head',2),'unknown')
    def test_change(self):
        h=GestureHold(); h.update('chest',0); h.update('chest',.4); self.assertEqual(h.update('shoulder',.8),'unknown')
    def test_vote(self):
        v=PostureVote(); v.update('sitting',0); v.update('sitting',.2); self.assertEqual(v.update('sitting',.4),'sitting'); self.assertEqual(v.update('lying',.6),'unknown'); self.assertEqual(v.update('lying',.8),'lying'); self.assertEqual(v.update('unknown',.9),'unknown')
if __name__=='__main__': unittest.main()
