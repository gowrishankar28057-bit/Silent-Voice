import unittest
import numpy as np
from gesture_v10 import inspect_gesture, GestureHold

class Tests(unittest.TestCase):
    def points(self):
        return {i:np.array([x,y,0.]) for i,(x,y) in {0:(100,45),11:(65,100),12:(135,100),23:(75,200),24:(125,200),13:(45,160),14:(155,160),15:(45,225),16:(155,225),25:(75,290),26:(125,290)}.items()}
    def touch(self,p,xy):
        for i in (16,18,20,22): p[i]=np.array([*xy,0.])
    def test_left_shoulder(self):
        p=self.points(); self.touch(p,(65,100)); self.assertEqual(inspect_gesture(p)[0],'left_shoulder')
    def test_chest(self):
        p=self.points(); self.touch(p,(100,133)); self.assertEqual(inspect_gesture(p)[0],'chest')
    def test_head(self):
        p=self.points(); self.touch(p,(100,45)); self.assertEqual(inspect_gesture(p)[0],'head')
    def test_neutral(self): self.assertEqual(inspect_gesture(self.points())[0],'unknown')
    def test_no_tracking(self): self.assertEqual(inspect_gesture({})[0],'unknown')
    def test_upper_body(self):
        p=self.points(); del p[23]; del p[24]; self.touch(p,(65,100)); self.assertEqual(inspect_gesture(p)[0],'left_shoulder')
    def test_hold(self):
        h=GestureHold(); self.assertEqual(h.update('head',0),'unknown'); self.assertEqual(h.update('head',.35),'unknown'); self.assertEqual(h.update('head',.7),'head'); self.assertEqual(h.update('unknown',.8),'unknown')
    def test_gap(self):
        h=GestureHold(); h.update('head',0); h.update('head',.3); self.assertEqual(h.update('head',2),'unknown')
if __name__=='__main__': unittest.main()
