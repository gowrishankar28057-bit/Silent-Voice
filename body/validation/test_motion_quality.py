import unittest
import numpy as np
from motion_quality import posture_guard,hand_region

def person():
    p={0:(200,60),11:(155,110),12:(245,110),13:(150,190),14:(250,190),15:(150,275),16:(250,275),23:(165,260),24:(235,260),25:(165,380),26:(235,380),27:(165,490),28:(235,490)}
    return {i:np.array([x,y,0.],float) for i,(x,y) in p.items()}

class Test(unittest.TestCase):
    def test_standing(self): self.assertEqual(posture_guard(person(),'standing',.95)[0],'standing')
    def test_lying(self):
        p={i:np.array([v[1],600-v[0],v[2]]) for i,v in person().items()}
        self.assertEqual(posture_guard(p,'standing',.95)[:3],('lying_like',None,'geometry'))
    def test_missing_legs(self):
        p={i:np.array([v[1],600-v[0],v[2]]) for i,v in person().items() if i<25}
        self.assertEqual(posture_guard(p,'standing',.95)[0],'unknown')
    def test_regions(self):
        for region,point in [('left_shoulder',(155,110)),('right_shoulder',(245,110)),('chest',(200,162.5)),('head',(200,60)),('left_knee',(165,380)),('abdomen',(200,218))]:
            with self.subTest(region=region):
                p=person(); p.pop(15) # isolate one visible hand
                p[16]=np.array([*point,0.]); self.assertEqual(hand_region(p)[0],region)
    def test_depth_separation(self):
        p=person(); p.pop(15); p[16]=np.array([155.,110.,200.]); self.assertEqual(hand_region(p)[0],'unknown')
    def test_ambiguous(self):
        p=person(); p.pop(15); p[16]=np.array([200.,77.5,0.]); self.assertEqual(hand_region(p)[0],'unknown')
    def test_no_tracking(self): self.assertEqual(hand_region({})[0],'unknown')
    def test_resting(self): self.assertEqual(hand_region(person())[0],'unknown')
if __name__=='__main__': unittest.main()
