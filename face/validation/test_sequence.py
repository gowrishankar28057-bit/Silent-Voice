import unittest
from face.stream import Stream,np
from face.sequence_data import plan,store
class Checks(unittest.TestCase):
    def test_reference(self):
        m=Stream()
        z=np.ones(512,dtype=np.float32)/np.sqrt(np.float32(512))
        for i in range(20):msg=m.push(z,.9,i/8)
        self.assertEqual(msg,"Near resting reference")
        self.assertEqual(m.push(z,.9,4.),"Waiting for reference")
        self.assertFalse(m.history)
    def test_replay(self):
        m=Stream()
        p=[m.predict(np.load(store/(sha+".npy"))) for sha,y,s in plan() if s=="test"]
        self.assertEqual(len(p),10)
        self.assertEqual(sum(x>=m.cut for x in p),1)
        self.assertEqual(sum(x<=1-m.cut for x in p),3)
        with self.assertRaises(ValueError):m.predict(np.full((16,3),np.nan))
    def test_split(self):
        a=plan()
        self.assertEqual(len({v[0] for v in a}),37)
        self.assertEqual([sum(v[2]==s for v in a) for s in ("train","val","test")],[19,8,10])
