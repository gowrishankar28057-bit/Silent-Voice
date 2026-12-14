import unittest
from pathlib import Path
from face.personal import Profile,order,poses,np
from face.studio import Studio,cv2
from face.posed import resize
import time

class StudioTests(unittest.TestCase):
    def test_profile(self):
        p=Profile()
        vectors=np.eye(6,512,dtype=np.float32)
        for k in order:
            self.assertIsNone(p.add([vectors[k]]*12))
        self.assertTrue(p.ready)
        for k in range(6):
            for _ in range(6):title=p.classify(vectors[k])[0]
            self.assertEqual(title,poses[k][0])
        self.assertEqual(p.classify(np.zeros(512))[0],"Unclear")
    def test_reject_duplicate(self):
        p=Profile()
        x=np.eye(1,512)[0]
        p.add([x]*12)
        self.assertTrue(p.add([x]*12))
        self.assertFalse(p.ready)
    def test_mesh(self):
        s=Studio()
        self.addCleanup(s.mesh.model.close)
        f=resize(np.hsplit(cv2.imread(str(next(Path("cache/syn").glob("*.jpg")))),2)[0])
        for _ in range(3):s.step(f,time.monotonic())
        self.assertIsNotNone(s.box)
        s.click()
        s.due=0
        s.step(f,time.monotonic())
        self.assertEqual(len(s.collect),1)
        self.assertEqual(len(s.bars),5)
        self.assertGreater(len(s.points),460)
        self.assertTrue(s.render(f).any())
        s.step(np.zeros_like(f),time.monotonic())
        self.assertIsNone(s.points)
        self.assertEqual(s.state[0],"Insufficient input")
        self.assertFalse(s.collect)
