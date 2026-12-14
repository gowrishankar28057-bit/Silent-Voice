import unittest,tempfile
from pathlib import Path
from face.train import compare,fit,torch,synthetic
from face.nested import run
from face import camera,image
import numpy as np

@unittest.skipUnless(torch.cuda.is_available(),"CUDA required")
class GPU(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out=Path(tmp.name)
        self.data={k:tuple(x[:24] for x in v.tensors)+(torch.arange(24)//3,) for k,v in synthetic(16,99).items()}
    def test_compare(self):
        compare(self.data,self.out,99,1,device="cuda",batch=64)
        self.assertTrue((self.out/"metrics.json").exists())
    def test_resume(self):
        for file,n in [("a",1),("a",2),("b",2)]:
            net,info=fit("hybrid",self.data["train"],self.data["val"],self.out/file,99,n,.002,"cuda",32)
            self.assertTrue(next(net.parameters()).is_cuda)
            if file=="a": hist=info["curve"]
        self.assertEqual(hist,info["curve"])
    def test_nested(self):
        result=run(self.data["train"],self.out,99,2,2,1,(.001,),"cuda",128)
        self.assertEqual(result["selected"]["full"]["subjects"],8)
    def test_image(self):
        net=camera.encoder().cuda()
        z=camera.feature(net,np.zeros((120,120,3),np.uint8))
        self.assertTrue(z.is_cuda)
        data={k:(torch.randn(24,512),y,g) for k,(_,_,y,g) in self.data.items()}
        result=image.fit(data,self.out/"head.pt",99,2,"cuda",256)
        self.assertEqual(result["test"]["n"],24)
        with self.assertRaises(ValueError): camera.reviewed(self.out/"head.pt")
