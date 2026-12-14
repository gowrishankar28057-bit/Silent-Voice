import unittest,tempfile,csv,time
from pathlib import Path
import torch,numpy as np
from face.models import Network,names,AU,synthetic
from face.offline import load
from face.nested import run,folds
from face import camera,image
from face.train import fit,compare

class Detector:
    def __init__(self,n): self.n=n
    def setInputSize(self,size): pass
    def detect(self,x): return 1,np.tile([0,0,120,120],(self.n,1))

class Tests(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name)
        self.rows=[[s,s,k,i,i/25,i,"human_pspi","video_estimate"]+[1]*12
                   for s,k in enumerate(["train","val","test"]) for i in range(17)]
    def read(self):
        path=self.root/"fixture.csv"
        with path.open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow("subject clip split frame timestamp_s target reference source".split()+AU+["q_"+k for k in AU])
            w.writerows(self.rows)
        return load(path,25)
    def test_causal(self):
        parts,c=self.read()
        self.assertEqual(parts["train"][2].tolist(),[15,16])
        self.assertEqual(c["warmup"],45)
        self.rows[15][-6:]=[0]*6
        parts,c=self.read()
        self.assertEqual(c["missing_last"],1)
        self.assertEqual(parts["train"][0][0,-2].sum(),0)
    def test_reject(self):
        for idx,value in [(0,1),(1,1),(2,"test"),(3,1),(4,-1),(5,17),(6,"VAS"),(7,"reference"),(8,"nan"),(13,2),(14,1.1)]:
            old=self.rows[0][idx]
            self.rows[0][idx]=value
            with self.assertRaises(ValueError): self.read()
            self.rows[0][idx]=old
    def test_gap(self):
        del self.rows[4]
        with self.assertRaises(ValueError): self.read()
    def test_mask(self):
        x=torch.rand(3,16,6)
        q=torch.ones_like(x)
        q[:,:,0]=0
        for k in names:
            m=Network(k).eval()
            self.assertTrue(torch.equal(m(x,q),m(x.masked_fill(q==0,5),q)),k)
            with self.assertRaises(ValueError): m(x[:,:12],q[:,:12])
    def test_detector(self):
        im=np.random.default_rng(9).integers(0,255,(160,160,3),dtype=np.uint8)
        for frame,n,delay,status in [(None,1,0,"invalid"),(im,0,0,"no face"),(im,2,0,"multiple faces"),
                                      (im,1,1,"stale"),(im*0,1,0,"lighting or blur"),(im*0+128,1,0,"lighting or blur")]:
            s,q,p=camera.assess(frame,Detector(n),time.monotonic()-delay,lambda _:1.)
            self.assertEqual(s,status)
            self.assertIsNone(p)
        self.assertIsNone(camera.assess(im,Detector(1),time.monotonic())[2])
        self.assertIsNone(camera.assess(im,Detector(1),time.monotonic(),lambda _:float("nan"))[2])
        with self.assertRaises(ValueError): camera.reviewed(Path("legacy_arpt/hybrid_results/gru_311.pt"))
    def test_image(self):
        net=camera.encoder()
        rng=np.random.default_rng(0)
        start=time.monotonic()
        z=torch.cat([camera.feature(net,rng.integers(0,256,(160,160,3),dtype=np.uint8)) for _ in range(12)])
        print("random crop frames/s",12/(time.monotonic()-start))
        self.assertEqual(z.shape,(12,512))
        self.assertFalse(z.requires_grad)
        data={k:(z[i:i+4],torch.arange(4).float(),torch.arange(i,i+4)) for k,i in zip(["train","val","test"],[0,4,8])}
        path=self.root/"image.pt"
        self.assertEqual(image.fit(data,path,11,2)["test"]["n"],4)
        with self.assertRaises(ValueError): camera.reviewed(path)
    def test_nested(self):
        d=synthetic(16,77)["train"]
        data=tuple(x[:24] for x in d.tensors)+(torch.arange(24)//3,)
        for a,b in folds(data[-1],4): self.assertFalse(set(data[-1][a].tolist())&set(data[-1][b].tolist()))
        result=run(data,self.root,77,2,2,1,(.001,.002))
        self.assertEqual(result["selected"]["full"]["subjects"],8)
    def test_resume(self):
        parts,_=self.read()
        for path,n in [("a",1),("a",2),("b",2)]:
            _,info=fit("gru",parts["train"],parts["val"],self.root/path,11,n,.002)
            if path=="a": hist=info["curve"]
        self.assertEqual(hist,info["curve"])

    def test_archive(self):
        import zipfile,hashlib
        from face.preflight import inspect
        path=self.root/"fixture.zip"
        for member in ("clip/frame.png","../frame.png","C:/file","CON"):
            with zipfile.ZipFile(path,"w") as z: z.writestr(member,b"xyz")
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            if member.startswith("clip"):
                self.assertEqual(inspect(path,digest,3)["expanded"],3)
                with self.assertRaises(ValueError): inspect(path,digest,2)
            else:
                with self.assertRaises(ValueError): inspect(path,digest,3)
    def test_dev_only(self):
        self.read()
        with self.assertRaises(ValueError): load(self.root/"fixture.csv",25,("train","val"))
