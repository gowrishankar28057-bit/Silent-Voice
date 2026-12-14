from face.unbc import build
import tempfile,unittest
from pathlib import Path
class Pairing(unittest.TestCase):
    def test_pair(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            m=root/"split.csv"
            m.write_text("folder,subject,split\na,1,train\nb,2,val\nc,3,test\n")
            for name in "abc":
                for directory,file in [("images","f0001.png"),("labels","f0001_facs.txt")]:
                    d=root/directory/name/"clip"
                    d.mkdir(parents=True)
                    (d/file).write_text("2")
            build(root/"images",root/"labels",m,root/"manifest.csv")
            self.assertEqual(len((root/"manifest.csv").read_text().splitlines()),4)
            (d/"f0002.txt").write_text("1")
            with self.assertRaises(ValueError): build(root/"images",root/"labels",m,root/"fail.csv")
