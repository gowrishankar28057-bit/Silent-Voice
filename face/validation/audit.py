import hashlib,json,zipfile,sys
from pathlib import Path
def digest(b):return hashlib.sha256(b).hexdigest()
files=json.loads(Path("LEGACY_SHA256.json").read_text())
assert set(files)=={p.as_posix() for p in Path("legacy_arpt").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
for p,h in files.items():
 assert digest(Path(p).read_bytes())==h,p
print(len(files),"legacy hashes PASS")
if len(sys.argv)>1:
 src=Path(sys.argv[1])
 with zipfile.ZipFile(src.with_suffix(".zip")) as z:
  for n in z.namelist():
   if n.endswith("/"):continue
   p=Path(n).relative_to(src.name)
   assert z.read(n)==(src/p).read_bytes()==p.read_bytes(),n
  print(len(z.namelist()),"ZIP entries checked")
