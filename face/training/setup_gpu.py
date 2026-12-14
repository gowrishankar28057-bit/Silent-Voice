"""Run only after approval of the 2.599 GB wheel download."""
import argparse,hashlib,json,shutil,subprocess,sys,urllib.request,venv
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--approved",action="store_true",required=True)
parser.parse_args()
root=Path.cwd()
env=root/".venv-gpu"
cache=root/"cache"/"cu126"
cache.mkdir(exist_ok=True,parents=True)
if shutil.disk_usage(root).free<10**10: raise RuntimeError("Need 10 GB free")
plans=json.loads((Path(__file__).resolve().parents[1]/"validation/gpu_plan.json").read_text())
assert sum(int(p["bytes"]) for p in plans)==2598693344
paths=[]
for p in plans:
    url=p["url"]
    assert url.startswith("https://download-r2.pytorch.org/whl/cu126/")
    path=cache/url.split("/")[-1].replace("%2B","+")
    paths.append(str(path))
    size=int(p["bytes"])
    have=path.stat().st_size if path.exists() else 0
    if have<size:
        request=urllib.request.Request(url,headers={"Range":f"bytes={have}-"})
        with urllib.request.urlopen(request,timeout=90) as response:
            if have and response.status!=206: raise RuntimeError("Resume unavailable")
            if int(response.headers["Content-Length"])!=size-have: raise RuntimeError("size mismatch")
            with path.open("ab") as target: shutil.copyfileobj(response,target,1024*1024)
    with path.open("rb") as stream:
        if hashlib.file_digest(stream,"sha256").hexdigest()!=p["sha256"]: raise ValueError("wheel hash mismatch")
    print(path.name,"verified",flush=True)
if not env.exists(): venv.create(env,with_pip=True)
python=env/"Scripts/python.exe"
subprocess.run([python,"-m","pip","install","--no-index","--no-deps","--no-cache-dir","--no-compile",*paths],check=True)
# Share project-local non-Torch packages without modifying the original venv.
site=env/"Lib/site-packages"
(site/"cpu_dependencies.pth").write_text(str(root/".venv/Lib/site-packages")+"\n")
subprocess.run([python,"-m","pip","check"],check=True)
subprocess.run([python,"-B","-c","import torch,torchvision;print(torch.__version__,torchvision.__version__,torch.cuda.get_device_name());assert torch.cuda.is_available();print(torch.ones(1,device='cuda'))"],check=True)
