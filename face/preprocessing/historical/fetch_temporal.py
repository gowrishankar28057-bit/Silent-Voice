import json,hashlib,time,urllib.request as u,concurrent.futures as cf
from pathlib import Path
root=Path("cache/temporal")
root.mkdir(exist_ok=True)
videos=json.loads(Path('reports/video_index.json').read_text())
old={Path(x['path']).stem[:10] for x in json.loads(Path("reports/syn_selection.json").read_text())}
items=[dict(sha=v["lfs"]["oid"],size=v["size"],link="https://huggingface.co/datasets/TaatiTeam/SynPAIN/resolve/e32588c3590c1d82678b802167ecdfcc0dd7974d/"+v["path"],video=True) for v in videos if Path(v['path']).stem[:10] not in old]
print(len(items),flush=True)
items.extend(f for pair in json.loads(Path("cache/dpd/extra.json").read_text()) for f in pair[:2])
assert len(items)==241 and len(set(f["sha"] for f in items))==241
print(sum(f['size'] for f in items),flush=True)
assert sum(f['size'] for f in items)<=310610000
def fetch(f):
 path=root/(f["sha"]+(".mp4" if f.get("video") else ""))
 if path.exists():return hashlib.sha256(path.read_bytes()).hexdigest()==f["sha"]
 assert f['link'].startswith(('https://osf.io/download/','https://huggingface.co/datasets/TaatiTeam/'))
 for i in range(4):
  try:
   with u.urlopen(f["link"],timeout=45) as response: b=response.read(f["size"]+1)
   if len(b)!=f["size"] or hashlib.sha256(b).hexdigest()!=f["sha"]:return False
   path.write_bytes(b)
   return True
  except Exception:time.sleep(3*2**i)
 return False
with cf.ThreadPoolExecutor(6) as pool:
 print("verified",sum(pool.map(fetch,items)),flush=True)
