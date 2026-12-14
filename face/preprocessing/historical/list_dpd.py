import urllib.request as u,json,time,concurrent.futures as cf
from pathlib import Path
def get(url):
 rows=[]
 while url:
  for i in range(5):
   try:
    with u.urlopen(url,timeout=30) as r:d=json.load(r)
    break
   except Exception:
    if i==4: raise
    time.sleep(3*2**i)
  rows+=d['data']
  url=d['links']['next']
 return rows
def sub(f):return f['relationships']['files']['links']['related']['href']
def child(url,s):return next(sub(f) for f in get(url) if f['attributes']['name']==s)
url=child('https://api.osf.io/v2/nodes/2x8r5/files/osfstorage/','Stimuli')
for k in ('Neutral','Expression'):
 dest=Path('cache/dpd/'+k+'.json')
 if dest.exists():continue
 folders=get(child(child(url,k+' Images'),'Cropped and Standardized'))
 with cf.ThreadPoolExecutor(4) as pool:
  files=sum(pool.map(get,map(sub,folders)),[])
 rows=[dict(name=f['attributes']['name'],size=f['attributes']['size'],sha=f['attributes']['extra']['hashes']['sha256'],link=f['links']['download']) for f in files]
 print(k,len(rows),sum(x['size'] for x in rows),flush=True)
 dest.write_text(json.dumps(rows))
