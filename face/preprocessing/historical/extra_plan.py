import zipfile,re
from xml.etree import ElementTree as E
z=zipfile.ZipFile('cache/dpd/codebook.xlsx')
strings=[''.join(t.itertext()) for t in E.fromstring(z.read('xl/sharedStrings.xml'))]
def rows(i):
 for _,r in E.iterparse(z.open(f'xl/worksheets/sheet{i}.xml')):
  if not r.tag.endswith('}row'):continue
  out={}
  for c in r.findall('{*}c'):
   v=c.findtext('{*}v')
   if v:out[re.sub('[0-9]','',c.get('r'))]=strings[int(v)] if c.get('t')=='s' else v
  yield out
  r.clear()
from pathlib import Path
from collections import Counter,defaultdict
import json,hashlib,random,time,urllib.request as u,concurrent.futures as cf
root=Path("cache/dpd")
assert hashlib.sha256((root/"codebook.xlsx").read_bytes()).hexdigest()=="2f75799c3eab4f1f783b603f846b881c2060acf2b2549ef300b3d112965df7df"
dest=root/"pairs"
dest.mkdir(exist_ok=True)
def index(k):
 a=json.loads((root/(k+".json")).read_text())
 d=defaultdict(list)
 for f in a:
  if Path(f['name']).suffix.lower() in ('.jpg','.png','.jpeg'):d[Path(f['name']).stem.lower()].append(f)
 return {k:v[0] for k,v in d.items() if len(v)==1}
n,e=index("Neutral"),index("Expression")
data=list(rows(1))[1:]
ids=Counter(r.get('A','').lower() for r in data)
bad={r.get('A','').lower().split('_')[2] for r in data if len(r.get('A','').split('_'))>=3 and (r.get("B")!="full" or r.get("BP")!=".")}
used={x['sha'] for pair in json.loads((dest/'selection.json').read_text()) for x in pair}
pairs={}
for r in data:
 key=r.get("A","").lower()
 m=re.fullmatch(r"(dpd_1_([a-z]{2}[0-9]+))_p[0-9][a-z]?",key)
 if not m or m[2] in bad or ids[key]!=1 or m[1] not in n or key not in e:continue
 if r["B"]!="full" or r["BP"]!="." or r["BO"]!="1" or r["BN"]=="1" or "." in (r["AU"],r["X"]):continue

 if n[m[1]]["sha"] in used:continue
 if not 1<=float(r["X"])<=2.5:continue
 score=float(r["AU"])
 if score>2.5 and score<3.5:continue
 if m[2] not in pairs or pairs[m[2]][0]<score:pairs[m[2]]=(score,n[m[1]],e[key])
a=list(pairs.values())
random.Random(449).shuffle(a)
chosen=[[x,y,int(score>=3.5)] for score,x,y in a]
print(len(chosen),sum(p[2] for p in chosen),sum(p[0]['size']+p[1]['size'] for p in chosen))
(root/'extra.json').write_text(json.dumps(chosen))
