"""Approved pilot only, pinned public synthetic files."""
import json,hashlib,random,ast,urllib.request as u,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
root=Path('cache/syn')
rev='e32588c3590c1d82678b802167ecdfcc0dd7974d'
url='https://huggingface.co/datasets/TaatiTeam/SynPAIN/resolve/'+rev+'/'
folds={v:i//2+1 for i,line in enumerate((root/'SynPain_folds.txt').read_text().splitlines()) if line.startswith('[') for v in ast.literal_eval(line)}
print(len(folds),max(folds.values()))
rng=random.Random(761)
items=json.loads(Path('reports/synpain_index.json').read_text())
rows=[]
for f in sorted(set(folds.values())):
 for c in [0,1]:
    eligible=[x for x in items if folds.get(Path(x['path']).name[:10])==f and int('_Pain_' in x['path'])==c]
    for x in rng.sample(eligible,200//max(folds.values())):
        rows.append(dict(path=x['path'],size=x['size'],sha=x['lfs']['oid'],fold=f,y=c))
assert len(rows)==400 and len({r['sha'] for r in rows})==400
total=sum(x['size'] for x in rows)+78179
print(total,flush=True)
assert total<650000000
Path('reports/syn_selection.json').write_text(json.dumps(rows,indent=1))
def fetch(r):
    p=root/Path(r['path']).name
    if not p.exists():
        for retry in range(4):
            try:
                with u.urlopen(url+r['path'],timeout=45) as response:
                    data=response.read(r['size']+1)
                assert len(data)==r['size'] and hashlib.sha256(data).hexdigest()==r['sha']
                p.write_bytes(data)
                break
            except Exception:
                time.sleep(2**retry)
    return p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha']
with ThreadPoolExecutor(8) as pool:
    verified=sum(pool.map(fetch,rows))
print('verified',verified)
assert verified==400
