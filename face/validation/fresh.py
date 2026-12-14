"""One-shot still-image evaluation. Temporal claims excluded."""
from .sequence_data import *
def main():
    reportfile=out/"fresh.json"
    if reportfile.exists():raise ValueError("Already evaluated")
    entries=json.loads(Path("cache/dpd/extra.json").read_text())
    old=json.loads(Path("cache/dpd/pairs/selection.json").read_text())
    def key(r):return Path(r["name"]).stem.lower().split("_")[2]
    assert len({key(x) for x,_,_ in entries})==len(entries)==102
    assert not {key(x) for x,_,_ in entries}&{key(x) for x,_ in old}
    assert all(key(x)==key(y) for x,y,_ in entries)
    net=encoder().cuda()
    d=detector()
    score=load_change()
    count=Counter()
    for x,y,target in entries:
        vectors=[]
        for f in [x,y]:
            b=(store/f["sha"]).read_bytes()
            assert hashlib.sha256(b).hexdigest()==f["sha"]
            result=encode(cv2.imdecode(np.frombuffer(b,np.uint8),1),net,d)
            if result is not None:vectors.append(result[0])
        if len(vectors)!=2:answer="excluded"
        else:
            a,z=vectors
            p=score(a,z)
            answer="resting" if 1-float(a@z)<=.025 else "alert" if p>=.65 else "other" if p<=.35 else "unclear"
        count[f"{target}/{answer}"]+=1
    reportfile.write_text(json.dumps(count,indent=2))
    print(count)
if __name__=="__main__":main()
