"""Post-design regression check, not a fresh test."""
from .posed import *
from .live import Viewer
def main():
    v=Viewer(detector(),"cuda",guarded())
    stats=Counter()
    def score(frames,name):
        vec=[]
        for im in frames:
            patch,_,_=crop(resize(im),v.det)
            if patch is None:
                stats[name+"/ineligible"]+=1
                return
            z=feature(v.net,patch)[0].cpu().numpy()
            vec.append(z/np.linalg.norm(z))
        a,b=vec
        v.reset()
        v.limit=.025
        v.base=a
        for _ in range(5):answer=v.classify(b,max(0,float(1-a@b)))
        stats[name+"/"+answer]+=1
    for pair in json.loads((private/"selection.json").read_text())[67:]:
        score([cv2.imdecode(np.frombuffer((private/r["sha"]).read_bytes(),np.uint8),1) for r in pair],"posed")
    for r in json.loads(Path("reports/syn_selection.json").read_text()):
        if r["fold"]!=5:continue
        score(np.hsplit(cv2.imread(str(Path("cache/syn")/Path(r["path"]).name)),2),"synthetic"+str(r["y"]))
    (report/"post_design.json").write_text(json.dumps(stats,indent=2))
    print(stats)
if __name__=="__main__":main()
