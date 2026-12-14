"""Frozen model checks. Only aggregate results written."""
from .posed import *
from .live import Viewer
def main():
    view=Viewer(detector(),"cuda",load())
    feature(view.net,np.zeros((160,160,3),np.uint8))
    groups=json.loads((private/"selection.json").read_text())
    stats=Counter()
    for pair in groups[67:]:
        for label,entry in enumerate(pair):
            view.reset()
            image=resize(cv2.imdecode(np.frombuffer((private/entry["sha"]).read_bytes(),np.uint8),1))
            for _ in range(5):
                result=view.update(image,time.monotonic())
            title=view.display(result[0],result[2])[0]
            stats[f"{label}/{title}"]+=1
    extra=Counter()
    for r in json.loads(Path("reports/syn_selection.json").read_text()):
        if r["fold"]!=5:continue
        p=Path("cache/syn")/Path(r["path"]).name
        view.reset()
        frame=resize(np.hsplit(cv2.imread(str(p)),2)[1])
        for _ in range(5):result=view.update(frame,time.monotonic())
        extra[str(r["y"])+"/"+view.display(result[0],result[2])[0]]+=1
    print(stats,extra)
    (report/"replay.json").write_text(json.dumps(dict(still=stats,synthetic_stress=extra),indent=2))
if __name__=="__main__":main()
