"""Offline manifest builder for reviewed parallel subject/clip folders with per-frame PSPI files."""
import argparse,csv,re
from pathlib import Path

def build(images,labels,splitfile,out):
    ids={}
    with splitfile.open(encoding="utf-8-sig",newline="") as f:
        for r in csv.DictReader(f):
            key=r["folder"]
            if not key or key in ids or not r["subject"] or r["split"] not in {"train","val","test"}:
                raise ValueError("invalid split mapping")
            ids[key]=(r["subject"],r["split"])
    if len({v[0] for v in ids.values()})!=len(ids) or {v[1] for v in ids.values()}!={"train","val","test"}:
        raise ValueError("expected distinct pseudonyms and three groups")
    def index(root,extensions):
        result={}
        for path in root.rglob("*"):
            if path.suffix.lower() not in extensions or not path.is_file(): continue
            rel=path.resolve().relative_to(root.resolve())
            if len(rel.parts)!=3: raise ValueError("require subject/clip/frame")
            match=re.search(r"(\d+)(?:_facs|_pspi)?$",path.stem,re.I)
            if not match: raise ValueError("unknown frame name")
            key=(*rel.parts[:2],int(match[1]))
            if key in result: raise ValueError("duplicate frame ID")
            result[key]=path
        return result
    frames=index(images,{".png",".jpg",".jpeg"})
    scores=index(labels,{".txt"})
    if frames.keys()!=scores.keys() or {key[0] for key in frames}!=set(ids):
        raise ValueError("unmatched frame, annotation or subject")
    rows=[]
    clips={}
    for key,path in sorted(frames.items()):
        folder,clip,n=key
        value=float(scores[key].read_text().strip())
        if not 0<=value<=16: raise ValueError("invalid PSPI")
        subject,split=ids[folder]
        rows.append([subject,clips.setdefault((folder,clip),len(clips)),n,path.resolve().relative_to(out.parent.resolve()),value,"human_pspi",split])
    with out.open("x",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow("subject clip frame image target reference split".split())
        w.writerows(rows)
    print(len(rows),"paired frames",len(ids),"subjects",len(clips),"clips")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("images","labels","splitfile","out"): p.add_argument(field,type=Path)
    p.add_argument("--authorized-reviewed",action="store_true",required=True)
    args=p.parse_args()
    if any(x.resolve().is_relative_to(Path(__file__).resolve().parents[2]) for x in (args.images,args.labels,args.splitfile,args.out)):
        p.error("private storage required")
    build(args.images,args.labels,args.splitfile,args.out)
