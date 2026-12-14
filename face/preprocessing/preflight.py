"""Local ZIP inspection only. Does not extract any files."""
import os,hashlib,argparse,zipfile,stat,json,shutil
from pathlib import Path,PureWindowsPath

def inspect(path,expected,limit):
    with path.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    if digest!=expected.lower(): raise ValueError("digest mismatch")
    seen=set()
    expanded=0
    with zipfile.ZipFile(path) as z:
        for entry in z.infolist():
            name=PureWindowsPath(entry.filename)
            if (not name.parts or name.anchor or ".." in name.parts or ":" in entry.filename
                or any(part.rstrip(" .")!=part or os.path.isreserved(part) for part in name.parts)
                or name in seen or stat.S_ISLNK(entry.external_attr>>16) or entry.flag_bits&1):
                raise ValueError("unsafe, duplicate or encrypted member")
            seen.add(name)
            expanded+=entry.file_size
            if expanded>limit: raise ValueError("expanded budget exceeded")
        if expanded>shutil.disk_usage(path.parent).free: raise ValueError("insufficient storage")
        if z.testzip() is not None: raise ValueError("CRC failure")
    return dict(sha256=digest,entries=len(seen),compressed=path.stat().st_size,expanded=expanded)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("archive",type=Path)
    p.add_argument("sha256")
    p.add_argument("max_expanded_bytes",type=int)
    args=p.parse_args()
    print(json.dumps(inspect(args.archive,args.sha256,args.max_expanded_bytes)))
