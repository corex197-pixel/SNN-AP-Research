"""Explicit output root with historical-directory and symlink protection."""
from pathlib import Path
import os
PROJECT=Path(__file__).resolve().parents[2]
PROTECTED=[(PROJECT/'experiments'/x).resolve() for x in ('EXP-029','EXP-030')]
def within(path,base): return path==base or base in path.parents
def checked_output(root, relative):
    root=Path(root).resolve(strict=True); rel=Path(relative)
    if rel.is_absolute() or not rel.parts or any(p in ('..','.') for p in rel.parts): raise ValueError('relative output path required; traversal rejected')
    if any(within(root,p) for p in PROTECTED): raise ValueError('protected historical output directory')
    result=(root/rel).resolve(strict=False)
    if not within(result,root) or any(within(result,p) for p in PROTECTED):raise ValueError('outside output root or inside protected directory')
    return result

def write_bytes(root,relative,data):
    path=checked_output(root,relative);path.parent.mkdir(parents=True,exist_ok=True)
    # Exclusive create avoids overwriting existing results, and does not follow final symlinks.
    checked_output(root,relative)
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    with os.fdopen(fd,'wb') as f:f.write(data)
    return path
