"""Exclusive run directory and scoped output helpers."""
import os,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=(ROOT/'experiments/EXP-033').resolve()
def path(name):
 rel=Path(name)
 if rel.is_absolute() or '..' in rel.parts:raise ValueError('unsafe path')
 p=(BASE/rel).resolve()
 if BASE not in p.parents:raise ValueError('output escapes experiment directory')
 return p
def dump(name,value):
 p=path(name);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp');q.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(q,p)
def write(name,rows):
 if not rows:return
 p=path(name);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.tmp')
 with q.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
 os.replace(q,p)
def atomic_torch(p,value):
 import torch
 p=path(Path(p).relative_to(BASE));p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():raise FileExistsError(p)
 q=p.with_suffix(p.suffix+'.tmp');torch.save(value,q);os.replace(q,p)
