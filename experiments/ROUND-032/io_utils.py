"""EXP-034 explicit output root, no writes to historic experiments."""
import json,os,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];E=(ROOT/'experiments/EXP-034').resolve(strict=True)
def path(name):
 q=Path(name)
 if q.is_absolute() or '..' in q.parts:raise ValueError('unsafe output path')
 p=(E/q).resolve()
 if E not in p.parents:raise ValueError('output path escape')
 return p
def dump(name,obj):
 p=path(name);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');os.replace(t,p)
def write(name,rows):
 if not rows:return
 p=path(name);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
 with t.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n');w.writeheader();w.writerows(rows)
 os.replace(t,p)
