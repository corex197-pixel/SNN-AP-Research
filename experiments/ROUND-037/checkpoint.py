"""Exclusive experiment-scoped recovery checkpoint IO."""
import os,hashlib,random
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[2];BASE=(ROOT/'experiments/EXP-035/runs').resolve()
def output_path(run_id,relative):
 if not run_id or not all(c.isalnum() or c in '-_' for c in run_id):raise ValueError('invalid run id')
 rel=Path(relative)
 if rel.is_absolute() or '..' in rel.parts:raise ValueError('unsafe output')
 base=(BASE/run_id).resolve();p=(base/rel).resolve()
 if base not in p.parents or BASE not in p.parents:raise ValueError('output escape')
 return p
def digest(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def atomic_save(run_id,relative,obj):
 p=output_path(run_id,relative);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():raise FileExistsError(p)
 temp=p.with_name(p.name+'.partial')
 try:
  with temp.open('xb') as f:torch.save(obj,f);f.flush();os.fsync(f.fileno())
  os.link(temp,p);os.unlink(temp)
 except BaseException:raise
 return {'path':str(p),'sha256':digest(p)}
def restore(path,expected,model,optimizer,scheduler,scaler,expected_group,expected_epoch):
 if digest(path)!=expected:raise ValueError('recovery checkpoint checksum mismatch')
 c=torch.load(path,map_location='cpu',weights_only=False)
 if c['group']!=expected_group or c['epoch']!=expected_epoch:raise ValueError('checkpoint identity mismatch')
 model.load_state_dict(c['model']);optimizer.load_state_dict(c['optimizer']);scheduler.load_state_dict(c['scheduler']);scaler.load_state_dict(c['scaler']);random.setstate(c['rng_python']);np.random.set_state(c['rng_numpy']);torch.set_rng_state(c['rng_torch'])
 if 'rng_cuda' in c:torch.cuda.set_rng_state_all(c['rng_cuda'])
 return c
