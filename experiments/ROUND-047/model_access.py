"""Fixed seven models, with no model execution during identity verification."""
import json,hashlib,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'experiments/ROUND-037'),str(ROOT/'experiments/ROUND-022'),str(ROOT/'vendor/UniSparse')]
from model_loader import load,FILES
BASE=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-007';MODELS=BASE/'fixed_models.json';CONTRACT=BASE/'endpoint_evaluation_contract.json'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def verify_files():
 c=json.loads(CONTRACT.read_text());m=json.loads(MODELS.read_text())
 if sha(MODELS)!=c['fixed_models_sha256'] or len(m)!=7:raise PermissionError('fixed model manifest mismatch')
 for name,v in m.items():
  if sha(v['path'])!=v['sha256']:raise PermissionError('model mismatch '+name)
  if 'recovery' in v and sha(v['recovery']['path'])!=v['recovery']['sha256']:raise PermissionError('recovery mismatch '+name)
 return m

def load_group(name,manifest,recovery=False):
 item=manifest[name]
 if name in FILES:
  if recovery:raise ValueError('parent has no recovery')
  model,identity=load(name)
 else:
  base=item['parent'];model,identity=load(base);path=item['recovery']['path'] if recovery else item['path'];expected=item['recovery']['sha256'] if recovery else item['sha256']
  if sha(path)!=expected:raise PermissionError('endpoint hash mismatch '+name)
  ck=torch.load(path,map_location='cpu',weights_only=False)
  if ck['group']!=name or ck['epoch']!=5 or ck['parent_sha256']!=FILES[base][1]:raise ValueError('endpoint identity mismatch')
  model.load_state_dict(ck['model']);model.eval();identity={'group':name,'path':path,'sha256':expected,'epoch':5}
 if sum(p.numel() for p in model.parameters())!=item['params'] or model.T!=4:raise ValueError('model parameter identity')
 if item['params']==19839844 and (model.fc1.out_channels,model.fc2.in_channels,model.fc2.out_channels)!=(1024,1024,100):raise ValueError('compact dimensions')
 return model,identity
