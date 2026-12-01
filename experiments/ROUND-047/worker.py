"""Separate authorized endpoint and validation confined worker."""
import os,sys,json,hashlib,encodings.cp437
from pathlib import Path
import torch
from torch.utils.data import Dataset,DataLoader,get_worker_info
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'experiments/ROUND-047'),str(ROOT/'vendor/UniSparse'),str(ROOT/'experiments/ROUND-014'),str(ROOT/'experiments/ROUND-035'),str(ROOT/'experiments/ROUND-036'),str(ROOT/'experiments/ROUND-037'),str(ROOT/'experiments/ROUND-040'),str(ROOT/'experiments/ROUND-043')]
from policy import restrict,denied,protected
from model_access import sha
class Probe(Dataset):
 def __init__(self,d,stage):self.d=d;self.stage=stage
 def __len__(self):return len(self.d)
 def __getitem__(self,i):
  item=self.d[i];w=get_worker_info();return item[2],w.id,os.getpid(),json.dumps(denied(self.stage))
def boundary(stage):
 tids=os.listdir('/proc/self/task');pro={str(p.resolve()) for p in protected(stage)};found=[]
 for fd in os.listdir('/proc/self/fd'):
  try:target=os.readlink('/proc/self/fd/'+fd).removesuffix(' (deleted)')
  except FileNotFoundError:continue
  if target in pro:found.append(fd)
 if len(tids)!=1 or found:raise PermissionError('unsafe threads or inherited protected fd')
 return {'threads':len(tids),'protected_fds':found}
def write(path,value):
 with Path(path).open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def run(out,rid,stage,backend,auth=None,synthetic_data=None,synthetic_sha=None):
 if stage not in ('endpoint','evaluate'):raise ValueError('stage')
 if backend.__name__=='run' and (not auth or auth.get('authorization')!='interactive exact challenge' or auth.get('scope')!='EXP-035 '+stage):raise PermissionError('actual authorization missing')
 out=Path(out).resolve();expected=(ROOT/'experiments/EXP-035/runs'/rid).resolve()
 if out!=expected or not out.is_dir():raise ValueError('output boundary')
 before=boundary(stage);base=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-007';models=json.loads((base/'fixed_models.json').read_text());contract=json.loads((base/'endpoint_evaluation_contract.json').read_text());data=Path(synthetic_data) if synthetic_data is not None else ROOT/('experiments/EXP-035/data/train.npz' if stage=='endpoint' else 'experiments/EXP-035/data/validation.npz')
 files=[data,ROOT/'experiments/EXP-004/splits/indices.json',ROOT/'experiments/EXP-035/A1_selection_manifest.json',ROOT/'experiments/EXP-026/selected_neurons.json',base/'fixed_models.json',base/'endpoint_evaluation_contract.json',ROOT/'experiments/EXP-035/runs/EXP-035-TRAIN-001/training_manifest.json']
 for v in models.values():
  files.append(Path(v['path']))
  if 'recovery' in v:files.append(Path(v['recovery']['path']))
 tmp=Path(os.environ['TMPDIR']).resolve(strict=True);dirs=[Path(p) for p in ['/opt/conda','/usr','/lib','/lib64','/dev','/proc','/etc','/sys','/home/heiyuming/.local/lib/python3.11/site-packages',str(ROOT/'.local/round014-venv/lib/python3.11/site-packages')] if Path(p).exists()]+[tmp,out,ROOT/'vendor/UniSparse']+[ROOT/'experiments'/d for d in ['ROUND-014','ROUND-022','ROUND-035','ROUND-036','ROUND-037','ROUND-040','ROUND-043','ROUND-047']]
 pol=restrict(stage,files,dirs);after=boundary(stage);main=denied(stage)
 # Validation bytes are first read only here, after real human authorization and confinement.
 expected_sha=(contract['evaluation']['validation_sha256_from_prior_manifest'] if stage=='evaluate' else 'adc25cc0aa6e14ade6e1900573f96fa8e28da0cf8d9475f3f17234b0290be69d') if synthetic_data is None else synthetic_sha
 if not expected_sha or sha(data)!=expected_sha:raise PermissionError('authorized stage dataset identity mismatch')
 if synthetic_data is None:
  ids=json.loads((ROOT/'experiments/EXP-004/splits/indices.json').read_text())['validation' if stage=='evaluate' else 'train']
  if stage=='endpoint':
   from isolated_data import TrainDataset
   dataset=TrainDataset()
  else:
   from evaluate import ValidationDataset
   dataset=ValidationDataset(data,ids)
 else:
  import numpy as np
  class Synthetic(Dataset):
   def __len__(self):return 4
   def __getitem__(self,i):return torch.zeros(1),0,i
  with np.load(data,allow_pickle=False) as f:assert f['marker'].tolist()==[47]
  dataset=Synthetic()
 dl=DataLoader(Probe(dataset,stage),batch_size=1,shuffle=False,num_workers=4,timeout=40);workers={}
 for sid,wid,pid,rows in dl:
  workers[str(int(wid[0]))]={'pid':int(pid[0]),'denials':json.loads(rows[0])}
  if len(workers)==4:break
 del dl
 if len(main)!=8 or len(workers)!=4 or any(x['errno']!=13 for x in main) or any(len(v['denials'])!=8 or any(z['errno']!=13 for z in v['denials']) for v in workers.values()):raise PermissionError('isolation failure')
 write(out/'worker_isolation.json',{'stage':stage,'policy':pol,'main_denials':main,'workers':workers,'before':before,'after':after});records=[]
 def emit(name,data):
  records.append({'name':name,'status':'PASSED','actual':data});write(out/('check-%02d.json'%len(records)),records[-1])
 if stage=='endpoint':emit('train_only_isolation',{'main_denials':main,'workers':workers})
 result=backend(dataset,out,emit);write(out/'worker_result.json',{'backend':backend.__name__,'records':records,'result':result,'synthetic':synthetic_data is not None});return records
if __name__=='__main__':
 if len(sys.argv)!=4:raise SystemExit('usage: worker OUTPUT RUN_ID STAGE')
 try:
  fd=int(os.environ.pop('ROUND047_CONTROL_FD'));token=os.read(fd,33);os.close(fd);auth=json.loads((Path(sys.argv[1])/'authorization.json').read_text());stage=sys.argv[3]
  if len(token)!=32 or hashlib.sha256(token).hexdigest()!=auth['control_token_sha256'] or auth['authorization']!='interactive exact challenge' or auth['scope']!='EXP-035 '+stage:raise PermissionError('invalid supervised channel')
 except (KeyError,ValueError,OSError) as e:raise SystemExit('supervisor authorization required') from e
 if stage=='endpoint':from endpoint import run as backend
 elif stage=='evaluate':from evaluate import run as backend
 else:raise SystemExit('invalid stage')
 try:run(sys.argv[1],sys.argv[2],stage,backend,auth)
 except BaseException as e:
  import traceback
  path=Path(sys.argv[1])/'failure.json'
  if not path.exists():write(path,{'error':repr(e),'traceback':traceback.format_exc(),'status':'FAILED','partial_checks_preserved':True})
  raise
