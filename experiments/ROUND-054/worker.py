"""Actual isolated EXP-036 worker; direct execution requires supervised token."""
import os,sys,json,hashlib,encodings.cp437
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments'/x) for x in ['ROUND-054','ROUND-053','ROUND-047','ROUND-043','ROUND-040','ROUND-037','ROUND-036','ROUND-035','ROUND-014']]+[str(R/'vendor/UniSparse')]
import torch
from torch.utils.data import Dataset,DataLoader,get_worker_info
from policy import restrict,denied,protected
from model_loader import sha
def write(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def boundary():
 tids=os.listdir('/proc/self/task');pro={str(p.resolve()) for p in protected('endpoint')};bad=[]
 for fd in os.listdir('/proc/self/fd'):
  try:target=os.readlink('/proc/self/fd/'+fd).removesuffix(' (deleted)')
  except FileNotFoundError:continue
  if target in pro:bad.append(fd)
 if len(tids)!=1 or bad:raise PermissionError('unsafe threads or protected inherited descriptors')
 return {'threads':len(tids),'protected_fds':bad}
class Probe(Dataset):
 def __init__(self,d):self.d=d
 def __len__(self):return len(self.d)
 def __getitem__(self,i):
  w=get_worker_info();return w.id,os.getpid(),json.dumps(denied('endpoint'))
def run(out,rid,stage,backend,synthetic_data=None,synthetic_sha=None):
 if stage not in ['objects','screen']:raise ValueError('invalid stage')
 out=Path(out).resolve()
 if out!=(R/'experiments/EXP-036/runs'/rid).resolve() or not out.is_dir():raise ValueError('output path')
 a=json.loads((out/'authorization.json').read_text());fixed_models=json.loads((R/'experiments/EXP-036/fixed_parent_models.json').read_text());models=fixed_models['models'];plan=json.loads((R/'experiments/EXP-036/data_id_plan.json').read_text());c1=json.loads((R/'experiments/EXP-036/C1_manifest.json').read_text());data=Path(synthetic_data) if synthetic_data else R/'experiments/EXP-035/data/train.npz';files=[data,R/'experiments/EXP-004/splits/indices.json',R/'experiments/EXP-035/A1_selection_manifest.json',R/'experiments/EXP-026/selected_neurons.json',R/'experiments/EXP-036/models/C1.pth',R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-007/fixed_models.json']+[Path(v['path']) for v in models.values()]
 if stage=='screen':files.append(Path(a['C2_path']))
 tmp=Path(os.environ['TMPDIR']).resolve(strict=True);dirs=[Path(x) for x in ['/opt/conda','/usr','/lib','/lib64','/dev','/proc','/etc','/sys','/home/heiyuming/.local/lib/python3.11/site-packages',str(R/'.local/round014-venv/lib/python3.11/site-packages')] if Path(x).exists()]+[tmp,out,R/'vendor/UniSparse']+[R/'experiments'/x for x in ['ROUND-014','ROUND-022','ROUND-035','ROUND-036','ROUND-037','ROUND-040','ROUND-043','ROUND-047','ROUND-053','ROUND-054']]
 before=boundary();pol=restrict('endpoint',files,dirs);after=boundary();main=denied('endpoint');expected=synthetic_sha if synthetic_data else plan['train_data_sha256']
 if sha(data)!=expected:raise PermissionError('train data identity mismatch')
 if synthetic_data:
  class Synthetic(Dataset):
   def __len__(self):return 4
   def __getitem__(self,i):return torch.tensor([i]),0,i
  dataset=Synthetic()
 else:
  from isolated_data import TrainDataset
  from deterministic_data import EvalTrain
  train=TrainDataset();train_ids=json.loads((R/'experiments/EXP-004/splits/indices.json').read_text())['train']
  if train.ids.tolist()!=train_ids or len(set(train_ids))!=45000:raise ValueError('train IDs mismatch')
  dataset=EvalTrain(train)
 probe=DataLoader(Probe(dataset),batch_size=1,shuffle=False,num_workers=4,timeout=40);workers={}
 for wid,pid,rows in probe:
  workers[str(int(wid[0]))]={'pid':int(pid[0]),'denials':json.loads(rows[0])}
  if len(workers)==4:break
 del probe
 if len(main)!=8 or len(workers)!=4 or any(x['errno']!=13 for x in main) or any(len(v['denials'])!=8 or any(z['errno']!=13 for z in v['denials']) for v in workers.values()):raise PermissionError('data isolation failed')
 write(out/'worker_isolation.json',{'stage':stage,'before':before,'after':after,'policy':pol,'main_denials':main,'workers':workers});records=[]
 def emit(name,actual):
  row={'name':name,'status':'PASSED','actual':actual};records.append(row);write(out/('check-%02d.json'%len(records)),row)
 if stage=='objects':emit('data_isolation',{'main_denials':main,'workers':workers})
 if not synthetic_data:
  torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
  if torch.is_autocast_enabled() or torch.cuda.device_count()!=1 or '4090' not in torch.cuda.get_device_name():raise RuntimeError('strict FP32 and one RTX4090 required')
 from fixed_identity import check
 historic=check(fixed_models)
 refs={'fixed_models':historic,**models,'C1_path':str(R/'experiments/EXP-036/models/C1.pth'),'C1_sha256':c1['candidate_sha256'],'C1_deleted':c1['deleted_sorted']}
 if stage=='screen':refs.update(C2_path=a['C2_path'],C2_sha256=a['C2_sha256'],C2_deleted=a['C2_deleted'])
 from models.submodules.layers import SparseConv2d,SparseBN
 old_conv,old_bn=SparseConv2d.penalize,SparseBN.penalize;manual={'attempted':0}
 def forbidden(*args,**kwargs):manual['attempted']+=1;raise RuntimeError('manual sparse updates forbidden')
 SparseConv2d.penalize=forbidden;SparseBN.penalize=forbidden
 try:result=backend(dataset,plan,out,refs,lambda:None,emit) if stage=='objects' else backend(dataset,plan,out,refs,lambda:None)
 finally:SparseConv2d.penalize=old_conv;SparseBN.penalize=old_bn
 write(out/'runtime_settings.json',{'autocast':torch.is_autocast_enabled(),'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_benchmark':torch.backends.cudnn.benchmark,'manual_sparse_update_attempts':manual['attempted'],'manual_sparse_updates_forbidden':True,'synthetic':bool(synthetic_data)})
 write(out/'worker_result.json',{'backend':backend.__name__,'synthetic':bool(synthetic_data),'records':records,'result':result})
if __name__=='__main__':
 if len(sys.argv)!=4:raise SystemExit('usage: worker OUTPUT RUN_ID STAGE')
 try:
  fd=int(os.environ.pop('ROUND054_CONTROL_FD'));token=os.read(fd,33);os.close(fd);a=json.loads((Path(sys.argv[1])/'authorization.json').read_text());stage=sys.argv[3]
  if len(token)!=32 or hashlib.sha256(token).hexdigest()!=a['control_token_sha256'] or a['authorization']!='interactive exact challenge' or a['scope']!='EXP-036 '+stage:raise PermissionError('invalid supervisor channel')
 except (KeyError,ValueError,OSError) as e:raise SystemExit('supervisor authorization required') from e
 if stage=='objects':from object_workload import run as backend
 elif stage=='screen':from screen_workload import run as backend
 else:raise SystemExit('invalid stage')
 try:run(sys.argv[1],sys.argv[2],stage,backend)
 except BaseException as e:
  import traceback
  path=Path(sys.argv[1])/'failure.json'
  if not path.exists():write(path,{'status':'FAILED','error':repr(e),'traceback':traceback.format_exc()})
  raise
