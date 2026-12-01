"""Restricted subprocess: the GPU backend is only injectable in tests."""
import os,sys,json,encodings.cp437,time,resource,random,hashlib
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader,Dataset,get_worker_info
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'experiments/ROUND-043'),str(ROOT/'vendor/UniSparse'),str(ROOT/'experiments/ROUND-014'),str(ROOT/'experiments/ROUND-035'),str(ROOT/'experiments/ROUND-037'),str(ROOT/'experiments/ROUND-038')]
from isolated_data import TrainDataset
from model_loader import FILES
from policy import restrict,denied_paths
import workload

class Probe(Dataset):
 def __init__(self,ds):self.ds=ds
 def __len__(self):return len(self.ds)
 def __getitem__(self,i):
  x,y,sid=self.ds[i];w=get_worker_info();return x,y,sid,w.id,os.getpid(),json.dumps(denied_paths())
def write(path,value):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(value,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def run(output_dir,run_id,backend,authorization_validated=False):
 if backend is workload.run and authorization_validated is not True:raise PermissionError('supervisor preflight authorization required before data access')
 # Caller is a new exec-launched subprocess with close_fds=True. No data loaded yet.
 from policy import PROTECTED
 def check_process_boundary():
  tids=os.listdir('/proc/self/task')
  if len(tids)!=1:raise RuntimeError('cannot confine existing sibling threads: '+str(tids))
  protected={str(p.resolve()) for p in PROTECTED};found=[]
  for fd in os.listdir('/proc/self/fd'):
   try:target=os.readlink('/proc/self/fd/'+fd).removesuffix(' (deleted)')
   except FileNotFoundError:continue
   if target in protected:found.append({'fd':fd,'path':target})
  if found:raise PermissionError('protected data fd inherited: '+str(found))
  return {'threads':len(tids),'protected_open_descriptors':found}
 process_before=check_process_boundary()
 expected_train_ids=json.loads((ROOT/'experiments/EXP-004/splits/indices.json').read_text())['train'];assert len(expected_train_ids)==45000 and len(set(expected_train_ids))==45000
 start=time.monotonic();b=resource.getrusage(resource.RUSAGE_SELF);kids=resource.getrusage(resource.RUSAGE_CHILDREN);output=Path(output_dir).resolve();base=(ROOT/'experiments/EXP-035/runs'/run_id).resolve()
 if output!=base or (ROOT/'experiments/EXP-035/runs').resolve() not in output.parents or not output.is_dir():raise ValueError('unsafe output root')
 temp=Path(os.environ['TMPDIR']).resolve(strict=True)
 contract_path=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_contract.json';contract=json.loads(contract_path.read_text());history=json.loads((ROOT/contract['diagnostic_raw_manifest']).read_text());files=[ROOT/p for p,h in FILES.values()]+[ROOT/'experiments/EXP-035/A1_selection_manifest.json',ROOT/'experiments/EXP-026/selected_neurons.json',contract_path]+[ROOT/contract[k] for k in ['parent_contract','failed_preflight_ledger','diagnostic_ledger','diagnostic_raw_manifest']]+[ROOT/p for p in history['files']];dirs=[Path(p) for p in ['/opt/conda','/usr','/lib','/lib64','/dev','/proc','/etc','/sys','/home/heiyuming/.local/lib/python3.11/site-packages',str(ROOT/'.local/round014-venv/lib/python3.11/site-packages')] if Path(p).exists()]+[temp,output,ROOT/'vendor/UniSparse',ROOT/'experiments/ROUND-014',ROOT/'experiments/ROUND-022',ROOT/'experiments/ROUND-035',ROOT/'experiments/ROUND-036',ROOT/'experiments/ROUND-037',ROOT/'experiments/ROUND-038',ROOT/'experiments/ROUND-043']
 policy=restrict(files,dirs);process_after=check_process_boundary();denials=denied_paths();train=TrainDataset();assert train.ids.tolist()==expected_train_ids;dl=DataLoader(Probe(train),batch_size=4,shuffle=False,num_workers=4,timeout=40,generator=torch.Generator().manual_seed(99912451));workers={}
 for x,y,ids,wids,pids,denied in dl:
  for j in range(len(ids)):
   v=workers.setdefault(str(int(wids[j])),{'pid':int(pids[j]),'ids':[],'denials':json.loads(denied[j]),'shape':list(x[j].shape)});v['ids'].append(int(ids[j]))
  if len(workers)==4:break
 del dl
 assert len(workers)==4 and all(len(v['denials'])==8 and all(x['errno']==13 for x in v['denials']) for v in workers.values()) and all(x['errno']==13 for x in denials)
 state={'policy':policy,'process_before':process_before,'process_after':process_after,'main_denials':denials,'workers':workers,'samples':sum(len(v['ids']) for v in workers.values())};write(output/'worker_isolation.json',state)
 records=[]
 def emit(name,observed):
  records.append({'name':name,'status':'PASSED','exit_code':0,'actual':observed});write(output/('check-%02d.json'%len(records)),records[-1])
 emit('train_ids_order_and_worker_isolation',{'first_ids':train.ids[:16].tolist(),'all_train_ids_match_fixed_order':True,'process_before':process_before,'process_after':process_after,'main_denials':denials,'workers':workers})
 result=backend(train,run_id,lambda:None,emit)
 a=resource.getrusage(resource.RUSAGE_SELF);c=resource.getrusage(resource.RUSAGE_CHILDREN)
 write(output/'worker_result.json',{'backend':backend.__name__,'records':records,'result':result,'wall_seconds':time.monotonic()-start,'self_cpu_seconds':a.ru_utime+a.ru_stime-b.ru_utime-b.ru_stime,'children_cpu_seconds':c.ru_utime+c.ru_stime-kids.ru_utime-kids.ru_stime})
 if backend is workload.run:
  contract=json.loads((ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_contract.json').read_text());required=set(contract['checks']);passed={r['name'] for r in records if r['status']=='PASSED' and r['exit_code']==0}
  if not required.issubset(passed):raise RuntimeError('preflight checks incomplete: '+str(sorted(required-passed)))
  auth=json.loads((output/'preflight_authorization.json').read_text())
  if auth.get('authorization')!='interactive exact challenge' or auth.get('scope')!='GPU object preflight only; no formal training or validation':raise PermissionError('real preflight authorization record required')
  write(output/'provisional_preflight_evidence.json',{'experiment':'EXP-035','source':'real_GPU_object_preflight','required_checks':sorted(required),'actual_checks':records,'preflight_authorization':auth,'fixed_models':{g:h for g,(p,h) in FILES.items()},'training_data_sha256':contract['train_data_sha256'],'formal_training_authorized':False,'independent_review':'PENDING','remote_sync':'PENDING','supervisor_exit_verification':'REQUIRED','valid_training_admission':False})
 return records
if __name__=='__main__':
 # No environment-variable switch permits substituting the real GPU workload.
 if len(sys.argv)!=3:raise SystemExit('usage: worker.py OUTPUT_DIR RUN_ID')
 try:
  fd=int(os.environ.pop('ROUND038_CONTROL_FD'));token=os.read(fd,33);os.close(fd);auth=json.loads((Path(sys.argv[1])/'preflight_authorization.json').read_text())
  if len(token)!=32 or hashlib.sha256(token).hexdigest()!=auth.get('control_token_sha256') or auth.get('authorization')!='interactive exact challenge' or auth.get('scope')!='GPU object preflight only; no formal training or validation':raise PermissionError('invalid supervisor authorization channel')
 except (KeyError,ValueError,OSError) as e:raise SystemExit('supervisor authorization channel required') from e
 run(sys.argv[1],sys.argv[2],workload.run,authorization_validated=True)
