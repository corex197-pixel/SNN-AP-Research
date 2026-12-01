"""Confined diagnosis child. Real backend requires supervisor's one-shot channel."""
import os,sys,json,encodings.cp437,time,hashlib
from pathlib import Path
import torch
from torch.utils.data import Dataset,DataLoader,Subset,get_worker_info
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'experiments/ROUND-040'),str(ROOT/'vendor/UniSparse'),str(ROOT/'experiments/ROUND-014'),str(ROOT/'experiments/ROUND-035'),str(ROOT/'experiments/ROUND-037'),str(ROOT/'experiments/ROUND-038')]
from isolated_data import TrainDataset
from model_loader import FILES
from policy import restrict,denied_paths,PROTECTED
from diagnostic import run as actual_diagnostic,EvalTrain

def check_boundary():
 threads=os.listdir('/proc/self/task');protected={str(p.resolve()) for p in PROTECTED};inherited=[]
 for fd in os.listdir('/proc/self/fd'):
  try:target=os.readlink('/proc/self/fd/'+fd).removesuffix(' (deleted)')
  except FileNotFoundError:continue
  if target in protected:inherited.append({'fd':fd,'path':target})
 if len(threads)!=1 or inherited:raise PermissionError('unsafe preexisting threads or protected file descriptors')
 return {'thread_count':len(threads),'protected_fds':inherited}
class Probe(Dataset):
 def __init__(self,d):self.d=d
 def __len__(self):return len(self.d)
 def __getitem__(self,i):
  x,y,sid=self.d[i];w=get_worker_info();return x,y,sid,w.id,os.getpid(),json.dumps(denied_paths())
def write(path,obj):
 with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def run(output_dir,run_id,backend,authorization_validated=False):
 if backend is actual_diagnostic and not authorization_validated:raise PermissionError('real diagnostic requires supervised human authorization')
 out=Path(output_dir).resolve();base=(ROOT/'experiments/EXP-035/runs'/run_id).resolve()
 if out!=base or (ROOT/'experiments/EXP-035/runs').resolve() not in out.parents or not out.is_dir():raise ValueError('unsafe output')
 pre=check_boundary();expected=json.loads((ROOT/'experiments/EXP-004/splits/indices.json').read_text())['train'];assert expected[:3]==[0,1,2]
 tmp=Path(os.environ['TMPDIR']).resolve(strict=True);files=[ROOT/p for p,h in FILES.values()]+[ROOT/'experiments/EXP-035/A1_selection_manifest.json',ROOT/'experiments/EXP-026/selected_neurons.json'];dirs=[Path(x) for x in ['/opt/conda','/usr','/lib','/lib64','/dev','/proc','/etc','/sys','/home/heiyuming/.local/lib/python3.11/site-packages',str(ROOT/'.local/round014-venv/lib/python3.11/site-packages')] if Path(x).exists()]+[tmp,out,ROOT/'vendor/UniSparse',ROOT/'experiments/ROUND-014',ROOT/'experiments/ROUND-022',ROOT/'experiments/ROUND-035',ROOT/'experiments/ROUND-036',ROOT/'experiments/ROUND-037',ROOT/'experiments/ROUND-038',ROOT/'experiments/ROUND-040']
 policy=restrict(files,dirs);post=check_boundary();main=denied_paths();train=TrainDataset();assert train.ids.tolist()==expected
 probe=DataLoader(Probe(EvalTrain(train)),batch_size=1,num_workers=4,shuffle=False,timeout=40);workers={}
 for x,y,sid,wid,pid,checks in probe:
  key=str(int(wid[0]));workers[key]={'pid':int(pid[0]),'id':int(sid[0]),'denials':json.loads(checks[0]),'tensor_shape':list(x[0].shape)}
  if len(workers)==4:break
 del probe
 assert len(workers)==4 and len(main)==8 and all(q['errno']==13 for q in main) and all(len(w['denials'])==8 and all(q['errno']==13 for q in w['denials']) for w in workers.values());write(out/'isolation.json',{'policy':policy,'main_denials':main,'workers':workers,'process_before':pre,'process_after':post})
 result=backend(train,out,lambda:None)
 if backend is not actual_diagnostic:write(out/'synthetic_boundary.json',{'mode':'TEST_ONLY','real_model_calls':0,'result':result})
 return result
if __name__=='__main__':
 if len(sys.argv)!=3:raise SystemExit('usage: worker.py OUTPUT RUN_ID')
 try:
  fd=int(os.environ.pop('ROUND040_CONTROL_FD'));token=os.read(fd,33);os.close(fd);auth=json.loads((Path(sys.argv[1])/'authorization.json').read_text());assert len(token)==32 and hashlib.sha256(token).hexdigest()==auth['control_token_sha256'] and auth['authorization']=='interactive exact challenge' and auth['scope']=='TRAIN_ONLY_BATCH_DIAGNOSIS'
 except (KeyError,ValueError,OSError,AssertionError) as e:raise SystemExit('supervisor human authorization required') from e
 try:run(sys.argv[1],sys.argv[2],actual_diagnostic,True)
 except BaseException as e:
  import traceback
  p=Path(sys.argv[1])/'failure.json'
  if not p.exists():write(p,{'error':repr(e),'traceback':traceback.format_exc(),'status':'FAILED','partial_outputs_preserved':True})
  raise
