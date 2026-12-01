"""Single-use confined training child; no production fake-backend CLI."""
import os,sys,json,hashlib,encodings.cp437
from pathlib import Path
import torch
from torch.utils.data import Dataset,DataLoader,get_worker_info
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'experiments/ROUND-045'),str(ROOT/'vendor/UniSparse'),str(ROOT/'experiments/ROUND-014'),str(ROOT/'experiments/ROUND-035'),str(ROOT/'experiments/ROUND-037'),str(ROOT/'experiments/ROUND-036')]
from policy import restrict,denied_paths,PROTECTED
from model_loader import FILES
from isolated_data import TrainDataset
from train_stage import run as train_run
from runtime import configure_runtime
class Probe(Dataset):
 def __init__(self,d):self.d=d
 def __len__(self):return len(self.d)
 def __getitem__(self,i):
  x,y,sid=self.d[i];w=get_worker_info();return sid,w.id,os.getpid(),json.dumps(denied_paths())
def boundary():
 threads=os.listdir('/proc/self/task');pro={str(p.resolve()) for p in PROTECTED};fds=[]
 for f in os.listdir('/proc/self/fd'):
  try:t=os.readlink('/proc/self/fd/'+f).removesuffix(' (deleted)')
  except FileNotFoundError:continue
  if t in pro:fds.append(f)
 if len(threads)!=1 or fds:raise PermissionError('unsafe preexisting threads or protected descriptors')
 return {'threads':len(threads),'protected_fds':fds}
def write(p,obj):
 with p.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def run(out,rid,backend,auth=None):
 if backend is train_run and (not auth or auth.get('authorization')!='interactive exact challenge' or auth.get('scope')!='EXP-035 A2 B2 B3 formal training only'):raise PermissionError('real supervised authorization missing')
 out=Path(out).resolve();base=(ROOT/'experiments/EXP-035/runs'/rid).resolve()
 if out!=base or not out.is_dir():raise ValueError('output boundary')
 before=boundary();expected=json.loads((ROOT/'experiments/EXP-004/splits/indices.json').read_text())['train'];tmp=Path(os.environ['TMPDIR']).resolve(strict=True)
 files=[ROOT/p for p,h in FILES.values()]+[ROOT/'experiments/EXP-035/A1_selection_manifest.json',ROOT/'experiments/EXP-026/selected_neurons.json'];dirs=[Path(p) for p in ['/opt/conda','/usr','/lib','/lib64','/dev','/proc','/etc','/sys','/home/heiyuming/.local/lib/python3.11/site-packages',str(ROOT/'.local/round014-venv/lib/python3.11/site-packages')] if Path(p).exists()]+[tmp,out,ROOT/'vendor/UniSparse',ROOT/'experiments/ROUND-014',ROOT/'experiments/ROUND-022',ROOT/'experiments/ROUND-035',ROOT/'experiments/ROUND-036',ROOT/'experiments/ROUND-037',ROOT/'experiments/ROUND-045']
 pol=restrict(files,dirs);after=boundary();main=denied_paths();train=TrainDataset();assert train.ids.tolist()==expected;dl=DataLoader(Probe(train),batch_size=1,shuffle=False,num_workers=4,timeout=40,generator=torch.Generator().manual_seed(99912451));workers={}
 for sid,wid,pid,denials in dl:
  workers[str(int(wid[0]))]={'pid':int(pid[0]),'id':int(sid[0]),'denials':json.loads(denials[0])}
  if len(workers)==4:break
 del dl
 runtime_configuration=configure_runtime()
 if len(main)!=8 or len(workers)!=4 or any(x['errno']!=13 for x in main) or any(len(v['denials'])!=8 or any(x['errno']!=13 for x in v['denials']) for v in workers.values()):raise PermissionError('isolation check failed')
 write(out/'worker_isolation.json',{'policy':pol,'before':before,'after':after,'main_denials':main,'workers':workers,'runtime_configuration':runtime_configuration});result=backend(rid,lambda:None,auth['config_sha256'] if auth else 'SYNTHETIC',auth['review_commit'] if auth else 'SYNTHETIC',train)
 if backend is not train_run:write(out/'synthetic_only.json',{'real_model_calls':0,'formal_training':False,'result':result})
 return result
if __name__=='__main__':
 if len(sys.argv)!=3:raise SystemExit('usage: worker OUTPUT RUN_ID')
 try:
  fd=int(os.environ.pop('ROUND045_CONTROL_FD'));token=os.read(fd,33);os.close(fd);auth=json.loads((Path(sys.argv[1])/'training_authorization.json').read_text())
  if len(token)!=32 or hashlib.sha256(token).hexdigest()!=auth['control_token_sha256'] or auth['authorization']!='interactive exact challenge' or auth['scope']!='EXP-035 A2 B2 B3 formal training only':raise PermissionError('invalid authorization channel')
 except (KeyError,ValueError,OSError) as e:raise SystemExit('supervisor authorization required') from e
 run(sys.argv[1],sys.argv[2],train_run,auth)
