"""Fresh-process actual train DataLoader confinement test, no model execution."""
import os,sys,json,hashlib,random,encodings.cp437,resource,time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['TMPDIR']='/tmp/exp035-round036-worker'
import numpy as np,torch
from torch.utils.data import DataLoader,Dataset,get_worker_info
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'vendor/UniSparse'),str(R/'experiments/ROUND-014'),str(R/'experiments/ROUND-035'),str(R/'experiments/ROUND-036')]
from isolated_data import TrainDataset,TRAIN
from confinement import enforce
protected=[R/'experiments/EXP-035/data/validation.npz',R/'experiments/EXP-035/data/diagnostic.npz']+[Path('/home/hym/dataset/cifar10/cifar-10-batches-py')/f'data_batch_{i}' for i in range(1,6)]+[Path('/home/hym/dataset/cifar10/cifar-10-batches-py/test_batch')]
def deny_tests():
 results=[]
 for p in protected:
  try:
   fd=os.open(p,os.O_RDONLY);os.close(fd);results.append({'path':str(p),'result':'UNEXPECTED_OPEN'});raise RuntimeError('protected file unexpectedly opened; no bytes read')
  except PermissionError as e:results.append({'path':str(p),'errno':e.errno})
 return results
class Probe(Dataset):
 def __init__(self,ds):self.ds=ds
 def __len__(self):return len(self.ds)
 def __getitem__(self,i):
  wi=get_worker_info();assert wi is not None
  x,y,id=self.ds[i];return x,y,id,wi.id,os.getpid(),json.dumps(deny_tests())
def worker_seed(id):
 seed=torch.initial_seed()%2**32;random.seed(seed);np.random.seed(seed)
def main():
 start=time.monotonic();cpu=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
 # This is a fresh interpreter launched with close_fds: no data or validation state preloaded.
 assert TRAIN.exists();policy=enforce([TRAIN],[p for p in ['/opt/conda','/usr','/lib','/lib64','/dev','/proc','/tmp/exp035-round036-worker','/home/heiyuming/.local/lib/python3.11/site-packages'] if Path(p).exists()]);main_denials=deny_tests();ds=TrainDataset();dl=DataLoader(Probe(ds),batch_size=4,shuffle=False,num_workers=4,timeout=30,worker_init_fn=worker_seed,generator=torch.Generator().manual_seed(99912451));records={}
 for x,y,ids,wids,pids,denials in dl:
  for j in range(len(ids)):
   wid=int(wids[j]);records.setdefault(wid,{'pid':int(pids[j]),'sample_ids':[],'denials':json.loads(denials[j]),'tensor_shape':list(x[j].shape),'label_tensor_scalar':True})['sample_ids'].append(int(ids[j]))
  if len(records)==4:break
 del dl
 for wid,v in records.items():assert len(v['denials'])==8 and all(q.get('errno')==13 for q in v['denials'])
 assert len(records)==4 and all(z.get('errno')==13 for z in main_denials)
 end=resource.getrusage(resource.RUSAGE_SELF);kids=resource.getrusage(resource.RUSAGE_CHILDREN)
 return {'policy':policy,'main_pid':os.getpid(),'main_denials':main_denials,'workers':records,'samples_observed':sum(len(v['sample_ids']) for v in records.values()),'worker_count':len(records),'self_cpu_seconds':(end.ru_utime+end.ru_stime)-(cpu.ru_utime+cpu.ru_stime),'reaped_child_cpu_seconds':(kids.ru_utime+kids.ru_stime)-(children.ru_utime+children.ru_stime),'wall_seconds':time.monotonic()-start,'no_gpu_or_model_forward':True}
if __name__=='__main__':print(json.dumps(main()),flush=True)
