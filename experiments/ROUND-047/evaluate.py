"""Future seven-model validation evaluation; called only after separate authorization."""
import json,csv,os,torch,numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from models.submodules.layers import SparseConv2d,SparseBN,SparseNeuron
from controlled_data import transform
from model_access import ROOT,verify_files,load_group
from evaluation_core import evaluate_one,timing
import importlib.util
_spec=importlib.util.spec_from_file_location('exp035_paired_statistics',Path(__file__).resolve().parents[2]/'experiments/ROUND-036/statistics.py');_stats=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_stats);paired=_stats.paired
class ValidationDataset(Dataset):
 def __init__(self,path,expected_ids):
  with np.load(path,allow_pickle=False) as d:self.images=d['images'];self.labels=d['labels'];self.ids=d['ids']
  if len(self.ids)!=4500 or self.ids.tolist()!=list(expected_ids):raise ValueError('fixed validation sample IDs mismatch')
  self.tf=transform(False)
 def __len__(self):return len(self.ids)
 def __getitem__(self,i):return self.tf(Image.fromarray(self.images[i].transpose(1,2,0))),int(self.labels[i]),int(self.ids[i])
def save_completed_group(out,group,identity,samples,metrics,timing_result):
 # Exclusive paths and final marker preserve completed groups if a later group fails.
 d=Path(out)/('group-'+group);d.mkdir(exist_ok=False)
 if len(samples)!=4500:raise ValueError('group sample count mismatch')
 with (d/'validation_per_sample.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['sample_id','label','prediction','correct','ce'],lineterminator='\n');w.writeheader();w.writerows(samples);f.flush();os.fsync(f.fileno())
 for name,data in [('model_identity.json',identity),('metrics.json',metrics),('inference_timing.json',timing_result)]:
  with (d/name).open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
 with (d/'COMPLETE.json').open('x') as f:json.dump({'group':group,'samples':len(samples),'persistent_state_unchanged':True,'status':'GROUP_COMPLETED'},f);f.flush();os.fsync(f.fileno())

def require_complete_groups(groups):
 if list(groups)!=['A0','A1','A2','B0','B1','B2','B3']:raise RuntimeError('partial evaluation: seven groups required')

def run(dataset,out,emit):
 torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
 if torch.is_autocast_enabled():raise RuntimeError('evaluation autocast must be disabled')
 if torch.cuda.device_count()!=1 or '4090' not in torch.cuda.get_device_name():raise RuntimeError('exactly one authorized RTX4090 required')
 manifest=verify_files();expected=dataset.ids.tolist();groups={};summaries={};metrics=[];times={};train=json.loads((ROOT/'experiments/EXP-035/runs/EXP-035-TRAIN-001/training_manifest.json').read_text())
 for g in ['A0','A1','A2','B0','B1','B2','B3']:
  model,identity=load_group(g,manifest);model=model.cuda().eval();
  if any(p.dtype!=torch.float32 for p in model.parameters()):raise RuntimeError('evaluation parameters must be FP32')
  torch.cuda.reset_peak_memory_stats();initial={n:v.detach().cpu().clone() for n,v in model.state_dict().items()};loader=DataLoader(dataset,batch_size=64,shuffle=False,drop_last=False,num_workers=4)
  oldconv,oldbn=SparseConv2d.penalize,SparseBN.penalize
  def forbidden(*args,**kwargs):raise RuntimeError('manual sparse update forbidden during evaluation')
  SparseConv2d.penalize=forbidden;SparseBN.penalize=forbidden
  try:
   v=evaluate_one(model,loader,lambda:None,expected);groups[g]=v.pop('samples');v['peak_allocated_bytes']=torch.cuda.max_memory_allocated();v['peak_reserved_bytes']=torch.cuda.max_memory_reserved();first=next(iter(loader))[0];times[g]=timing(model,first,lambda:None)
  finally:SparseConv2d.penalize=oldconv;SparseBN.penalize=oldbn
  v['runtime']={'parameter_dtypes':sorted({str(p.dtype) for p in model.parameters()}),'autocast':torch.is_autocast_enabled(),'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_benchmark':torch.backends.cudnn.benchmark,'cpu_threads':torch.get_num_threads(),'neuron_backends':{n:str(getattr(z.activation,'backend',None)) for n,z in model.named_modules() if isinstance(z,SparseNeuron)}}

  if any(not torch.equal(t,model.state_dict()[n].detach().cpu()) for n,t in initial.items()):raise RuntimeError('evaluation changed persistent state '+g)
  v.update(group=g,model_sha256=identity['sha256'],model_file_bytes=Path(manifest[g]['path']).stat().st_size,physical_compression_vs_parent=1-v['parameter_count']/36720484,training_seconds=train['groups'][g]['result']['train_seconds'] if g in ['A2','B2','B3'] else None,effective_nonzero_scope='SparseConv2d masks only');summaries[g]=v;metrics.append(v);save_completed_group(out,g,identity,groups[g],v,times[g]);del model;torch.cuda.empty_cache()
 require_complete_groups(groups)
 for n in range(4500):
  if len({groups[g][n]['sample_id'] for g in groups})!=1 or len({groups[g][n]['label'] for g in groups})!=1:raise ValueError('unpaired IDs/labels')
 with (Path(out)/'validation_per_sample.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['group','sample_id','label','prediction','correct','ce'],lineterminator='\n');w.writeheader()
  for g in groups:
   for r in groups[g]:w.writerow({'group':g,**r})
 comparisons=paired(groups,replicates=2000,seed=20261128);B0=summaries['B0'];B1=summaries['B1'];B2=summaries['B2'];B3=summaries['B3'];A2=summaries['A2'];tt=train['groups']
 gates={'H033_param_reduction_ge_45pct':B2['physical_compression_vs_parent']>=.45,'H033_accuracy_drop_le_0_2pp':100*(B0['accuracy']-B2['accuracy'])<=.2,'H034_accuracy_drop_le_0_3pp':100*(B3['accuracy']-B2['accuracy'])<=.3,'H034_time_reduction_ge_30pct':1-tt['B2']['result']['train_seconds']/tt['B3']['result']['train_seconds']>=.3,'H034_sop_le_101pct':B2['SOP_sample_weighted']<=1.01*B1['SOP_sample_weighted'],'H035_accuracy_B2_minus_A2_pp':100*(B2['accuracy']-A2['accuracy']),'H035_sop_reduction_B2_vs_A2':1-B2['SOP_sample_weighted']/A2['SOP_sample_weighted'],'scientific_interpretation':'await independent theoretical review; point estimates are not a noninferiority proof'}
 for filename,data in [('validation_summary.json',summaries),('paired_bootstrap.json',comparisons),('inference_timing.json',times),('performance_gates.json',gates)]:
  with (Path(out)/filename).open('x') as f:json.dump(data,f,indent=2,allow_nan=False)
 verify_files();emit('seven_group_fixed_validation_complete',{'groups':list(groups),'samples_each':4500,'batch_sizes':[64]*70+[20],'bootstrap':2000,'seed':20261128,'model_hashes_unchanged':True});return {'status':'EVALUATION_COMPLETED','official_test':False}
