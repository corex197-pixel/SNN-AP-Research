"""GPU diagnostic; loaded only after separately authorized confined worker entry."""
import os,json,hashlib,platform
from pathlib import Path
import numpy as np,torch
from torch.utils.data import Dataset,DataLoader,Subset
from PIL import Image
from spikingjelly.activation_based import functional
from models.submodules.layers import SparseNeuron,SparseConv2d,SparseBN
from controlled_data import transform
from model_loader import load,FILES,ROOT,sha
from metrics import compare,finite_status,logits_summary

class EvalTrain(Dataset):
 def __init__(self,ds):self.ds=ds;self.tf=transform(False)
 def __len__(self):return len(self.ds)
 def __getitem__(self,i):return self.tf(Image.fromarray(self.ds.images[i].transpose(1,2,0))),int(self.ds.labels[i]),int(self.ds.ids[i])
def dump(p,obj):
 with Path(p).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def state(m):
 rows={}
 for n,z in m.named_modules():
  if isinstance(z,SparseNeuron):
   v=z.activation.v
   if torch.is_tensor(v):
    a=v.detach().cpu().numpy();rows[n]={'kind':'tensor','status':finite_status(a),'sha256':hashlib.sha256(a.tobytes()).hexdigest()}
   else:rows[n]={'kind':'scalar','value':float(v) if np.isfinite(float(v)) else None,'finite':bool(np.isfinite(float(v)))}
 return rows
def normalise(a,batch):
 a=np.asarray(a)
 if a.ndim>=2 and a.shape[0]==4 and a.shape[1]==batch:return a
 if a.ndim>=1 and a.shape[0]==4*batch:return a.reshape(4,batch,*a.shape[1:])
 if a.ndim>=1 and a.shape[0]==batch:return a[None,...]
 return None
def compare_time(a,b):
 # compare() accepts sample axis first; preserve t independently in raw arrays.
 if a.shape!=b.shape:raise ValueError('time shape mismatch')
 return compare(np.swapaxes(a,0,1),np.swapaxes(b,0,1))
def paths(m,x,capture=False):
 records={};order=[];handles=[]
 if capture:
  for name,mod in m.named_modules():
   if not name or (list(mod.children()) and not isinstance(mod,SparseNeuron)):continue
   def hook(module,args,out,n=name):
    if torch.is_tensor(out):records[n]=out.detach().cpu().numpy().copy();order.append(n)
   handles.append(mod.register_forward_hook(hook))
 functional.reset_net(m);before=state(m)
 try:
  with torch.no_grad():z=m(x)
  after=state(m);means=z.mean(0);z=z.detach().cpu().numpy().copy();means=means.detach().cpu().numpy().copy()
 finally:
  for h in handles:h.remove()
  functional.reset_net(m)
 return {'time':z,'mean':means,'after_pre_forward_reset_state':before,'after_forward_state':after,'after_reset_state':state(m),'modules':records,'order':order}
def save_paths(root,stage,pieces,ids,labels,input_hash):
 arrays={}
 for k,v in pieces.items():arrays[k+'_time']=v['time'];arrays[k+'_mean']=v['mean']
 np.savez_compressed(root/(stage+'_logits.npz'),**arrays)
 combined=np.concatenate([pieces['two']['mean'],pieces['one']['mean']],axis=0);combined_time=np.concatenate([pieces['two']['time'],pieces['one']['time']],axis=1);value=compare(pieces['three']['mean'],combined)
 meta={'stage':stage,'ids':ids,'labels':labels,'input_sha256':input_hash,'batch_sizes':{'three':3,'two':2,'one':1},'time_logits':{k:finite_status(v['time']) for k,v in pieces.items()},'mean_logits':{k:finite_status(v['mean']) for k,v in pieces.items()},'mean_comparison':value,'time_comparison':compare_time(pieces['three']['time'],combined_time),'left_classification':logits_summary(pieces['three']['mean'],labels),'right_classification':logits_summary(combined,labels),'raw_logits_path':str(root/(stage+'_logits.npz'))}
 left=meta['left_classification'];right=meta['right_classification'];meta['prediction_changed']=[None if a['prediction'] is None or b['prediction'] is None else a['prediction']!=b['prediction'] for a,b in zip(left,right)];meta['correctness_changed']=[None if a['correct'] is None or b['correct'] is None else a['correct']!=b['correct'] for a,b in zip(left,right)];meta['threshold_1e-5']=None if value['normalized'] is None else value['normalized']<=1e-5;dump(root/(stage+'.json'),meta);return meta

def run(ds,output,guard):
 root=Path(output);guard();torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 if torch.cuda.device_count()!=1 or '4090' not in torch.cuda.get_device_name():raise RuntimeError('one authorized RTX4090 required')
 import cupy,spikingjelly,importlib.metadata
 try:spikingjelly_version=importlib.metadata.version('spikingjelly')
 except importlib.metadata.PackageNotFoundError:spikingjelly_version='UNKNOWN'
 version={'torch':torch.__version__,'torch_cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'cupy':cupy.__version__,'spikingjelly':spikingjelly_version,'cuda_runtime':cupy.cuda.runtime.runtimeGetVersion(),'cuda_driver':cupy.cuda.runtime.driverGetVersion(),'python':platform.python_version(),'gpu':torch.cuda.get_device_name(),'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_benchmark':torch.backends.cudnn.benchmark,'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'autocast':torch.is_autocast_enabled(),'model_mode':'eval','gradients':'no_grad'};dump(root/'environment.json',version);assert not version['autocast']
 before={g:sha(ROOT/p) for g,(p,h) in FILES.items()};assert all(before[g]==h for g,(p,h) in FILES.items())
 raw=EvalTrain(ds);x,y,sid=next(iter(DataLoader(Subset(raw,range(3)),batch_size=3,num_workers=0,shuffle=False)));ids=sid.tolist();labels=y.tolist();assert ids==[0,1,2];input_hash=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest();np.savez_compressed(root/'input_identity.npz',sample_ids=np.array(ids),labels=np.array(labels));dump(root/'input_identity.json',{'ids':ids,'labels':labels,'input_sha256':input_hash,'batch_size':3,'transform':'historical deterministic eval'})
 assert x.dtype==torch.float32
 x=x.cuda();original_penalty=SparseConv2d.penalize;original_bn=SparseBN.penalize;calls={'manual':0}
 def forbidden(*a,**k):calls['manual']+=1;raise RuntimeError('manual penalty forbidden')
 SparseConv2d.penalize=forbidden;SparseBN.penalize=forbidden
 try:
  m,_=load('A1');m=m.cuda().eval();assert all(p.dtype==torch.float32 for p in m.parameters());dump(root/'neuron_backends.json',{'backends':{n:getattr(z.activation,'backend','UNKNOWN') for n,z in m.named_modules() if isinstance(z,SparseNeuron)}});baseline={n:v.detach().cpu().clone() for n,v in m.state_dict().items()}
  parts={'three':paths(m,x),'two':paths(m,x[:2]),'one':paths(m,x[2:])};d0=save_paths(root,'D0',parts,ids,labels,input_hash)
  # Persist raw D0 before any stop or later inference.
  if not all(v['finite'] for v in d0['mean_logits'].values()) or not all(v['finite'] for v in d0['time_logits'].values()):dump(root/'termination.json',{'reason':'D0_NONFINITE','D0_saved':True,'subsequent':'NOT_RUN'});return
  repeat=paths(m,x);np.savez_compressed(root/'D1_logits.npz',time=repeat['time'],mean=repeat['mean']);d1={'mean_repeat':compare(parts['three']['mean'],repeat['mean']),'time_repeat':compare_time(parts['three']['time'],repeat['time']),'initial_reset_state':parts['three']['after_pre_forward_reset_state'],'after_original_forward_state':parts['three']['after_forward_state'],'after_original_reset_state':parts['three']['after_reset_state'],'after_repeat_forward_state':repeat['after_forward_state'],'after_repeat_reset_state':repeat['after_reset_state']};dump(root/'D1.json',d1)
  instrumented={'three':paths(m,x,True),'two':paths(m,x[:2],True),'one':paths(m,x[2:],True)};inst_same=all(np.array_equal(instrumented[k]['time'],parts[k]['time'],equal_nan=True) for k in parts);layer_rows=[];first=None
  for name in instrumented['three']['order']:
   if name not in instrumented['two']['modules'] or name not in instrumented['one']['modules']:continue
   aa=normalise(instrumented['three']['modules'][name],3);bb=normalise(instrumented['two']['modules'][name],2);cc=normalise(instrumented['one']['modules'][name],1)
   if aa is None or bb is None or cc is None:layer_rows.append({'module':name,'status':'UNALIGNED_SHAPE'});continue
   try:
    other=np.concatenate([bb,cc],axis=1);cmp=compare_time(aa,other);row={'module':name,'comparison':cmp};module=m.get_submodule(name)
    if isinstance(module,SparseNeuron) and cmp['left']['finite'] and cmp['right']['finite']:
     delta=aa!=other;axes=tuple(range(2,delta.ndim));n=delta.sum(axis=axes) if axes else delta;den=int(np.prod(delta.shape[2:])) if delta.ndim>2 else 1;row['spike_mismatches_per_time_sample']=n.tolist();row['spike_mismatch_fraction_per_time_sample']=(n/den).tolist()
    if first is None and cmp['max_abs'] is not None and cmp['max_abs']>0:first=name
    layer_rows.append(row)
   except (ValueError,TypeError):layer_rows.append({'module':name,'status':'SHAPE_MISMATCH'})
  d2={'instrumentation_output_exact':inst_same,'first_observed_different_module':first if inst_same else None,'layers':layer_rows,'warning':'first observed difference is not by itself causal attribution'};dump(root/'D2.json',d2)
  changed=[n for n,v in baseline.items() if not torch.equal(v,m.state_dict()[n].detach().cpu())];assert not changed and calls['manual']==0
  # No cross-model expansion once a first discrepancy has been localized.
  do_d3=d0['threshold_1e-5'] is False and d1['time_repeat']['exact'] and inst_same and first is None
  del m;torch.cuda.empty_cache()
  if do_d3:
   for name in ['A0','B0','B1']:
    guard();m,_=load(name);m=m.cuda().eval();before_state={n:v.detach().cpu().clone() for n,v in m.state_dict().items()};pp={'three':paths(m,x),'two':paths(m,x[:2]),'one':paths(m,x[2:])};summary=save_paths(root,'D3_'+name,pp,ids,labels,input_hash);assert all(torch.equal(v,m.state_dict()[n].detach().cpu()) for n,v in before_state.items());del m;torch.cuda.empty_cache()
  else:dump(root/'D3_skipped.json',{'reason':'fixed conditional gate not satisfied','original_threshold':d0['threshold_1e-5'],'D1_exact':d1['time_repeat']['exact'],'instrumentation_exact':inst_same,'first_observed_module':first})
  after={g:sha(ROOT/p) for g,(p,h) in FILES.items()};assert before==after;dump(root/'model_integrity.json',{'before':before,'after':after,'hashes_match':True,'A1_persistent_state_equal':not changed,'manual_penalty_calls':calls['manual']});dump(root/'status.json',{'execution_status':'COMPLETED','scope':'TRAIN_ONLY_TARGETED_DIAGNOSTIC','D3_run':do_d3,'formal_training_authorized':False,'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'gpu_peak_reserved_bytes':torch.cuda.max_memory_reserved()})
 finally:SparseConv2d.penalize=original_penalty;SparseBN.penalize=original_bn
