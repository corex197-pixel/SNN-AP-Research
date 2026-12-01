from aggregate import aggregate
"""Evaluation calculation functions; actual stage integration and GPU validation remain pending."""
import time,torch,os,subprocess,datetime,re
from torch.nn import functional as F
from spikingjelly.activation_based import functional
from models.submodules.layers import SparseNeuron,SparseConv2d
from utils.utils import SOPMonitor

def evaluate_one(model,loader,guard,expected_ids):
 torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;model.eval();monitor=SOPMonitor(model);hooks=[];spikes={};states={};layers={n:0. for n in monitor.monitored_layers};rows=[];batches=0;batch_sizes=[]
 for name,module in model.named_modules():
  if isinstance(module,SparseNeuron):
   def hook(mod,args,out,n=name):
    if not bool(torch.isfinite(out).all()):raise FloatingPointError('nonfinite spike '+n)
    spikes[n]=spikes.get(n,0)+int((out!=0).sum());states[n]=states.get(n,0)+out.numel()
   hooks.append(module.register_forward_hook(hook))
 try:
  with torch.no_grad():
   for x,y,ids in loader:
    guard();x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);functional.reset_net(model);monitor.clear_recorded_data();zt=model(x);
    if not bool(torch.isfinite(zt).all()):raise FloatingPointError('nonfinite time logits')
    z=zt.mean(0);loss=F.cross_entropy(z,y,reduction='none');pred=z.argmax(1);batches+=1;batch_sizes.append(len(y))
    if not bool(torch.isfinite(z).all()) or not bool(torch.isfinite(loss).all()):raise FloatingPointError('nonfinite logits or CE')
    for n in layers:layers[n]+=sum(float(v.item()) for v in monitor[n])
    rows.extend({'sample_id':int(i),'label':int(t),'prediction':int(p),'correct':int(p==t),'ce':float(c)} for i,t,p,c in zip(ids.tolist(),y.cpu().tolist(),pred.cpu().tolist(),loss.cpu().tolist()));functional.reset_net(model)
 finally:
  monitor.remove_hooks()
  for h in hooks:h.remove()
  functional.reset_net(model)
 if len(rows)!=4500 or [r['sample_id'] for r in rows]!=list(expected_ids) or len(set(expected_ids))!=4500 or batch_sizes[-1]!=20:raise RuntimeError('evaluation count, order or tail mismatch')
 nz=total=0
 for m in model.modules():
  if isinstance(m,SparseConv2d):mask=m.sparse_mask();nz+=int(mask.sum());total+=mask.numel()
 metrics=aggregate(rows,expected_ids,batch_sizes,layers,[64]*70+[20])
 return {**metrics,'FR_global':sum(spikes.values())/sum(states.values()),'layer_FR':{k:spikes[k]/states[k] for k in spikes},'layer_sops':{k:v/len(rows) for k,v in layers.items()},'parameter_count':sum(p.numel() for p in model.parameters()),'effective_nonzero':nz,'weight_total':total,'samples':rows}

def gpu_snapshot():
 uuid=os.environ.get('CUDA_VISIBLE_DEVICES','')
 note='total device utilization includes this experiment; cannot attribute other workloads'
 if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',uuid):return {'status':'unavailable','reason':'single GPU UUID unavailable','interpretation':note}
 try:
  p=subprocess.run(['nvidia-smi','-i',uuid,'--query-gpu=uuid,utilization.gpu,memory.used,memory.free','--format=csv,noheader,nounits'],text=True,capture_output=True,timeout=10,check=True)
  v=[x.strip() for x in p.stdout.strip().split(',')]
  if len(v)!=4 or v[0].lower()!=uuid.lower():raise ValueError('unexpected GPU snapshot')
  return {'status':'recorded','uuid':v[0],'utilization_percent':float(v[1]),'memory_used_mib':int(v[2]),'memory_free_mib':int(v[3]),'interpretation':note}
 except (OSError,subprocess.SubprocessError,ValueError) as e:return {'status':'unavailable','reason':str(e),'interpretation':note}
def utc_now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def timing(model,first_batch,guard):
 model.eval();x=first_batch.cuda(non_blocking=True);measure=[]
 with torch.no_grad():
  for i in range(5):
   guard();functional.reset_net(model);torch.cuda.synchronize();model(x);torch.cuda.synchronize()
  before=gpu_snapshot();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start_utc=utc_now();stage_start=time.monotonic()
  for i in range(30):
   guard();functional.reset_net(model);torch.cuda.synchronize();start=time.monotonic();model(x);torch.cuda.synchronize();measure.append(time.monotonic()-start)
  torch.cuda.synchronize();stage_elapsed=time.monotonic()-stage_start;end_utc=utc_now();allocated=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved();after=gpu_snapshot()
 functional.reset_net(model);return {'warmup':5,'repetitions':30,'seconds':measure,'scope':'forward only; reset and loading excluded; cuda synchronization included','timed_stage_start_utc':start_utc,'timed_stage_end_utc':end_utc,'timed_stage_wall_seconds':stage_elapsed,'timed_peak_allocated_bytes':allocated,'timed_peak_reserved_bytes':reserved,'device_load_start':before,'device_load_end':after}
