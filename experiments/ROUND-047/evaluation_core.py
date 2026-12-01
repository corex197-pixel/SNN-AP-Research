from aggregate import aggregate
"""Evaluation calculation functions; actual stage integration and GPU validation remain pending."""
import time,torch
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

def timing(model,first_batch,guard):
 model.eval();x=first_batch.cuda(non_blocking=True);measure=[]
 with torch.no_grad():
  for i in range(35):
   guard();functional.reset_net(model);torch.cuda.synchronize();start=time.monotonic();model(x);torch.cuda.synchronize();elapsed=time.monotonic()-start
   if i>=5:measure.append(elapsed)
 functional.reset_net(model);return {'warmup':5,'repetitions':30,'seconds':measure,'scope':'forward only; reset and loading excluded; cuda synchronization included'}
