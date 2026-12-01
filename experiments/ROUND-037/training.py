"""Training engine under integration; production execution remains unauthorized."""
import time,copy,random
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from spikingjelly.activation_based import functional
from sampling import epoch_order

def fit_group(model,dataset,group,save_checkpoint,guard):
 if group not in ('A2','B2','B3'):raise ValueError('unknown group')
 full=group=='B3';random.seed(12450);np.random.seed(12450);torch.manual_seed(12450)
 for n,p in model.named_parameters():p.requires_grad_(full or n in ('fc2.weight','fc2.bias'))
 allowed=sorted(n for n,p in model.named_parameters() if p.requires_grad)
 if not full and allowed!=['fc2.bias','fc2.weight']:raise RuntimeError('unexpected optimizer parameter scope')
 optimizer=torch.optim.SGD([p for p in model.parameters() if p.requires_grad],lr=.01,momentum=.9,weight_decay=0)
 scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=5,eta_min=0);scaler=torch.amp.GradScaler('cuda');original={n:v.detach().cpu().clone() for n,v in model.state_dict().items()};threshold={n:v.clone() for n,v in original.items() if n.endswith('.threshold')};summaries=[];success=skips=0
 torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=time.monotonic()
 for epoch in range(1,6):
  guard();order=epoch_order(dataset.ids.tolist(),epoch);positions={int(v):i for i,v in enumerate(dataset.ids)};subset=[positions[i] for i in order['used']];loader=DataLoader(Subset(dataset,subset),batch_size=256,shuffle=False,num_workers=4,pin_memory=True,drop_last=True,generator=torch.Generator().manual_seed(order['worker_seed']))
  if full:model.train()
  else:model.eval();model.fc2.train()
  loss_total=0.;correct=0;seen=[];lr=optimizer.param_groups[0]['lr']
  for x,y,ids in loader:
   guard();x=x.cuda(non_blocking=True);y=y.cuda(non_blocking=True);optimizer.zero_grad(set_to_none=True);functional.reset_net(model)
   with torch.autocast('cuda',enabled=True):z=model(x);loss=F.cross_entropy(z.mean(0),y)
   if not torch.isfinite(loss) or not bool(torch.isfinite(z).all()):raise FloatingPointError('nonfinite logits or loss')
   scaler.scale(loss).backward();scaler.unscale_(optimizer);old=scaler.get_scale();scaler.step(optimizer);scaler.update();skip=scaler.get_scale()<old;skips+=int(skip);success+=int(not skip);loss_total+=float(loss.detach())*len(y);correct+=int((z.mean(0).argmax(1)==y).sum());seen.extend(ids.tolist());functional.reset_net(model)
  if seen!=order['used']:raise RuntimeError('training order mismatch')
  current=model.state_dict()
  if any(not torch.equal(current[n].detach().cpu(),v) for n,v in threshold.items()):raise RuntimeError('threshold changed')
  if not full and any(not torch.equal(current[n].detach().cpu(),v) for n,v in original.items() if n not in ('fc2.weight','fc2.bias')):raise RuntimeError('frozen state changed')
  scheduler.step();summaries.append({'group':group,'epoch':epoch,'lr':lr,'CE':loss_total/len(seen),'accuracy':correct/len(seen),'samples':len(seen),'batches':175,'success':success,'AMP_skips':skips,'order_sha256':order['order_sha256'],'dropped_ids':order['dropped']})
  save_checkpoint({'group':group,'epoch':epoch,'state_dict':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'scaler':scaler.state_dict(),'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),'summaries':copy.deepcopy(summaries)})
 torch.cuda.synchronize();return {'group':group,'epochs':summaries,'train_seconds':time.monotonic()-start,'allocated_peak':torch.cuda.max_memory_allocated(),'reserved_peak':torch.cuda.max_memory_reserved(),'timing_scope':'training including loader, epoch auditing and checkpoint writes; cuda synchronized at both ends'}
