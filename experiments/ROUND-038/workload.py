"""Real GPU object preflight; only called by an independently authorized worker."""
import os,sys,json,copy,random,hashlib,time
from pathlib import Path
import torch,numpy as np
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader,Subset
from spikingjelly.activation_based import functional
from models.submodules.layers import SparseConv2d,SparseBN
from utils.utils import SOPMonitor
from model_loader import load,FILES,ROOT,sha
from isolated_data import TrainDataset
from controlled_data import transform
from checkpoint import atomic_save

class FixedEval(Dataset):
 def __init__(self,train):self.train=train;self.tf=transform(False)
 def __len__(self):return len(self.train)
 def __getitem__(self,i):return self.tf(Image.fromarray(self.train.images[i].transpose(1,2,0))),int(self.train.labels[i]),int(self.train.ids[i])
def snapshot(m):return {n:t.detach().cpu().clone() for n,t in m.state_dict().items()}
def exact(a,b):
 if torch.is_tensor(a):return torch.is_tensor(b) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.detach().cpu(),b.detach().cpu())
 if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return isinstance(b,type(a)) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
 return a==b
def forward(m,x,deleted=None):
 cap={}
 def hook(mod,args,out):
  cap['spikes']=out.detach().clone()
  if deleted is not None:
   mask=torch.ones(out.shape[2],device=out.device,dtype=out.dtype);mask[deleted]=0;return out*mask[None,None,:,None,None]
 h=m.activation_fc1.register_forward_hook(hook)
 try:
  functional.reset_net(m)
  with torch.no_grad():z=m(x).mean(0).detach().clone()
 finally:h.remove();functional.reset_net(m)
 return z,cap['spikes']
def init_opt(m,group):
 full=group=='B3'
 for name,p in m.named_parameters():p.requires_grad_(full or name in ('fc2.weight','fc2.bias'))
 if full:m.train()
 else:m.eval();m.fc2.train()
 names=sorted(n for n,p in m.named_parameters() if p.requires_grad)
 if not full and names!=['fc2.bias','fc2.weight']:raise AssertionError('bad readout optimizer scope')
 if full and len(names)!=len(list(m.named_parameters())):raise AssertionError('bad full-model scope')
 o=torch.optim.SGD([p for p in m.parameters() if p.requires_grad],lr=.01,momentum=.9,weight_decay=0);return o,torch.optim.lr_scheduler.CosineAnnealingLR(o,5),torch.amp.GradScaler('cuda'),names
def step(m,opt,sc,x,y):
 opt.zero_grad(set_to_none=True);functional.reset_net(m)
 with torch.autocast('cuda',enabled=True):z=m(x);loss=F.cross_entropy(z.mean(0),y)
 if not bool(torch.isfinite(z).all() and torch.isfinite(loss)):raise FloatingPointError('nonfinite model output')
 sc.scale(loss).backward();sc.unscale_(opt)
 gradients={n:p.grad.detach().cpu().clone() for n,p in m.named_parameters() if p.grad is not None}
 if not gradients or not all(torch.isfinite(v).all() for v in gradients.values()) or not any((v!=0).any() for v in gradients.values()):raise FloatingPointError('invalid gradients')
 before=sc.get_scale();sc.step(opt);sc.update()
 if sc.get_scale()<before:raise RuntimeError('AMP overflow in preflight')
 functional.reset_net(m);return gradients

def run(dataset,run_id,guard,emit):
 if torch.cuda.device_count()!=1 or '4090' not in torch.cuda.get_device_name():raise RuntimeError('exactly one RTX4090 required')
 torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False
 import cupy
 assert cupy.cuda.runtime.getDeviceCount()==1;emit('landlock_cuda_cupy_runtime',{'torch_devices':torch.cuda.device_count(),'cupy_devices':cupy.cuda.runtime.getDeviceCount(),'policy_scope':'restricted subprocess'})
 before_files={g:sha(ROOT/p) for g,(p,h) in FILES.items()};assert all(before_files[g]==h for g,(p,h) in FILES.items())
 identity={}
 for group in ['A0','A1','B0','B1']:
  guard();m,i=load(group);identity[group]=i;assert m.T==4;del m
 emit('four_fixed_models_and_structure',identity)
 det=FixedEval(dataset);dl=DataLoader(Subset(det,range(512)),batch_size=64,shuffle=False,num_workers=4,drop_last=False);keeps={}
 for parent,child,selpath in [('A0','A1','experiments/EXP-035/A1_selection_manifest.json'),('B0','B1','experiments/EXP-026/selected_neurons.json')]:
  selection=json.loads((ROOT/selpath).read_text());selection=selection if child=='A1' else selection['ratios']['50']['R1'];keeps[child]=selection['retained'];p,_=load(parent);m,_=load(child);p=p.cuda().eval();m=m.cuda().eval();maxdiff=0.;mismatches=0;seen=[]
  for x,y,ids in dl:
   guard();x=x.cuda();z0,s0=forward(p,x,selection['deleted']);z1,s1=forward(m,x);maxdiff=max(maxdiff,float((z0-z1).abs().max()));mismatches+=int((s0[:,:,selection['retained']]-s1).abs().count_nonzero());seen.extend(ids.tolist())
  assert seen==dataset.ids[:512].tolist() and maxdiff<=1e-5 and mismatches==0
  emit('structure_'+child,{'samples':len(seen),'ids_sha256':hashlib.sha256(json.dumps(seen,separators=(',',':')).encode()).hexdigest(),'max_abs_logits_error':maxdiff,'spike_mismatch':mismatches});del p,m;torch.cuda.empty_cache()
 emit('A1_B1_gated_forward_and_retained_spikes',{'groups':['A1','B1'],'samples_each':512})
 guard();m,_=load('A1');m=m.cuda().eval();x,y,ids=next(iter(DataLoader(Subset(det,range(3)),batch_size=3,num_workers=0)));x=x.cuda();z,_=forward(m,x);z2,_=forward(m,x[:2]);z1,_=forward(m,x[2:]);tail=float((z-torch.cat((z2,z1))).abs().max()/max(1.,float(z.abs().max())));assert tail<=1e-5
 def sop_batch(t):
  mon=SOPMonitor(m);functional.reset_net(m)
  try:
   with torch.no_grad():out=m(t)
   result={n:sum(float(v.item()) for v in mon[n]) for n in mon.monitored_layers}
  finally:mon.remove_hooks();functional.reset_net(m)
  assert bool(torch.isfinite(out).all());return result
 sop=sop_batch(x);two=sop_batch(x[:2]);one=sop_batch(x[2:]);assert sop and set(sop)==set(two)==set(one) and all(np.isfinite(v) and v>=0 for v in sop.values()) and sum(sop.values())>0
 sop_errors={k:abs(sop[k]-two[k]-one[k])/max(1.,abs(sop[k])) for k in sop};assert max(sop_errors.values())<=1e-5
 emit('fp32_reset_tail_and_sop',{'batch_sizes':[3,2,1],'tail_normalized_error':tail,'layers':sop,'sop_batch_additivity_error':sop_errors,'finite':True});del m;torch.cuda.empty_cache()
 # All model updates occur only on independent in-memory copies, using a real training-only batch.
 loader=DataLoader(Subset(dataset,range(256)),batch_size=256,num_workers=4,shuffle=False,drop_last=False);x,y,ids=next(iter(loader));assert ids.tolist()==dataset.ids[:256].tolist();x=x.cuda();y=y.cuda();manual={'count':0};oldc=SparseConv2d.penalize;oldb=SparseBN.penalize
 def forbidden(*a,**k):manual['count']+=1;raise RuntimeError('manual sparse penalty forbidden')
 SparseConv2d.penalize=forbidden;SparseBN.penalize=forbidden;scopes={};details={}
 try:
  for group,base in [('A2','A1'),('B2','B1'),('B3','B1')]:
   guard();random.seed(12450);np.random.seed(12450);torch.manual_seed(12450);m,_=load(base);m=m.cuda();opt,sch,sc,names=init_opt(m,group);scopes[group]=names;initial=snapshot(m);step(m,opt,sc,x,y);s1=snapshot(m)
   if group!='B3':assert all(torch.equal(v,s1[n]) for n,v in initial.items() if n not in ('fc2.weight','fc2.bias'))
   assert all(torch.equal(v,s1[n]) for n,v in initial.items() if n.endswith('.threshold'))
   if group=='B3':assert any(not torch.equal(v,s1[n]) for n,v in initial.items() if n.endswith('running_mean'))
   rng={'py':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()};state={'group':group,'model':m.state_dict(),'optimizer':opt.state_dict(),'scheduler':sch.state_dict(),'scaler':sc.state_dict(),'rng':rng};saved=atomic_save(run_id,'preflight-tmp/'+group+'-recovery.pth',state);reloaded=torch.load(saved['path'],map_location='cpu',weights_only=False);mr,_=load(base);mr=mr.cuda();or_,sr,cr,_=init_opt(mr,group);mr.load_state_dict(reloaded['model']);or_.load_state_dict(reloaded['optimizer']);sr.load_state_dict(reloaded['scheduler']);cr.load_state_dict(reloaded['scaler']);assert exact(m.state_dict(),mr.state_dict()) and exact(opt.state_dict(),or_.state_dict()) and exact(sch.state_dict(),sr.state_dict()) and exact(sc.state_dict(),cr.state_dict())
   random.setstate(rng['py']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state_all(rng['cuda']);ga=step(m,opt,sc,x,y)
   random.setstate(rng['py']);np.random.set_state(rng['numpy']);torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state_all(rng['cuda']);gb=step(mr,or_,cr,x,y)
   same=exact(ga,gb) and exact(m.state_dict(),mr.state_dict()) and exact(opt.state_dict(),or_.state_dict()) and exact(sc.state_dict(),cr.state_dict());assert same
   details[group]={'sample_count':len(ids),'optimizer_parameter_names':names,'finite_gradients':True,'disk_sha256':saved['sha256'],'next_update_exact':same,'thresholds_unchanged':True};del m,mr,opt,or_,sch,sr,sc,cr;torch.cuda.empty_cache()
 finally:SparseConv2d.penalize=oldc;SparseBN.penalize=oldb
 assert manual['count']==0
 emit('A2_B2_fc2_optimizer_scope',{g:scopes[g] for g in ['A2','B2']});emit('B3_all_parameter_optimizer_scope',{'names':scopes['B3']});emit('three_groups_amp_finite_gradients_and_steps',details);emit('A2_B2_frozen_tensors',{'groups':['A2','B2'],'equal_except_fc2':True});emit('B3_BN_state_adapts_threshold_fixed',{'BN_running_mean_changed':True,'thresholds_unchanged':True});emit('manual_penalty_calls_zero',{'count':manual['count']});emit('disk_restore_all_optimizer_scheduler_scaler_rng_and_next_step_exact',details)
 after={g:sha(ROOT/p) for g,(p,h) in FILES.items()};assert before_files==after;emit('fixed_parent_files_after',after)
