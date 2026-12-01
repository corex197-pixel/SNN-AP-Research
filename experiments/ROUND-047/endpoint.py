"""Future GPU endpoint checks; called only in separately authorized train-only worker."""
import json,hashlib,torch
from pathlib import Path
from torch.utils.data import DataLoader,Subset
from spikingjelly.activation_based import functional
from model_access import ROOT,verify_files,load_group,sha
from finite_guard import require_finite
from diagnostic import EvalTrain

def snapshot(m):return {n:v.detach().cpu().clone() for n,v in m.state_dict().items()}
def forward(m,x):
 cap={}
 def hook(mod,args,out):cap['spikes']=out.detach().clone()
 h=m.activation_fc1.register_forward_hook(hook);functional.reset_net(m)
 try:
  with torch.no_grad():z=m(x)
  require_finite({'time_logits':z,'mean_logits':z.mean(0),'spikes':cap['spikes']});return z.detach().cpu(),cap['spikes'].detach().cpu()
 finally:h.remove();functional.reset_net(m)
def run(dataset,out,emit):
 torch.set_num_threads(2);torch.backends.cudnn.allow_tf32=False;torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.benchmark=False
 if torch.is_autocast_enabled():raise RuntimeError('endpoint autocast must be disabled')
 if torch.cuda.device_count()!=1 or '4090' not in torch.cuda.get_device_name():raise RuntimeError('exactly one authorized RTX4090 required')
 manifest=verify_files();emit('training_identity',{'verified':True});ident={}
 for g in manifest:
  m,i=load_group(g,manifest);ident[g]=i;del m
 ident['_runtime']={'parameter_precision':'FP32','autocast':torch.is_autocast_enabled(),'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_benchmark':torch.backends.cudnn.benchmark,'cpu_threads':torch.get_num_threads()};emit('load_all_fixed_models',ident);dl=DataLoader(Subset(EvalTrain(dataset),range(512)),batch_size=64,shuffle=False,drop_last=False,num_workers=4);seen_all=[]
 for g in ['A2','B2','B3']:
  rec,ri=load_group(g,manifest,True);inf,ii=load_group(g,manifest,False);base=None
  if g!='B3':base,_=load_group('A1' if g=='A2' else 'B1',manifest)
  rec=rec.cuda().eval();inf=inf.cuda().eval();base=base.cuda().eval() if base is not None else None
  if any(p.dtype!=torch.float32 for model in [rec,inf]+([base] if base is not None else []) for p in model.parameters()):raise RuntimeError('endpoint parameters must be FP32')
  before=[snapshot(m) for m in [rec,inf]+([base] if base else [])];seen=[];count=0;feature_differences=0
  for x,y,ids in dl:
   x=x.cuda();zr,sr=forward(rec,x);zi,si=forward(inf,x)
   if not torch.equal(zr,zi) or not torch.equal(sr,si):raise AssertionError('recovery/inference mismatch '+g)
   if base is not None:
    zp,sp=forward(base,x);feature_differences+=int((sp!=si).sum().item())
   seen.extend(ids.tolist());count+=1
  expected=dataset.ids[:512].tolist()
  if seen!=expected or count!=8 or feature_differences!=0:raise AssertionError('sample or frozen feature mismatch '+g)
  for before_state,model in zip(before,[rec,inf]+([base] if base else [])):
   if any(not torch.equal(v,model.state_dict()[k].detach().cpu()) for k,v in before_state.items()):raise AssertionError('state mutated '+g)
  seen_hash=hashlib.sha256(json.dumps(seen,separators=(',',':')).encode()).hexdigest();assert seen_hash=='a20db5f227cb08ce106b055c48b6508e94fde95ed5b238c40ab7fe600fec2c28';actual={'group':g,'samples':len(seen),'batch_sizes':[64]*count,'ids_sha256':seen_hash,'recovery_sha256':ri['sha256'],'inference_sha256':ii['sha256'],'logits_exact':True,'spikes_exact':True,'feature_mismatch':feature_differences,'all_finite':True,'persistent_state_unchanged':True};emit('reload_exact_'+g,actual)
  if base is not None:emit('frozen_feature_'+g,actual)
  del rec,inf,base;torch.cuda.empty_cache()
 emit('finite_logits_spikes',{'all_groups':['A2','B2','B3'],'samples_each':512,'finite':True});verify_files();emit('state_and_file_protection',{'all_models_hashes_match':True,'persistent_state_unchanged':True});return {'status':'ENDPOINT_CHECKS_COMPLETED','no_validation':True}
