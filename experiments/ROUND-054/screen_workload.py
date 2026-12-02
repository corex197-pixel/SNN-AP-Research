"""EXP-036 future fixed train-source screening; never call before real admission."""
import os,json,csv,time,torch
from pathlib import Path
from torch.utils.data import DataLoader,Subset
from data_map import positions
from torch.nn import functional as F
from spikingjelly.activation_based import functional
from models.submodules.layers import SparseNeuron,SparseConv2d,SparseBN
from utils.utils import SOPMonitor
from model_loader import load,sha
from model_access import load_group
from candidate_loader import load_c1
from compact import compact,verify
from metrics import summary,gates

def save(path,obj):
 with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def load_c2(file,expected):
 from model_loader import sha
 if sha(file)!=expected:raise ValueError('C2 hash mismatch')
 ck=torch.load(file,map_location='cpu',weights_only=False);parent,identity=load('B1')
 if ck['group']!='C2' or ck['parent_sha256']!=identity['sha256']:raise ValueError('C2 provenance mismatch')
 m,k,ix=compact(parent,ck['deleted']);m.load_state_dict(ck['state_dict']);v=verify(parent,m,k,ix)
 if not v['passed'] or ck['retained']!=k.tolist() or ck['fc1_input_indices']!=ix.tolist():raise ValueError('C2 slices mismatch')
 return m

def evaluate(model,loader,ids,guard):
 model.eval();monitor=SOPMonitor(model);layers={n:0. for n in monitor.monitored_layers};spikes={};states={};hooks=[];rows=[];batches=[]
 for name,m in model.named_modules():
  if isinstance(m,SparseNeuron):
   def hook(mod,args,out,n=name):
    if not bool(torch.isfinite(out).all()):raise FloatingPointError('nonfinite '+n)
    spikes[n]=spikes.get(n,0)+int((out!=0).sum());states[n]=states.get(n,0)+out.numel()
   hooks.append(m.register_forward_hook(hook))
 try:
  with torch.no_grad():
   for x,y,idx in loader:
    guard();x=x.cuda();y=y.cuda();functional.reset_net(model);monitor.clear_recorded_data();zt=model(x)
    if not bool(torch.isfinite(zt).all()):raise FloatingPointError('nonfinite logits')
    z=zt.mean(0);loss=F.cross_entropy(z,y,reduction='none');pred=z.argmax(1)
    if not bool(torch.isfinite(loss).all()):raise FloatingPointError('nonfinite CE')
    for n in layers:layers[n]+=sum(float(v.item()) for v in monitor[n])
    batches.append(len(idx));rows.extend({'sample_id':int(i),'label':int(t),'prediction':int(q),'correct':int(q==t),'ce':float(c)} for i,t,q,c in zip(idx.tolist(),y.cpu().tolist(),pred.cpu().tolist(),loss.cpu().tolist()));functional.reset_net(model)
 finally:
  monitor.remove_hooks()
  for h in hooks:h.remove()
  functional.reset_net(model)
 m=summary(rows,ids,batches,layers);nz=total=0
 for mod in model.modules():
  if isinstance(mod,SparseConv2d):mask=mod.sparse_mask();nz+=int(mask.sum());total+=mask.numel()
 return rows,{**m,'correct_count':sum(x['correct'] for x in rows),'FR_global':sum(spikes.values())/sum(states.values()),'layer_FR':{k:spikes[k]/states[k] for k in spikes},'layer_sops':{k:v/len(rows) for k,v in layers.items()},'parameter_count':sum(p.numel() for p in model.parameters()),'effective_nonzero':nz,'weight_total':total,'effective_nonzero_scope':'SparseConv2d masks only'}

def run(dataset,ids,out,objects,guard):
 out=Path(out);expected=ids['D_screen'];fixed_positions=positions(dataset.ds.ids,expected)
 dl=lambda:DataLoader(Subset(dataset,fixed_positions),batch_size=64,shuffle=False,drop_last=False,num_workers=4)
 summaries={};paired=None;paths={g:models['path'] for g,models in objects.items() if g in ['B0','B1','B2']};paths.update(C1=objects['C1_path'],C2=objects['C2_path']);file_before={g:sha(path) for g,path in paths.items()}
 for g in ['B0','B1','B2','C1','C2']:
  guard();start=time.monotonic()
  if g in ['B0','B1']:m,ident=load(g)
  elif g=='B2':m,ident=load_group('B2',objects['fixed_models'])
  elif g=='C1':m,_=load_c1(objects['C1_path'],objects['C1_sha256']);ident={'sha256':objects['C1_sha256']}
  else:m=load_c2(objects['C2_path'],objects['C2_sha256']);ident={'sha256':objects['C2_sha256']}
  m=m.cuda().eval();
  if any(x.dtype!=torch.float32 for x in m.parameters()):raise ValueError('screen model must be FP32')
  initial={k:v.detach().cpu().clone() for k,v in m.state_dict().items()};torch.cuda.reset_peak_memory_stats();oldc,oldb=SparseConv2d.penalize,SparseBN.penalize
  def forbidden(*a,**kw):raise RuntimeError('manual penalty forbidden')
  SparseConv2d.penalize=forbidden;SparseBN.penalize=forbidden
  try:rows,v=evaluate(m,dl(),expected,guard)
  finally:SparseConv2d.penalize=oldc;SparseBN.penalize=oldb
  if any(not torch.equal(vv,m.state_dict()[k].detach().cpu()) for k,vv in initial.items()):raise ValueError('model state changed')
  order=[(x['sample_id'],x['label']) for x in rows]
  if paired is None:paired=order
  if order!=paired:raise ValueError('sample pairing differs')
  if sha(paths[g])!=file_before[g]:raise ValueError('model file changed '+g)
  v.update(group=g,identity=ident,parameter_dtypes=sorted({str(x.dtype) for x in m.parameters()}),neuron_backends={n:str(getattr(x.activation,'backend','UNKNOWN')) for n,x in m.named_modules() if isinstance(x,SparseNeuron)},persistent_state_unchanged=True,wall_seconds=time.monotonic()-start,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved());d=out/('group-'+g);d.mkdir(exist_ok=False)
  with (d/'per_sample.csv').open('x',newline='') as f:
   w=csv.DictWriter(f,fieldnames=['sample_id','label','prediction','correct','ce'],lineterminator='\n');w.writeheader();w.writerows(rows);f.flush();os.fsync(f.fileno())
  save(d/'metrics.json',v);save(d/'COMPLETE.json',{'group':g,'samples':len(rows),'status':'GROUP_COMPLETED'});summaries[g]=v;del m;torch.cuda.empty_cache()
 if {g:sha(path) for g,path in paths.items()}!=file_before:raise ValueError('fixed model files changed')
 result=gates(summaries,objects['C1_deleted'],objects['C2_deleted'],True);save(out/'screen_summary.json',summaries);save(out/'screen_gates.json',result);return {'status':'SCREEN_COMPLETED','groups':list(summaries),'no_validation':True}
