"""Future real preflight fixed-partition object checks; execution requires separate GPU approval."""
import hashlib,json,torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
from spikingjelly.activation_based import functional,layer
from models.submodules.layers import SparseNeuron,SparseConv2d
from utils.utils import SOPMonitor
from model_loader import load,ROOT
from aggregate import aggregate
from finite_guard import require_finite
from sop_reference import count
from evidence import verify

def reset_proof(model):
 functional.reset_net(model);out={}
 for name,m in model.named_modules():
  if isinstance(m,SparseNeuron):
   v=m.activation.v
   if torch.is_tensor(v):good=bool(torch.isfinite(v).all() and (v==0).all())
   else:good=float(v)==0
   out[name]=good
 if not out or not all(out.values()):raise RuntimeError('neuron reset failed')
 return out

def run(dataset,det,guard,emit):
 contract=json.loads((ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_contract.json').read_text());evidence=verify(contract);emit('cross_batch_sensitivity_disclosure',evidence)
 batches=list(DataLoader(Subset(det,range(84)),batch_size=64,shuffle=False,drop_last=False,num_workers=0));assert [len(b[2]) for b in batches]==[64,20]
 ids=[int(i) for b in batches for i in b[2].tolist()];expected=dataset.ids[:84].tolist();assert ids==expected and len(set(ids))==84
 inputs=[]
 for x,y,sid in batches:inputs.append({'ids':sid.tolist(),'labels':y.tolist(),'input_sha256':hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest(),'shape':list(x.shape)})
 repetition={};coverage={};sop_result={}
 for group in ['A0','A1','B0','B1']:
  guard();model,_=load(group);model=model.cuda().eval();initial={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};monitor=SOPMonitor(model);ref_hooks=[];ref={};reference_enabled=[True];layer_totals={name:0. for name in monitor.monitored_layers};rows=[];states=[];batch_reports=[]
  for name in monitor.monitored_layers:
   module=model.get_submodule(name)
   if not isinstance(module,(SparseConv2d,layer.Conv2d)):raise RuntimeError('unexpected monitored layer '+name)
   def hook(m,args,out,n=name):
    if not reference_enabled[0]:return
    activity=args[0];mask=m.sparse_mask() if isinstance(m,SparseConv2d) else torch.ones_like(m.weight)
    rr=count(activity,mask,m.stride,m.padding,m.dilation,m.groups);ref.setdefault(n,[]).append(rr)
   ref_hooks.append(module.register_forward_hook(hook))
  try:
   for bi,(x,y,sid) in enumerate(batches):
    guard();x=x.cuda();y=y.cuda();states.append({'before':reset_proof(model)});monitor.clear_recorded_data();ref.clear()
    with torch.no_grad():z=model(x)
    finite=require_finite({'time_logits':z,'mean_logits':z.mean(0)});loss=F.cross_entropy(z.mean(0),y,reduction='none');require_finite({'per_sample_ce':loss});left=z.detach().cpu().clone();left_mean=z.mean(0).detach().cpu().clone();states[-1]['after_first_reset']=reset_proof(model)
    if set(ref)!=set(monitor.monitored_layers):raise RuntimeError('reference layer coverage')
    lr={}
    for name in monitor.monitored_layers:
     actual=sum(float(v.item()) for v in monitor[name]);rr=ref[name]
     if not rr:raise RuntimeError('missing reference records')
     expected_sop=sum(x['total'] for x in rr);difference=abs(actual-expected_sop);tol=.01+1e-6*abs(expected_sop)
     if difference>tol:raise AssertionError('SOP mismatch '+name)
     lr[name]={'actual':actual,'reference':expected_sop,'abs_error':difference,'tolerance':tol,'count_units':'theoretical input spikes x effective connections','details':rr};layer_totals[name]+=actual
    rows.extend({'sample_id':int(i),'correct':int(p==t),'ce':float(c)} for i,p,t,c in zip(sid.tolist(),z.mean(0).argmax(1).cpu().tolist(),y.cpu().tolist(),loss.cpu().tolist()));batch_reports.append({'batch_size':len(sid),'finite':finite,'layers':lr})
    monitor.disable();reference_enabled[0]=False;ref.clear()
    with torch.no_grad():again=model(x)
    require_finite({'repeat_time':again,'repeat_mean':again.mean(0)});equal=bool(torch.equal(left,again.cpu()) and torch.equal(left_mean,again.mean(0).cpu()));states[-1]['after_repeat_reset']=reset_proof(model)
    if not equal:raise AssertionError('same batch repeat mismatch '+group)
    states[-1]['exact']=equal;monitor.enable();reference_enabled[0]=True
   if any(not torch.equal(v,model.state_dict()[k].detach().cpu()) for k,v in initial.items()):raise AssertionError('persistent state changed '+group)
   m=aggregate(rows,ids,[64,20],layer_totals,[64,20]);manual={'accuracy':sum(r['correct'] for r in rows)/84,'CE':sum(r['ce'] for r in rows)/84,'SOP_sample_weighted':sum(layer_totals.values())/84};assert all(abs(m[k]-v)<1e-10 for k,v in manual.items())
   repetition[group]={'input':inputs,'batches':states,'persistent_state_equal':True,'num_samples':84};coverage[group]={'ids':ids,'batch_sizes':[64,20],'aggregate':m,'independent_cpu_aggregate':manual};sop_result[group]={'monitored_layers':list(monitor.monitored_layers),'batches':batch_reports,'layer_totals':layer_totals,'SOP_sample_weighted':m['SOP_sample_weighted'],'SOP_author':m['SOP_author']}
  finally:
   monitor.remove_hooks()
   for h in ref_hooks:h.remove()
   functional.reset_net(model)
  del model;torch.cuda.empty_cache()
 emit('fp32_same_batch_repeatability_and_reset',repetition);emit('fixed_partition_sample_coverage_and_weighted_aggregation',coverage);emit('sop_fixed_activity_counting_correctness',sop_result)
