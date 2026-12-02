"""Future object workload: saves all numerical observations before acceptance."""
import os,json,time,hashlib,torch
from pathlib import Path
from torch.utils.data import DataLoader,Subset
from data_map import positions
from spikingjelly.activation_based import functional
from utils.utils import SOPMonitor
from models.submodules.layers import SparseConv2d,SparseNeuron
from model_loader import load,sha
from candidate_loader import load_c1
from activity import collect_activity,build_c2_from_scores
from sop_reference import count
from prospective import reset_proof
from screen_workload import load_c2

def save(path,obj):
 with Path(path).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def state(m):return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def verify_post_sop(candidate,parent,initial,parent_initial):
 if any(not torch.equal(v,candidate.state_dict()[k].detach().cpu()) for k,v in initial.items()) or any(not torch.equal(v,parent.state_dict()[k].detach().cpu()) for k,v in parent_initial.items()):raise ValueError('persistent model state changed after SOP')
 return True
def output(model,x,deleted=None):
 cap={}
 def h5(m,args,out):
  cap['a5']=out.detach().clone()
  if deleted is not None:
   z=out.clone();z[:,:,deleted]=0;return z
 def h1(m,args,out):cap['a1']=out.detach().clone()
 hooks=[model.activation5.register_forward_hook(h5),model.activation_fc1.register_forward_hook(h1)];functional.reset_net(model)
 try:
  with torch.no_grad():z=model(x)
  return z.detach().cpu(),cap['a5'].cpu(),cap['a1'].cpu()
 finally:
  for h in hooks:h.remove()
  functional.reset_net(model)

def sop(model,batches,guard,out):
 monitor=SOPMonitor(model);hooks=[];ref={};rows=[]
 for name in monitor.monitored_layers:
  m=model.get_submodule(name)
  def h(mod,args,z,n=name):
   try:ref.setdefault(n,[]).append(count(args[0],mod.sparse_mask(),mod.stride,mod.padding,mod.dilation,mod.groups))
   except Exception as e:
    save(out/('reference-error-'+n.replace('.','_')+'.json'),{'layer':n,'error':repr(e)});raise
  if not isinstance(m,SparseConv2d):raise ValueError('unexpected monitored layer '+name)
  hooks.append(m.register_forward_hook(h))
 try:
  for j,(x,y,ids) in enumerate(batches):
   guard();functional.reset_net(model);monitor.clear_recorded_data();ref.clear()
   with torch.no_grad():z=model(x.cuda())
   layers={}
   for n in monitor.monitored_layers:
    if n not in ref:raise ValueError('missing SOP reference')
    actual=sum(float(v.item()) for v in monitor[n]);expected=sum(v['total'] for v in ref[n]);err=abs(actual-expected);tol=.01+1e-6*abs(expected);layers[n]={'actual':actual,'reference':expected,'error':err,'tolerance':tol}
   report={'batch':j,'ids':[int(x) for x in ids],'size':len(ids),'layers':layers};save(out/('sop-%02d.json'%j),report);rows.append(report)
   if any(v['error']>v['tolerance'] for v in layers.values()):raise ValueError('SOP reference mismatch')
 finally:
  monitor.remove_hooks()
  for h in hooks:h.remove()
  functional.reset_net(model)
 if [v['size'] for v in rows]!=[64,20]:raise ValueError('SOP tail partition')
 actual_weighted=sum(v['actual'] for row in rows for v in row['layers'].values())/84;reference_weighted=sum(v['reference'] for row in rows for v in row['layers'].values())/84
 if abs(actual_weighted-reference_weighted)>.01+1e-6*abs(reference_weighted):raise ValueError('weighted SOP mismatch')
 return {'batches':rows,'layers':list(monitor.monitored_layers),'sample_weighted_SOP':actual_weighted,'independent_reference_weighted_SOP':reference_weighted}

def run(dataset,plan,out,models,guard,emit):
 out=Path(out);positions(dataset.ds.ids,plan['D_cal']+plan['D_screen'])
 def loader(ids,b=64):return DataLoader(Subset(dataset,positions(dataset.ds.ids,ids)),batch_size=b,shuffle=False,drop_last=False,num_workers=4)
 before={g:sha(models[g]['path']) for g in ['B0','B1','B2']};c1sha=sha(models['C1_path']);parent,identity=load('B1');parent=parent.cuda().eval()
 if any(x.dtype!=torch.float32 for x in parent.parameters()):raise ValueError('B1 must be FP32')
 parent_initial=state(parent)
 activity=collect_activity(parent,loader(plan['D_cal']),plan['D_cal'],'cuda',guard);activity['score_order']=sorted(range(256),key=lambda i:(activity['scores'][i],i));activity['selected_order']=activity['score_order'][:16];save(out/'C2_activity.json',activity)
 if activity['batch_sizes']!=[64]*8:raise ValueError('calibration batch coverage')
 if any(not torch.equal(v,parent.state_dict()[k].detach().cpu()) for k,v in parent_initial.items()):raise ValueError('B1 state changed during activity')
 parent=parent.cpu();c2,details=build_c2_from_scores(parent,activity['scores']);c1,audit=load_c1(models['C1_path'],models['C1_sha256']);c2path=out/'C2.pth';torch.save({'group':'C2','parent_sha256':identity['sha256'],'deleted':details['deleted'],'retained':details['retained'],'fc1_input_indices':details['fc1_input_indices'],'state_dict':c2.state_dict()},c2path);c2hash=sha(c2path);c2=load_c2(c2path,c2hash)
 c1del=models['C1_deleted'];save(out/'candidate_models.json',{'C1_sha256':c1sha,'C1_deleted':c1del,'C2_path':str(c2path),'C2_sha256':c2hash,'C2_deleted':details['deleted'],'C2_slice_audit':details['slice_audit'],'C1_slice_audit':audit})
 results={};parent=parent.cuda().eval()
 for g,candidate,deleted in [('C1',c1,c1del),('C2',c2,details['deleted'])]:
  candidate=candidate.cuda().eval();
  if any(x.dtype!=torch.float32 for x in candidate.parameters()):raise ValueError('candidate must be FP32')
  initial=state(candidate);ps=state(parent);batches=[];keep=[x for x in range(256) if x not in set(deleted)]
  for j,(x,y,ids) in enumerate(loader(plan['D_cal'])):
   guard();x=x.cuda();z,a,h=output(parent,x,deleted);zc,ac,hc=output(candidate,x);again,_,_=output(candidate,x)
   finite=bool(torch.isfinite(z).all() and torch.isfinite(zc).all() and torch.isfinite(a).all() and torch.isfinite(ac).all() and torch.isfinite(h).all() and torch.isfinite(hc).all());binary=bool(((a==0)|(a==1)).all() and ((ac==0)|(ac==1)).all() and ((h==0)|(h==1)).all() and ((hc==0)|(hc==1)).all());raw=float((z-zc).abs().max()) if finite else None;norm=raw/max(1.,float(z.abs().max())) if finite else None;mean=float((z.mean(0)-zc.mean(0)).abs().max()) if finite else None;mean_norm=mean/max(1.,float(z.mean(0).abs().max())) if finite else None;mm5=int((a[:,:,keep]!=ac).sum());mm1=int((h!=hc).sum());repeat=bool(torch.equal(zc,again));obs={'group':g,'batch':j,'ids':[int(i) for i in ids],'batch_size':len(ids),'finite':finite,'binary_spikes':binary,'time_logits_max_abs':raw,'mean_logits_max_abs':mean,'normalized_mean_max':mean_norm,'normalized_time_max':norm,'activation5_mismatches':mm5,'activation_fc1_mismatches':mm1,'same_batch_exact':repeat};save(out/(g+'-batch-%02d.json'%j),obs);batches.append(obs)
   if not finite or not binary or norm>1e-5 or mean_norm>1e-5 or mm5 or mm1 or not repeat:raise ValueError('object mismatch '+g+' batch '+str(j))
  if [x['batch_size'] for x in batches]!=[64]*8 or [i for b in batches for i in b['ids']]!=plan['D_cal']:raise ValueError('object coverage mismatch')
  if any(not torch.equal(v,candidate.state_dict()[k].detach().cpu()) for k,v in initial.items()) or any(not torch.equal(v,parent.state_dict()[k].detach().cpu()) for k,v in ps.items()):raise ValueError('persistent model state changed')
  reset=reset_proof(candidate);sb=list(loader(plan['D_cal'][:84]));(out/g).mkdir(exist_ok=False);report=sop(candidate,sb,guard,out/g);verify_post_sop(candidate,parent,initial,parent_initial)
  runtime={'parameter_dtypes':sorted({str(x.dtype) for x in candidate.parameters()}),'neuron_backends':{n:str(getattr(x.activation,'backend','UNKNOWN')) for n,x in candidate.named_modules() if isinstance(x,SparseNeuron)},'persistent_state_after_sop_unchanged':True}
  results[g]={'batches':batches,'reset':reset,'sop':report,'runtime':runtime};del candidate;torch.cuda.empty_cache()
 if before!={g:sha(models[g]['path']) for g in before} or c1sha!=sha(models['C1_path']) or c2hash!=sha(c2path):raise ValueError('fixed file changed')
 emit('physical_slices_and_parameters',{'C1':audit,'C2':details['slice_audit'],'C2_sha256':c2hash})
 emit('fc1_64_index_mapping',{'C1_deleted':c1del,'C2_deleted':details['deleted'],'C1_fc1_input_count':15360,'C2_fc1_input_count':len(details['fc1_input_indices'])})
 emit('neuron_refs_reset',{'C1_refs':audit['refs'],'C2_refs':details['slice_audit']['refs'],'C1_reset':results['C1']['reset'],'C2_reset':results['C2']['reset']})
 for name in ['finite_logits_spikes','gated_vs_compact_logits','retained_activation5_and_fc1_spikes','same_batch_repeatability_reset']:
  emit(name,{'C1_batches':results['C1']['batches'],'C2_batches':results['C2']['batches']})
 emit('SOP_counting',{'C1':results['C1']['sop'],'C2':results['C2']['sop']})
 emit('fixed_model_protection',{'fixed_sha256_before_after':before,'C1_sha256':c1sha,'C2_sha256':c2hash,'persistent_state_unchanged':True,'after_sop':{g:results[g]['runtime'] for g in ['C1','C2']},'B1_after_all_forwards_unchanged':True})
 return {'status':'OBJECTS_COMPLETED','C2_sha256':c2hash,'synthetic':False}
