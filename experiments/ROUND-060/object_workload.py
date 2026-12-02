"""Prospective object calculations. Called only by independently authorized confined entry."""
import json,torch,hashlib,importlib.util
from pathlib import Path
from torch.utils.data import DataLoader,Subset
from spikingjelly.activation_based import functional
from data_map import positions
from model_loader import load,sha
from candidate_loader import load_c1
from screen_workload import load_c2
from compact import keep_indices,input_indices,verify
from models.submodules.layers import SparseNeuron
_root=Path(__file__).resolve().parents[2]
_spec=importlib.util.spec_from_file_location('round054_object_workload_inherited',_root/'experiments/ROUND-054/object_workload.py')
_inherited=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_inherited)
output,sop,state,verify_post_sop,save=(_inherited.output,_inherited.sop,_inherited.state,_inherited.verify_post_sop,_inherited.save)
from prospective import reset_proof
_spec2=importlib.util.spec_from_file_location('round060_numeric_core',_root/'experiments/ROUND-060/core.py')
_numeric=importlib.util.module_from_spec(_spec2);_spec2.loader.exec_module(_numeric)
_spec3=importlib.util.spec_from_file_location('round060_historical_activity',_root/'experiments/ROUND-060/historical_activity.py')
_historical=importlib.util.module_from_spec(_spec3);_spec3.loader.exec_module(_historical)
effective,reference_conv,disclose=(_numeric.effective,_numeric.reference_conv,_numeric.disclose)
R=Path(__file__).resolve().parents[2]
C2=R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001/C2.pth'
C2_SHA='102773611cc5608f3f80aaec8bc718d2e313191d5df9daf034126e2156c23ed1'

def persist_second_batch(out,group,ids,input_sha256,upstream_equal,refs,upstream_observation=None):
 evidence={'group':group,'batch_index':1,'ids':[int(v) for v in ids],'input_sha256':input_sha256,'upstream_equal':bool(upstream_equal),'upstream_observation':upstream_observation,'operators':dict(refs)}
 save(Path(out)/(group+'-batch-01-operators.json'),evidence)
 if not upstream_equal:raise ValueError('upstream mismatch')
 if set(refs)!={'conv5','fc1'} or not all(len(v)==2 and all(z['equal'] for z in v) for v in refs.values()):raise ValueError('same-shape operator mismatch')
 return evidence

def run(dataset,plan,out,models,guard,emit):
 out=Path(out);before={g:sha(models[g]['path']) for g in ['B0','B1','B2']};before['C1']=sha(models['C1_path']);before['C2']=sha(C2);historical=json.loads((R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001/candidate_models.json').read_text());activity=json.loads((R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001/C2_activity.json').read_text())
 validate_activity=_historical.validate_activity
 if sha(C2)!=C2_SHA or historical['C2_sha256']!=C2_SHA:raise ValueError('historical C2 identity mismatch')
 validate_activity(activity,historical,plan['D_cal'])
 parent,_=load('B1');c1,a1=load_c1(models['C1_path'],models['C1_sha256']);c2=load_c2(C2,C2_SHA);models_list=[('C1',c1,models['C1_deleted'],a1),('C2',c2,historical['C2_deleted'],None)];parent=parent.cuda().eval();p0=state(parent);results={}
 for group,candidate,deleted,audit in models_list:
  candidate=candidate.cuda().eval();initial=state(candidate);keep=keep_indices(deleted);inputs=input_indices(keep);audit=audit or verify(parent,candidate,keep.cuda(),inputs.cuda());kw=keep.to('cuda');iw=inputs.to('cuda')
  if not audit['passed'] or audit['parameter_count']!=18754372:raise ValueError('physical slices invalid')
  if candidate.training or parent.training or candidate.T!=4 or any(x.dtype!=torch.float32 for x in candidate.parameters()) or any(x.dtype!=torch.float32 for x in parent.parameters()):raise ValueError('runtime model precision or mode mismatch')
  neuron_cfg={}
  for n,mod in candidate.named_modules():
   if isinstance(mod,SparseNeuron):
    prior=parent.get_submodule(n);fields=('tau','decay_input','v_threshold','v_reset','step_mode','backend');actual={k:getattr(mod.activation,k,None) for k in fields};original={k:getattr(prior.activation,k,None) for k in fields}
    if actual!=original:raise ValueError('neuron configuration mismatch '+n)
    neuron_cfg[n]=actual
  if not neuron_cfg:raise ValueError('missing neuron configuration')
  for name,ix,axis in [('conv5',kw,0),('fc1',iw,1)]:
   p=parent.get_submodule(name);q=candidate.get_submodule(name);pw=effective(p.weight,p.threshold).index_select(axis,ix);qw=effective(q.weight,q.threshold)
   if not torch.equal(pw,qw) or not torch.equal(pw!=0,qw!=0):raise ValueError('effective weight or mask mismatch '+name)
   if any(getattr(p,k)!=getattr(q,k) for k in ['kernel_size','stride','padding','dilation','groups','padding_mode']):raise ValueError('operator config mismatch '+name)
  batches=[];second_batch_evidence=None;loader=DataLoader(Subset(dataset,positions(dataset.ds.ids,plan['D_cal'])),batch_size=64,shuffle=False,drop_last=False,num_workers=4)
  for j,(x,y,ids) in enumerate(loader):
   guard();x=x.cuda();parent_up=[];candidate_up=[];refs={};hooks=[]
   if j==1:
    hooks.append(parent.conv4.register_forward_hook(lambda m,a,z:parent_up.append(z.detach().clone())))
    hooks.append(candidate.conv4.register_forward_hook(lambda m,a,z:candidate_up.append(z.detach().clone())))
    for name in ['conv5','fc1']:
     def hook(mod,args,z,n=name):
      p=parent.get_submodule(n);inp=args[0];ref=reference_conv(inp,p.weight,p.threshold,p.bias,mod.stride,mod.padding,mod.dilation,mod.groups,output_indices=kw if n=='conv5' else None,input_indices=iw if n=='fc1' else None);refs.setdefault(n,[]).append({'equal':bool(torch.equal(z,ref)),'max_abs':float((z-ref).abs().max()),'input_sha256':hashlib.sha256(inp.detach().contiguous().cpu().numpy().tobytes()).hexdigest(),'input_shape':list(inp.shape),'dtype':str(inp.dtype),'stride':list(mod.stride),'padding':list(mod.padding),'dilation':list(mod.dilation),'groups':mod.groups})
     hooks.append(candidate.get_submodule(name).register_forward_hook(hook))
   try:
    z,a,b=output(parent,x,deleted);zz,aa,bb=output(candidate,x);again,aaa,bbb=output(candidate,x)
   finally:
    for h in hooks:h.remove()
   if j==1:
    upstream_equal=len(parent_up)==1 and len(candidate_up)==2 and all(torch.equal(parent_up[0],value) for value in candidate_up)
    upstream_observation={'parent_calls':len(parent_up),'candidate_calls':len(candidate_up),'comparison':'torch.equal','parent_shapes':[list(v.shape) for v in parent_up],'candidate_shapes':[list(v.shape) for v in candidate_up],'finite':None,'max_abs':None}
    if len(parent_up)==1 and len(candidate_up)==2 and all(v.shape==parent_up[0].shape for v in candidate_up):
     upstream_observation['finite']=bool(torch.isfinite(parent_up[0]).all() and all(torch.isfinite(v).all() for v in candidate_up));upstream_observation['max_abs']=max(float((parent_up[0]-v).abs().max()) for v in candidate_up) if upstream_observation['finite'] else None
    second_batch_evidence=persist_second_batch(out,group,ids,hashlib.sha256(x.detach().contiguous().cpu().numpy().tobytes()).hexdigest(),upstream_equal,refs,upstream_observation)
   if not torch.equal(zz,again) or not torch.equal(aa,aaa) or not torch.equal(bb,bbb):raise ValueError('same shape repeat mismatch')
   row={'ids':[int(v) for v in ids],'batch_size':len(ids),**disclose(z,zz,a[:,:,keep],aa,b,bb)};save(out/(group+'-batch-%02d.json'%j),row);batches.append(row)
  if [x['batch_size'] for x in batches]!=[64]*8 or [i for row in batches for i in row['ids']]!=plan['D_cal']:raise ValueError('D_cal order or coverage mismatch')
  reset=reset_proof(candidate);(out/group).mkdir(exist_ok=False);sb=list(DataLoader(Subset(dataset,positions(dataset.ds.ids,plan['D_cal'][:84])),batch_size=64,shuffle=False,num_workers=4));s=sop(candidate,sb,guard,out/group);verify_post_sop(candidate,parent,initial,p0)
  results[group]={'audit':audit,'cross_structure_batches':batches,'reference':second_batch_evidence,'reset':reset,'sop':s,'neuron_configuration':neuron_cfg,'weighted_prediction_changes':sum(x['prediction_changes'] for x in batches)/512,'sample_weighted_time_max_abs':sum(x['sample_time_max_sum'] for x in batches)/512,'sample_weighted_mean_max_abs':sum(x['sample_mean_max_sum'] for x in batches)/512,'activation5_mismatch_ratio':sum(x['activation5_mismatches'] for x in batches)/sum(x['activation5_elements'] for x in batches),'activation_fc1_mismatch_ratio':sum(x['activation_fc1_mismatches'] for x in batches)/sum(x['activation_fc1_elements'] for x in batches)}
 parent_reset=reset_proof(parent)
 after={g:sha(models[g]['path']) for g in ['B0','B1','B2']};after['C1']=sha(models['C1_path']);after['C2']=sha(C2)
 if before!=after:raise ValueError('fixed model file changed')
 emit('fixed_identities_history_protection',{'before':before,'after':after,'C2_activity_file':sha(R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001/C2_activity.json'),'candidate_manifest_file':sha(R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001/candidate_models.json')})
 emit('physical_slices_buffers_effective_weights_masks_and_indices',{'C1':results['C1']['audit'],'C2':results['C2']['audit'],'effective_weights_and_masks_exact':True,'fc1_indices_per_retained_channel':64})
 emit('structure_neuron_configuration_and_references',{'C1':results['C1']['neuron_configuration'],'C2':results['C2']['neuron_configuration'],'references':{g:results[g]['audit']['refs'] for g in results}})
 emit('same_shape_conv5_fc1_independent_reference_exact_batch_01',{g:results[g]['reference'] for g in results})
 emit('upstream_same_batch_exact_batch_01',{g:results[g]['reference'] for g in results})
 emit('same_model_logits_and_spikes_repeatability_reset',{g:{'batch_ids':[x['ids'] for x in results[g]['cross_structure_batches']],'repeated_equal':True,'reset':results[g]['reset'],'parent_reset':parent_reset} for g in results})
 emit('fp32_finite_binary_state_and_zero_manual_updates',{'models_fp32_eval':True,'binary_and_finite_spikes_checked':True,'parent_and_candidates_state_unchanged':True,'manual_sparse_updates':'FORBIDDEN_BY_WORKER'})
 emit('cross_structure_512_disclosure',{g:{'batches':results[g]['cross_structure_batches'],'weighted_prediction_changes':results[g]['weighted_prediction_changes'],'sample_weighted_time_max_abs':results[g]['sample_weighted_time_max_abs'],'sample_weighted_mean_max_abs':results[g]['sample_weighted_mean_max_abs'],'activation5_mismatch_ratio':results[g]['activation5_mismatch_ratio'],'activation_fc1_mismatch_ratio':results[g]['activation_fc1_mismatch_ratio']} for g in results})
 emit('sop_reference_C1_C2_64_20',{g:results[g]['sop'] for g in results})
 save(out/'prospective_results.json',{'status':'OBJECT_CALCULATION_COMPLETED_PENDING_SUPERVISION','groups':results,'historical_objects_001':'FAILED','old_contract_never_retroactively_passes':True})
 return {'status':'OBJECT_CALCULATION_COMPLETED_PENDING_SUPERVISION'}
