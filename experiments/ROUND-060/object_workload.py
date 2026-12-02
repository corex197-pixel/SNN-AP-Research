"""Prospective object calculations. Called only by independently authorized confined entry."""
import json,torch
from pathlib import Path
from torch.utils.data import DataLoader,Subset
from spikingjelly.activation_based import functional
from data_map import positions
from model_loader import load,sha
from candidate_loader import load_c1
from screen_workload import load_c2
from compact import keep_indices,input_indices,verify
from object_workload import output,sop,state,verify_post_sop,save
from prospective import reset_proof
from core import effective,reference_conv,disclose
R=Path(__file__).resolve().parents[2]
C2=R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001/C2.pth'
C2_SHA='102773611cc5608f3f80aaec8bc718d2e313191d5df9daf034126e2156c23ed1'

def run(dataset,plan,out,models,guard,emit):
 raise RuntimeError('ROUND060_INCOMPLETE: production entry and admission evidence integration not validated')
 out=Path(out);historical=json.loads((R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001/candidate_models.json').read_text());activity=json.loads((R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001/C2_activity.json').read_text())
 if sha(C2)!=C2_SHA or historical['C2_sha256']!=C2_SHA or activity['ids']!=plan['D_cal'] or activity['batch_sizes']!=[64]*8:raise ValueError('historical C2 identity/activity mismatch')
 parent,_=load('B1');c1,a1=load_c1(models['C1_path'],models['C1_sha256']);c2=load_c2(C2,C2_SHA);models_list=[('C1',c1,models['C1_deleted'],a1),('C2',c2,historical['C2_deleted'],None)];parent=parent.cuda().eval();p0=state(parent);results={}
 for group,candidate,deleted,audit in models_list:
  candidate=candidate.cuda().eval();initial=state(candidate);keep=keep_indices(deleted);inputs=input_indices(keep);audit=audit or verify(parent,candidate,keep.cuda(),inputs.cuda());kw=keep.to('cuda');iw=inputs.to('cuda')
  if not audit['passed'] or audit['parameter_count']!=18754372:raise ValueError('physical slices invalid')
  for name,ix,axis in [('conv5',kw,0),('fc1',iw,1)]:
   p=parent.get_submodule(name);q=candidate.get_submodule(name);pw=effective(p.weight,p.threshold).index_select(axis,ix);qw=effective(q.weight,q.threshold)
   if not torch.equal(pw,qw) or not torch.equal(pw!=0,qw!=0):raise ValueError('effective weight or mask mismatch '+name)
   if any(getattr(p,k)!=getattr(q,k) for k in ['stride','padding','dilation','groups']):raise ValueError('operator config mismatch '+name)
  batches=[];loader=DataLoader(Subset(dataset,positions(dataset.ds.ids,plan['D_cal'])),batch_size=64,shuffle=False,drop_last=False,num_workers=4)
  for j,(x,y,ids) in enumerate(loader):
   guard();x=x.cuda();parent_up=[];candidate_up=[];refs={};hooks=[]
   if j==1:
    hooks.append(parent.conv4.register_forward_hook(lambda m,a,z:parent_up.append(z.detach().clone())))
    hooks.append(candidate.conv4.register_forward_hook(lambda m,a,z:candidate_up.append(z.detach().clone())))
    for name in ['conv5','fc1']:
     def hook(mod,args,z,n=name):
      p=parent.get_submodule(n);inp=args[0];ref=reference_conv(inp,p.weight,p.threshold,p.bias,mod.stride,mod.padding,mod.dilation,mod.groups,output_indices=kw if n=='conv5' else None,input_indices=iw if n=='fc1' else None);refs[n]={'equal':bool(torch.equal(z,ref)),'max_abs':float((z-ref).abs().max())}
     hooks.append(candidate.get_submodule(name).register_forward_hook(hook))
   try:
    z,a,b=output(parent,x,deleted);zz,aa,bb=output(candidate,x);again,aaa,bbb=output(candidate,x)
   finally:
    for h in hooks:h.remove()
   if j==1:
    if len(parent_up)!=1 or len(candidate_up)<1 or not torch.equal(parent_up[0],candidate_up[0]):raise ValueError('upstream mismatch')
    if set(refs)!={'conv5','fc1'} or not all(x['equal'] for x in refs.values()):raise ValueError('same-shape operator mismatch')
   if not torch.equal(zz,again) or not torch.equal(aa,aaa) or not torch.equal(bb,bbb):raise ValueError('same shape repeat mismatch')
   row={'ids':[int(v) for v in ids],'batch_size':len(ids),**disclose(z,zz,a[:,:,keep],aa,b,bb)};save(out/(group+'-batch-%02d.json'%j),row);batches.append(row)
  if [x['batch_size'] for x in batches]!=[64]*8 or [i for row in batches for i in row['ids']]!=plan['D_cal']:raise ValueError('D_cal order or coverage mismatch')
  reset=reset_proof(candidate);(out/group).mkdir(exist_ok=False);sb=list(DataLoader(Subset(dataset,positions(dataset.ds.ids,plan['D_cal'][:84])),batch_size=64,shuffle=False,num_workers=4));s=sop(candidate,sb,guard,out/group);verify_post_sop(candidate,parent,initial,p0)
  results[group]={'audit':audit,'cross_structure_batches':batches,'reference':refs,'reset':reset,'sop':s,'weighted_prediction_changes':sum(x['prediction_changes'] for x in batches)/512,'activation5_mismatch_ratio':sum(x['activation5_mismatches'] for x in batches)/sum(x['activation5_elements'] for x in batches),'activation_fc1_mismatch_ratio':sum(x['activation_fc1_mismatches'] for x in batches)/sum(x['activation_fc1_elements'] for x in batches)}
 save(out/'prospective_results.json',{'status':'OBJECT_CALCULATION_COMPLETED_PENDING_SUPERVISION','groups':results,'historical_objects_001':'FAILED','old_contract_never_retroactively_passes':True})
 return {'status':'OBJECT_CALCULATION_COMPLETED_PENDING_SUPERVISION'}
