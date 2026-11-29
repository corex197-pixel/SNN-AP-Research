"""Stage A CPU: hand algebra, independent formula checks, actual-entry negatives."""
import os,sys,json,math,hashlib,copy,time,traceback,resource,io
from unittest.mock import patch
from pathlib import Path
import output
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);sys.path[:0]=[str(ROOT/'experiments/ROUND-030'),str(ROOT/'experiments/ROUND-027')]
import numpy as np,torch
import common as C,synthetic_readout,recovery_audit,verifier,formal_entry,evidence
E=ROOT/'experiments/EXP-032';SM=E/'source_identity_manifest.json';source_sha=verifier.filehash(SM);cfg=json.loads((output.path('config.json')).read_text());dh=cfg['D_grad_sha256'];bh='d6a2a69cb6b00d60f5f449c0c8a9ffdd3dbdaff0073d0e6e0deca9ddc6d61213';contract=verifier.contract();req={x['contract_id']:x for x in contract['checks']};b=resource.getrusage(resource.RUSAGE_SELF);ts=time.monotonic();created=[]
def emit(cid,groups,count,ids,shapes,metrics,details=None):
 r=evidence.dump(cid,groups,count,ids,shapes,metrics,source_sha,details);created.append(cid);return r

def run():
 spl=json.loads(C.SPL.read_text());dg=C.DGRAD;ds=set(dg)<=set(spl['train']) and not(set(spl['train'])&set(spl['validation'])) and not(set(spl['diagnostic'])&(set(spl['train'])|set(spl['validation']))) and len(set(dg))==512;emit('A03',['ALL'],len(dg),C.idhash(dg),{},{'split_sha256':C.sha(C.SPL),'train_count':len(spl['train']),'validation_count':len(spl['validation']),'disjoint':bool(ds)},{'D_grad_actual_sha256':C.idhash(dg)})
 lrs=[cfg['learning_rate']*(1+math.cos(math.pi*i/cfg['epochs']))/2 for i in range(cfg['epochs'])];emit('A06',['K0','K1','K2','K3','M6'],0,None,{},{'seed':cfg['seed'],'batch':cfg['batch'],'epochs':cfg['epochs'],'momentum':cfg['momentum'],'weight_decay':cfg['weight_decay'],'rho':cfg['rho'],'beta':cfg['beta'],'tau':cfg['tau'],'lr_sequence':lrs},{'formula':'0.01*(1+cos(pi*i/5))/2; i=0..4'})
 h=synthetic_readout.check();
 for cid,key in [('B01','R127_teacher'),('B02','R128_difference'),('B03','R129_deleted')]:emit(cid,['B0','P0'],0,None,{'spikes':list(np.asarray(h['inputs']['spikes']).shape),'A':list(np.asarray(h['inputs']['A']).shape)},{'max_error':h['absolute_errors'][key]},{'hand_input':h['inputs'],'hand_expected':h['expected'],'computed':h['actual'],'all_errors':h['absolute_errors']})
 z=torch.zeros(4,3,10);y=torch.zeros(3,dtype=torch.long);z[:,:,0]=1.;p=z.clone();p[2,1,0]-=2.;p[:,2,0]-=1.;d,w,_,_,_=C.weights(z,p,y);wrong=z.clone();wrong[1,1,0]=-1.;dw,*_=C.weights(wrong,p,y);_,w0,*_=C.weights(z,p,y,0.)
 mapping={'B08':('zero_fallback',torch.equal(w[:,0],torch.ones(4))),'B09':('single_damage',torch.equal(w[:,1],torch.tensor([.5,.5,2.5,.5]))),'B10':('equal_damage',torch.equal(w[:,2],torch.ones(4))),'B11':('wrong_teacher_zero',float(dw[1,1])==0.),'B13':('rho0_uniform',torch.equal(w0,torch.ones_like(w0))),'B14':('cyclic_shift_multiset',torch.equal(w.sort(0).values,w.roll(-1,0).sort(0).values))}
 for cid,(name,passed) in mapping.items():emit(cid,['ALL'],0,None,{},{name:bool(passed)},{'damage':d.tolist(),'weights':w.tolist()})
 torch.manual_seed(7);t=torch.randn(4,3,10);q=torch.randn(4,3,10);lab=torch.tensor([0,1,2]);pr=torch.randn(4,3,10);same=[]
 for g in ['K1','K2','K3','M6']:
  _,_,kd,*_=C.losses(g,t,lab,t,pr);same.append(abs(float(kd)))
 emit('B15',['K1','K2','K3','M6'],0,None,{},{'max_abs_kd':max(same)},{'per_group':same})
 at=t.double().numpy();aq=q.double().numpy();ap=pr.double().numpy();yy=lab.numpy();idx=np.broadcast_to(yy[None,:,None],(4,3,1));masked=at.copy();np.put_along_axis(masked,idx,-np.inf,axis=2);comp=np.argmax(masked,axis=2);get=lambda a,k:np.take_along_axis(a,k[:,:,None],axis=2)[:,:,0];correct=get(at,np.broadcast_to(yy,(4,3)));dm=(correct-get(at,comp)>0)*np.maximum((correct-get(at,comp))-(get(ap,np.broadcast_to(yy,(4,3)))-get(ap,comp)),0);den=dm.sum(0,keepdims=True);wn=np.where(den>0,.5+2*dm/np.where(den>0,den,1),1.)
 def logsoft(a):
  m=a.max(-1,keepdims=True);return a-m-np.log(np.exp(a-m).sum(-1,keepdims=True))
 lt=logsoft(at/4);ls=logsoft(aq/4);kl=(np.exp(lt)*(lt-ls)).sum(-1);lm=logsoft(at.mean(0)/4);sm=logsoft(aq.mean(0)/4);ref={'K1':16*np.mean((np.exp(lm)*(lm-sm)).sum(-1)),'K2':16*np.mean(kl),'K3':16*np.mean(np.roll(wn,-1,axis=0)*kl),'M6':16*np.mean(wn*kl)};errs={};actual={}
 for g in ref:
  _,_,kd,*_=C.losses(g,q,lab,t,pr);actual[g]=float(kd);errs[g+'_abs_error']=abs(actual[g]-float(ref[g]))
 emit('B16',['K1','K2','K3','M6'],0,None,{},errs,{'independent_numpy_FP64_reference':ref,'actual_FP32':actual,'random_seed':7})
 # Full synthetic fixtures exercise the same public formal_entry.run used by formal callers.
 fake_src={'sources':[{'path':'experiments/ROUND-030/verifier.py','sha256':verifier.filehash(ROOT/'experiments/ROUND-030/verifier.py'),'git_blob':None}]};sh='fixture-source-sha';records=[];blobs={};idxs={}
 for x in contract['checks']:
  metrics={rule['field']:(rule['value'] if rule['op'] in ('eq','finite_ge') else 0.) for rule in x['required_assertions']};ev={'contract_id':x['contract_id'],'target_groups':x['target_groups'],'actual_sample_count':x['expected_sample_count'],'actual_input_ids_sha256':x['expected_input_ids_sha256'],'tensor_shapes':x['required_tensor_shapes'],'metrics':metrics,'source_manifest_sha256':sh,'actual_exit_code':0};path=x['required_evidence_files'][0];blobs[path]=json.dumps(ev).encode();idxs[path]=hashlib.sha256(blobs[path]).hexdigest();records.append({'contract_id':x['contract_id'],'target_groups':x['target_groups'],'actual_sample_count':x['expected_sample_count'],'actual_input_ids_sha256':x['expected_input_ids_sha256'],'source_manifest_sha256':sh,'status':'PASSED','actual_exit_code':0})
 # Synthetic in-memory checkpoint fixtures include nonempty real momentum tensors.
 for g in C.NAMES:
  for name in ('original','restored','continuous','resumed'):
   obj={'group':g,'model':{'fc2.weight':torch.tensor([1.,2.])},'optimizer':{'state':{0:{'momentum_buffer':torch.tensor([.1,.2])}},'param_groups':[{'lr':.01,'params':[0]}]},'scheduler':{'last_epoch':0},'scaler':{'scale':65536.}}
   buf=io.BytesIO();torch.save(obj,buf);path='fixture/'+g+'/'+name+'.pth';blobs[path]=buf.getvalue();idxs[path]=hashlib.sha256(blobs[path]).hexdigest()
 for item in contract['checks']:
  cid=item['contract_id'];path=item['required_evidence_files'][0];ev=json.loads(blobs[path])
  if cid in ('B01','B02','B03'):ev['details']={'computed':h['actual'],'hand_expected':h['expected']}
  if cid.startswith('D'):
   group=cid.split('_',1)[1];ev['details']={name:'fixture/'+group+'/'+name+'.pth' for name in ('original','restored','continuous','resumed')}
  blobs[path]=json.dumps(ev).encode();idxs[path]=hashlib.sha256(blobs[path]).hexdigest()
 ids={g:'hash-'+g for g in C.NAMES};endpoints={g:{'model_sha256':ids[g],'forward_reload_exact':True,'completed_epochs':5,'steps_attempted':875} for g in C.NAMES};base_lock={'contract_sha256':verifier.CONTRACT_SHA,'source_manifest_sha256':sh,'endpoints':endpoints};allowed={'scope':'training','contract_sha256':verifier.CONTRACT_SHA,'independent_review':'APPROVED','explicit_user_authorization':True};results=[]
 scenarios=[r['required_assertions'][-1]['value'] for r in contract['checks'] if r['contract_id'].startswith('F')]
 def test(scenario):
  rs=copy.deepcopy(records);bb=copy.deepcopy(blobs);ii=copy.deepcopy(idxs);mm=copy.deepcopy(fake_src);lock=copy.deepcopy(base_lock);runtime=copy.deepcopy(ids);auth=copy.deepcopy(allowed);remote=True;kind='training';calls={'training_calls':0,'optimizer_formal_updates':0,'validation_loader_calls':0,'evaluation_calls':0}
  def evidence_mut(cid,field,value):
   item=req[cid];path=item['required_evidence_files'][0];obj=json.loads(bb[path]);obj['metrics'][field]=value;bb[path]=json.dumps(obj).encode();ii[path]=hashlib.sha256(bb[path]).hexdigest()
  def record(cid):return next(x for x in rs if x['contract_id']==cid)
  def remove(cid):rs[:]=[x for x in rs if x['contract_id']!=cid]
  if scenario=='missing_group':remove('C_K3')
  elif scenario=='teacher_changed':evidence_mut('A01','teacher_sha256','changed')
  elif scenario=='optimizer_scope':evidence_mut('A05','K0_scope',['bad'])
  elif scenario=='config_changed':evidence_mut('A06','beta',.6)
  elif scenario=='training_remote':remote=False
  elif scenario in ('missing_endpoint','missing_reload','endpoint_changed','training_incomplete','evaluation_remote','missing_review_authorization'):
   kind='evaluation';auth['scope']='evaluation'
   if scenario=='missing_endpoint':del lock['endpoints']['M6']
   if scenario=='missing_reload':lock['endpoints']['M6']['forward_reload_exact']=False
   if scenario=='endpoint_changed':runtime['M6']='changed'
   if scenario=='training_incomplete':lock['endpoints']['M6']['completed_epochs']=4
   if scenario=='evaluation_remote':remote=False
   if scenario=='missing_review_authorization':auth['independent_review']='MISSING'
  elif scenario in ('missing_B01','missing_B02','missing_B03'):remove(scenario[-3:])
  elif scenario=='missing_momentum':remove('D05_K0')
  elif scenario=='altered_momentum':
   path='fixture/K0/restored.pth';z=torch.load(io.BytesIO(bb[path]),map_location='cpu',weights_only=False);z['optimizer']['state'][0]['momentum_buffer'][0]+=1.;buf=io.BytesIO();torch.save(z,buf);bb[path]=buf.getvalue();ii[path]=hashlib.sha256(bb[path]).hexdigest()
  elif scenario=='joint_count_256':
   obj=record('B04');obj['actual_sample_count']=256;path=req['B04']['required_evidence_files'][0];raw=json.loads(bb[path]);raw['actual_sample_count']=256;bb[path]=json.dumps(raw).encode();ii[path]=hashlib.sha256(bb[path]).hexdigest()
  elif scenario=='same_count_wrong_ids':record('B04')['actual_input_ids_sha256']='bad'
  elif scenario=='passed_but_error':evidence_mut('B04','max_normalized_error',1.)
  elif scenario=='missing_evidence':del bb[req['B04']['required_evidence_files'][0]]
  elif scenario=='changed_evidence_hash':ii[req['B04']['required_evidence_files'][0]]='bad'
  elif scenario=='changed_source':mm['sources'][0]['sha256']='bad'
  elif scenario=='wrong_candidate':record('C_M6')['target_groups']=['K0']
  elif scenario=='old_lock':lock['contract_sha256']='old'
  elif scenario=='missing_training_authorization':auth={}
  else:raise ValueError(scenario)
  def train_action():calls['training_calls']+=1;calls['optimizer_formal_updates']+=1
  def loader():calls['validation_loader_calls']+=1
  def evaluate(x):calls['evaluation_calls']+=1
  err=None
  try:
   with patch.object(formal_entry,'human_review_authorized',return_value=True),patch.object(formal_entry,'remote_state',return_value=remote):formal_entry.run(kind,rs,ii,lambda p:bb[p],mm,sh,lock,auth,runtime,{'training':train_action,'validation_loader':loader,'evaluation':evaluate})
  except (RuntimeError,KeyError) as ex:err=str(ex)
  return {'rejected':bool(err),'scenario':scenario,**calls,'rejection_reason':err}
 # Positive controls ensure the synthetic fixture itself is accepted; callbacks are inert spies.
 positive={'training':0,'validation_loader':0,'evaluation':0}
 def pt():positive['training']+=1
 def pl():positive['validation_loader']+=1;return None
 def pe(_):positive['evaluation']+=1
 callbacks={'training':pt,'validation_loader':pl,'evaluation':pe};fake_training_auth=copy.deepcopy(allowed);fake_eval_auth=copy.deepcopy(allowed);fake_eval_auth['scope']='evaluation'
 with patch.object(formal_entry,'human_review_authorized',return_value=True),patch.object(formal_entry,'remote_state',return_value=True):
  formal_entry.run('training',records,idxs,lambda p:blobs[p],fake_src,sh,base_lock,fake_training_auth,ids,callbacks)
  formal_entry.run('evaluation',records,idxs,lambda p:blobs[p],fake_src,sh,base_lock,fake_eval_auth,ids,callbacks)
 assert positive=={'training':1,'validation_loader':1,'evaluation':1}
 neg=[]
 for i,scenario in enumerate(scenarios,1):
  m=test(scenario);neg.append(m);emit(f'F{i:02d}',['ALL'],0,None,{},{k:m[k] for k in ('rejected','scenario','training_calls','optimizer_formal_updates','validation_loader_calls','evaluation_calls')},{'rejection_reason':m['rejection_reason'],'fixture_only':True})
 (output.path('admission_negative_tests.json')).write_text(json.dumps({'tests':neg,'all_rejected':all(x['rejected'] for x in neg),'positive_controls':positive,'scope':'actual formal_entry.run with synthetic evidence, authorization and action spies'},indent=2)+'\n');(output.path('synthetic_readout_tests.json')).write_text(json.dumps(h,indent=2)+'\n');(output.path('formula_tests.json')).write_text(json.dumps({'cpu_formula_evidence_ids':['B08','B09','B10','B11','B13','B14','B15','B16'],'K1_K2_K3_M6_FP32_vs_independent_FP64_errors':errs},indent=2)+'\n');print('CPU_PREFLIGHT_COMPLETED',len(created),flush=True)
run();a=resource.getrusage(resource.RUSAGE_SELF);(output.path('cpu_preflight_resource.json')).write_text(json.dumps({'wall_seconds':time.monotonic()-ts,'CPU_self_seconds_after_import':a.ru_utime-b.ru_utime+a.ru_stime-b.ru_stime,'code_sha':C.CODE,'source_manifest_sha256':source_sha},indent=2)+'\n')
