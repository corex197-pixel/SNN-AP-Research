"""Independently re-read fixed contract, numerical evidence, checkpoints and code identities."""
import os,sys,json,hashlib,csv,io,math,resource,time,subprocess
from pathlib import Path
import output
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);sys.path[:0]=[str(ROOT/'experiments/ROUND-030'),str(ROOT/'experiments/ROUND-027')]
import numpy as np,torch
import verifier,recovery_audit
E=ROOT/'experiments/EXP-032';start=time.monotonic();cpu=resource.getrusage(resource.RUSAGE_SELF);contract=verifier.contract();source=E/'source_identity_manifest.json';source_sha=verifier.filehash(source);manifest=json.loads(source.read_text());identity=json.loads((output.path('source_identity_attestation.json')).read_text());errors=[]
# The source identity attestation is bound to a Git commit predating all tests, not HEAD.
try:
 blob=subprocess.check_output(['git','show',identity['manifest_commit']+':experiments/EXP-032/source_identity_manifest.json'],cwd=ROOT);assert hashlib.sha256(blob).hexdigest()==source_sha==identity['source_manifest_sha256'];assert manifest['code_commit']==identity['code_commit']
except Exception as e:errors.append('source_attestation:'+repr(e))
index={};records=[]
for item in contract['checks']:
 cid=item['contract_id'];path=item['required_evidence_files'][0];f=ROOT/path
 if not f.is_file():continue
 data=f.read_bytes();index[path]=hashlib.sha256(data).hexdigest();e=json.loads(data);records.append({'contract_id':cid,'target_groups':e.get('target_groups'),'actual_sample_count':e.get('actual_sample_count'),'actual_input_ids_sha256':e.get('actual_input_ids_sha256'),'source_manifest_sha256':e.get('source_manifest_sha256'),'actual_exit_code':e.get('actual_exit_code'),'status':'PASSED' if e.get('actual_exit_code')==0 else 'FAILED'})
raw_manifest_path=E/'raw_artifact_manifest.json'
if raw_manifest_path.exists():
 for path,record in json.loads(raw_manifest_path.read_text()).items():
  p=ROOT/path
  if not p.is_file():errors.append('raw_missing:'+path);continue
  actual=verifier.filehash(p);index[path]=actual
  if actual!=record['sha256']:errors.append('raw_hash_mismatch:'+path)
else:errors.append('raw_artifact_manifest_missing')
errors+=verifier.validate_records(contract,records,index,verifier.disk_reader,manifest,source_sha)
# Recompute real temporal identities and the damage weights directly from retained raw tensors.
try:
 p=E/'models/evidence/temporal.npz';arr=np.load(p);zt=arr['teacher_logits'].astype(np.float64);zp=arr['P0_logits'].astype(np.float64);st=arr['teacher_spikes'][:,:,:,0,0].astype(np.float64);a=arr['A'];b=arr['b'];delete=arr['deleted'];labels=arr['labels'];recon=st@a.T+b;damage=st[:,:,delete]@a[:,delete].T
 def norm(x,y):return np.max(np.abs(x-y))/max(1.,np.max(np.abs(y)))
 actual={'B04':float(norm(recon,zt)),'B05':float(norm(damage,zt-zp))};idx=np.broadcast_to(labels[None,:,None],(4,len(labels),1));masked=zt.copy();np.put_along_axis(masked,idx,-np.inf,axis=2);j=masked.argmax(2);get=lambda z,k:np.take_along_axis(z,k[:,:,None],axis=2)[:,:,0];truth=np.broadcast_to(labels,(4,len(labels)));mt=get(zt,truth)-get(zt,j);mp=get(zp,truth)-get(zp,j);ed=get(damage,truth)-get(damage,j);actual['B06']=float(norm(mt-mp,ed));actual['B07']=int(np.count_nonzero(arr['teacher_kept']!=arr['P0_spikes']));d=(mt>0)*np.maximum(mt-mp,0);den=d.sum(0,keepdims=True);w=np.where(den>0,.5+2*d/np.where(den>0,den,1.),1.);stored=arr['weights'];actual.update(B12_min=float(w.min()),B12_max=float(w.max()),B12_mean_error=float(np.max(np.abs(w.mean(0)-1))),B18_nonuniform=float(np.mean(np.ptp(w,axis=0)>1e-6)),B18_shift_different=int(np.count_nonzero(w!=np.roll(w,-1,axis=0))),weights_vs_saved_max=float(np.max(np.abs(w-stored))))
 if any(actual[k]>1e-5 for k in ('B04','B05','B06')) or actual['B07']!=0 or actual['B12_min']<.5-1e-6 or actual['B12_max']>2.5+1e-6 or actual['B12_mean_error']>1e-6 or actual['B18_nonuniform']<.1 or actual['B18_shift_different']<=0 or actual['weights_vs_saved_max']>1e-5:errors.append('independent_temporal_numerics')
except Exception as e:actual={};errors.append('independent_temporal_exception:'+repr(e))
# Independently inspect saved temporary optimizer states, frozen features and nonzero gradients.
try:
 parent=torch.load(ROOT/'experiments/EXP-026/models/75-R1.pth',map_location='cpu',weights_only=False)['state_dict'];actual_candidates={}
 for g in ['K0','K1','K2','K3','M6']:
  root=E/'models/evidence'/g;original=torch.load(root/'original.pth',map_location='cpu',weights_only=False);restored=torch.load(root/'restored.pth',map_location='cpu',weights_only=False);cont=torch.load(root/'continuous.pth',map_location='cpu',weights_only=False);resumed=torch.load(root/'resumed.pth',map_location='cpu',weights_only=False);delta=[n for n,v in parent.items() if n not in ('fc2.weight','fc2.bias') and not torch.equal(v,original['model'][n])];grad=original['gradients'];ok=not delta and bool(grad) and all(torch.isfinite(v).all() for v in grad.values()) and any((v!=0).any() for v in grad.values()) and recovery_audit.exact(original['optimizer'],restored['optimizer']) and recovery_audit.exact(cont,resumed);actual_candidates[g]={'frozen_tensor_differences':delta,'gradient_tensors':list(grad),'optimizer_exact':recovery_audit.exact(original['optimizer'],restored['optimizer']),'continuous_resumed_exact':recovery_audit.exact(cont,resumed),'passed':bool(ok)}
  if not ok:errors.append('independent_candidate:'+g)
except Exception as e:actual_candidates={};errors.append('independent_candidate_exception:'+repr(e))
# Compare momentum audit CSV with actual tensor hashes, shape and dtype for every group/parameter.
try:
 rows=list(csv.DictReader((output.path('optimizer_momentum_tensor_audit.csv')).open()));assert len(rows)==10
 for row in rows:
  g=row['group'];orig=torch.load(E/'models/evidence'/g/'original.pth',map_location='cpu',weights_only=False);rst=torch.load(E/'models/evidence'/g/'restored.pth',map_location='cpu',weights_only=False);param_idx=0 if row['parameter']=='fc2.weight' else 1;a=orig['optimizer']['state'][param_idx]['momentum_buffer'];b=rst['optimizer']['state'][param_idx]['momentum_buffer'];h=lambda t:hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest();assert h(a)==row['original_sha256'] and h(b)==row['restored_sha256'] and list(a.shape)==json.loads(row['shape']) and str(a.dtype)==row['dtype'] and recovery_audit.exact(a,b)
except Exception as e:errors.append('independent_momentum_table:'+repr(e))
# Repair-specific evidence is independently checked before any candidate lock is written.
try:
 rows=list(csv.DictReader((output.path('gpu_storage_audit.csv')).open()));assert len(rows)==10 and all(r['shared_storage']=='False' and r['device'].startswith('cuda') for r in rows)
 protection=json.loads(output.path('restored_branch_protection.json').read_text());gradients=json.loads(output.path('next_update_gradient_manifest.json').read_text())
 for g in ['K0','K1','K2','K3','M6']:
  assert protection[g]['untouched_before_restored_update'] and protection[g]['model_and_momentum_storage_disjoint'] and gradients[g]['exact'] and gradients[g]['amp_A']==gradients[g]['amp_B']
  f=output.path('models/evidence/'+g+'/next_gradients.pth');raw=torch.load(f,map_location='cpu',weights_only=False);assert recovery_audit.exact(raw['original'],raw['restored'])
  for n,v in raw['original'].items():assert hashlib.sha256(v.contiguous().numpy().tobytes()).hexdigest()==gradients[g]['gradients'][n]['original_sha256']==gradients[g]['gradients'][n]['restored_sha256']
 hist=json.loads(output.path('historical_directory_audit.json').read_text());assert hist['unchanged']
except Exception as e:errors.append('repair_specific_evidence:'+repr(e))
(output.path('evidence_index.json')).write_text(json.dumps(index,indent=2,sort_keys=True)+'\n');report={'status':'PASSED' if not errors else 'FAILED','errors':errors,'contract_sha256':verifier.CONTRACT_SHA,'contract_commit':'e2286575b29d851330c6b64642ddc7278166be85','source_manifest_sha256':source_sha,'source_manifest_commit':identity['manifest_commit'],'required_count':len(contract['checks']),'records_count':len(records),'independently_recomputed_temporal':actual,'independently_checked_candidates':actual_candidates,'formal_training_authorized':False,'formal_evaluation_authorized':False};(output.path('independent_contract_verification.json')).write_text(json.dumps(report,indent=2)+'\n')
with (output.path('admission_coverage_matrix.csv')).open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['contract_id','stage','target_groups','expected_sample_count','expected_input_ids_sha256','evidence_file','actual_sample_count','actual_input_ids_sha256','evidence_sha256','contract_source','required_assertions','function','status'],lineterminator='\n');w.writeheader()
 for item in contract['checks']:
  cid=item['contract_id'];r=next((x for x in records if x['contract_id']==cid),None);fpath=item['required_evidence_files'][0];w.writerow({'contract_id':cid,'stage':item['stage'],'target_groups':json.dumps(item['target_groups']),'expected_sample_count':item['expected_sample_count'],'expected_input_ids_sha256':item['expected_input_ids_sha256'],'evidence_file':fpath,'actual_sample_count':r['actual_sample_count'] if r else 'NA','actual_input_ids_sha256':r['actual_input_ids_sha256'] if r else 'NA','evidence_sha256':index.get(fpath,'NA'),'contract_source':item['source_protocol'],'required_assertions':json.dumps(item['required_assertions']),'function':'cpu_preflight.run' if item['stage']=='CPU' else 'gpu_preflight.run','status':'MISSING' if not r else 'FAILED' if any(':'+cid in e for e in errors) else 'VERIFIED'})
(output.path('protocol_requirement_traceability.csv')).write_text((output.path('admission_coverage_matrix.csv')).read_text())
if not errors:
 lock={'kind':'CANDIDATE_TRAINING_ADMISSION','contract_sha256':verifier.CONTRACT_SHA,'contract_commit':report['contract_commit'],'source_manifest_sha256':source_sha,'source_manifest_commit':identity['manifest_commit'],'evidence_index_sha256':verifier.filehash(output.path('evidence_index.json')),'independent_verification_sha256':verifier.filehash(output.path('independent_contract_verification.json')),'formal_training_authorized':False,'formal_training_started':False,'independent_review':'PENDING','run_id':'EXP-032-GPU-001','parent_model_sha256':{'B0':'cd6e151efe68ee77ef57ce474d0e83737321f271d4bace1ef8809013a66ae60d','P0':'95073e1c9b3731a792fc72d596b3fa1c96b86989b328241b00bb663020c80958'},'data_split_sha256':'69dccfe992236766aea575a0a66495802ca889ca329d61f51e8de3c1ab7f3165','formal_evaluation_authorized':False,'required_contract_ids':[x['contract_id'] for x in contract['checks']]};(output.path('candidate_training_admission_lock.json')).write_text(json.dumps(lock,indent=2)+'\n')
(output.path('status.json')).write_text(json.dumps({'execution_status':'PREFLIGHT_COMPLETED' if not errors else 'PREFLIGHT_FAILED','admission_status':'PENDING_INDEPENDENT_REVIEW' if not errors else 'BLOCKED','formal_training_authorized':False,'formal_training_started':False,'formal_validation_read':False,'independent_errors':errors},indent=2)+'\n');end=resource.getrusage(resource.RUSAGE_SELF);(output.path('independent_verify_resource.json')).write_text(json.dumps({'wall_seconds':time.monotonic()-start,'CPU_self_seconds_after_import':end.ru_utime-cpu.ru_utime+end.ru_stime-cpu.ru_stime},indent=2)+'\n');print(report['status'],len(records),'errors',errors,flush=True)
if errors:sys.exit(1)
