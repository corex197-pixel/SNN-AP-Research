"""Fail-closed validator for prospective candidate evidence; no historical lock mutation."""
import json,hashlib,math
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-002';OLD='1694f9ee22594feaf5fb6b5d41df313fb530cdee3d35ee8ddf915ffd6411a73d'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def validate(object_dir,review_file,expected_source_sha256):
 root=Path(object_dir);lock_path=root/'candidate_screening_lock.json';result_path=root/'worker_result.json';budget_path=root/'budget_finished.json';isolation_path=root/'worker_isolation.json';authorization_path=root/'authorization.json';contract=D/'object_contract.json'
 for p in [lock_path,result_path,budget_path,isolation_path,authorization_path,Path(review_file)]:
  if not p.is_file():raise PermissionError('missing actual evidence: '+p.name)
 lock=read(lock_path);result=read(result_path);budget=read(budget_path);isolation=read(isolation_path);authorization=read(authorization_path);review=read(review_file);config=read(contract);actual_contract=sha(contract)
 if actual_contract==OLD or lock.get('kind')!='ROUND060_CANDIDATE_OBJECT_ADMISSION' or lock.get('contract_sha256')!=actual_contract or lock.get('source_sha256')!=expected_source_sha256:raise PermissionError('wrong contract or source identity')
 if lock.get('valid_screening_authorization') is not False or lock.get('independent_review')!='PENDING' or lock.get('remote_sync')!='PENDING':raise PermissionError('candidate lock must remain pending')
 if lock.get('C1_sha256')!=config['C1_sha256'] or lock.get('C2_sha256')!=config['C2_sha256']:raise PermissionError('wrong candidate identity')
 for name,path in [('worker_result_sha256',result_path),('budget_sha256',budget_path),('isolation_sha256',isolation_path),('authorization_sha256',authorization_path),('runtime_sha256',root/'runtime_settings.json')]:
  if lock.get(name)!=sha(path):raise PermissionError('evidence identity mismatch '+name)
 if result.get('synthetic') is not False or result.get('result',{}).get('status')!='OBJECT_CALCULATION_COMPLETED_PENDING_SUPERVISION':raise PermissionError('synthetic or incomplete worker')
 if budget.get('exit_code')!=0 or budget.get('timeout') is not None or authorization.get('authorization')!='interactive exact challenge' or authorization.get('scope')!='EXP-036 objects':raise PermissionError('supervisor did not complete or authorize')
 runtime=read(root/'runtime_settings.json')
 if runtime.get('synthetic') is not False or runtime.get('manual_sparse_update_attempts')!=0 or runtime.get('manual_sparse_updates_forbidden') is not True or any(runtime.get(k) is not False for k in ('autocast','cudnn_tf32','matmul_tf32','cudnn_benchmark')):raise PermissionError('runtime precision or update evidence invalid')
 rows=result.get('records',[]);required=config['required_checks'];names=[x.get('name') for x in rows]
 if len(names)!=len(required) or set(names)!=set(required) or any(x.get('status')!='PASSED' or not isinstance(x.get('actual'),dict) or not x['actual'] for x in rows):raise PermissionError('required actual checks missing')
 for i,row in enumerate(rows,1):
  file=root/('check-%02d.json'%i)
  if not file.is_file() or read(file)!=row:raise PermissionError('actual check record missing or changed')
 by={x['name']:x['actual'] for x in rows};iso=by['data_isolation_4_workers']
 if iso.get('main_denials')!=isolation.get('main_denials') or iso.get('workers')!=isolation.get('workers') or len(isolation.get('main_denials',[]))!=8 or len(isolation.get('workers',{}))!=4:raise PermissionError('isolation record mismatch')
 if any(x.get('errno')!=13 for x in isolation['main_denials']) or any(len(x.get('denials',[]))!=8 or any(y.get('errno')!=13 for y in x['denials']) for x in isolation['workers'].values()):raise PermissionError('isolation denials incomplete')
 plan=read(R/'experiments/EXP-036/data_id_plan.json');disclosure=by['cross_structure_512_disclosure'];fixed=read(R/'experiments/EXP-036/fixed_parent_models.json')['models'];protection=by['fixed_identities_history_protection']
 expected_files={g:fixed[g]['sha256'] for g in ('B0','B1','B2')};expected_files.update(C1=config['C1_sha256'],C2=config['C2_sha256'])
 if protection.get('before')!=expected_files or protection.get('after')!=expected_files:raise PermissionError('model identity or history protection evidence invalid')
 for key,rel in [('C2_activity_file','C2_activity.json'),('candidate_manifest_file','candidate_models.json')]:
  if protection.get(key)!=sha(R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001'/rel):raise PermissionError('historical C2 evidence mismatch '+key)
 structural=by['physical_slices_buffers_effective_weights_masks_and_indices']
 if structural.get('effective_weights_and_masks_exact') is not True or structural.get('fc1_indices_per_retained_channel')!=64:raise PermissionError('effective weight or index evidence invalid')
 execution=by['fp32_finite_binary_state_and_zero_manual_updates']
 if any(execution.get(k) is not True for k in ('models_fp32_eval','binary_and_finite_spikes_checked','parent_and_candidates_state_unchanged')) or execution.get('manual_sparse_updates')!='FORBIDDEN_BY_WORKER':raise PermissionError('actual object execution evidence invalid')
 for group in ('C1','C2'):
  part=disclosure.get(group,{});batches=part.get('batches',[])
  if len(batches)!=8 or [b.get('batch_size') for b in batches]!=[64]*8 or [i for batch in batches for i in batch.get('ids',[])]!=plan['D_cal']:raise PermissionError('sample coverage mismatch '+group)
  for i,b in enumerate(batches):
   if not (root/(group+'-batch-%02d.json'%i)).is_file() or read(root/(group+'-batch-%02d.json'%i))!=b or b.get('original_contract_status')!='FAILED_UNCHANGED' or not isinstance(b.get('original_standard_passed'),bool):raise PermissionError('cross-structure raw record invalid')
  operator=by['same_shape_conv5_fc1_independent_reference_exact_batch_01'].get(group,{})
  if operator.get('ids')!=plan['D_cal'][64:128] or operator.get('upstream_equal') is not True or set(operator.get('operators',{}))!={'conv5','fc1'} or any(len(v)!=2 or any(z.get('equal') is not True or not z.get('input_sha256') for z in v) for v in operator['operators'].values()):raise PermissionError('actual same-shape reference incomplete '+group)
  upstream=by['upstream_same_batch_exact_batch_01'].get(group,{})
  if upstream!=operator:raise PermissionError('upstream evidence differs from operator record')
  repeats=by['same_model_logits_and_spikes_repeatability_reset'].get(group,{})
  if repeats.get('repeated_equal') is not True or repeats.get('batch_ids')!=[b['ids'] for b in batches] or not repeats.get('reset') or not all(repeats['reset'].values()):raise PermissionError('repeatability or reset evidence incomplete')
  refs=by['structure_neuron_configuration_and_references'].get('references',{}).get(group,{})
  if not refs or not all(refs.values()) or not by['structure_neuron_configuration_and_references'].get(group):raise PermissionError('neuron or reference evidence incomplete')
  p=root/(group+'-batch-01-operators.json')
  if not p.is_file() or read(p)!=operator:raise PermissionError('same-shape raw evidence mismatch')
  sop=by['sop_reference_C1_C2_64_20'].get(group,{})
  if [x.get('size') for x in sop.get('batches',[])]!=[64,20] or any(not x.get('layers') or any(not math.isfinite(v['actual']) or not math.isfinite(v['reference']) or abs(v['actual']-v['reference'])>.01+1e-6*abs(v['reference']) for v in x['layers'].values()) for x in sop['batches']):raise PermissionError('SOP evidence incomplete')
  physical=by['physical_slices_buffers_effective_weights_masks_and_indices'].get(group,{})
  if physical.get('passed') is not True or physical.get('parameter_count')!=18754372:raise PermissionError('structural evidence incomplete')
 if review.get('status')!='INDEPENDENT_REVIEW_PASSED' or review.get('lock_sha256')!=sha(lock_path) or review.get('contract_sha256')!=actual_contract or not review.get('reviewer_statement') or not review.get('review_date_utc'):raise PermissionError('independent review mismatch')
 return {'kind':'REVISED_OBJECT_EVIDENCE_VALID_PENDING_REMOTE_AND_HUMAN_AUTHORIZATION','lock_sha256':sha(lock_path),'contract_sha256':actual_contract}
