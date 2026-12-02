"""Object-only ROUND061 adapter around the existing ROUND054 supervisor."""
import sys,json,hashlib,importlib.util,math,re
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments/ROUND-054'),str(R/'experiments/ROUND-060'),str(R/'experiments/ROUND-037')]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
old=load('round061_existing_supervisor',R/'experiments/ROUND-054/supervisor.py');identity=load('round061_fixed_identity',R/'experiments/ROUND-060/supervisor.py')
I=R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-002';H=R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001';BASE=R/'experiments/EXP-036';CONTRACT=I/'object_contract.json';SOURCE=I/'source_manifest_round061_v11.json';CPU=I/'cpu_entry_round061_v11.json';REVIEW=I/'entry_review_round061.json'
old.I=I;old.CONTRACT=CONTRACT;old.SOURCE=SOURCE;old.CPU=CPU

def identities():
 # The inherited adapter validates old contracts, historical file hashes, fixed candidates and the continuation source list.
 c=old.read(CONTRACT)
 if old.sha(CONTRACT)!='412b2399e3dd748e4e4f90ccdbf04b61fdd2dc74faf4e8be061968520eb5603b' or old.sha(BASE/'runs/EXP-036-INTEGRATION-001/object_contract.json')!=c['old_contract_sha256']:raise PermissionError('contract identity mismatch')
 audit=old.read(BASE/'runs/EXP-036-DIAG-PREP-001/cpu_static_audit.json')
 for rel,item in audit['raw_files'].items():
  if old.sha(R/rel)!=item['sha256']:raise PermissionError('historical evidence mismatch '+rel)
 if old.sha(BASE/'models/C1.pth')!=c['C1_sha256'] or old.sha(H/'C2.pth')!=c['C2_sha256']:raise PermissionError('candidate identity mismatch')
 v={'contract_sha256':old.sha(CONTRACT),'C1_sha256':c['C1_sha256'],'C2_sha256':c['C2_sha256'],'prior_failed_ledger_sha256':old.sha(BASE/'runs/EXP-036-INTEGRATION-001/objects_live_ledger.json')};manifest=old.read(SOURCE)
 for item in manifest['sources']:
  p=(R/item['path']).resolve()
  if R not in p.parents or old.sha(p)!=item['sha256']:raise PermissionError('source mismatch '+item['path'])
 fixed=old.read(BASE/'fixed_parent_models.json')['models']
 for g in ('B0','B1','B2'):
  if old.sha(fixed[g]['path'])!=fixed[g]['sha256']:raise PermissionError('fixed parent mismatch '+g)
 v.update(source_sha256=old.sha(SOURCE),cpu_sha256=old.sha(CPU),config_sha256=old.sha(BASE/'config.json'),data_plan_sha256=old.sha(BASE/'data_id_plan.json'));return v

def verify_actual(out,ids):
 out=Path(out);c=old.read(CONTRACT);w=old.read(out/'worker_result.json');runtime=old.read(out/'runtime_settings.json');budget=old.read(out/'budget_finished.json');ledger=old.read(I/'objects_live_ledger.json');auth=old.read(out/'authorization.json');iso=old.read(out/'worker_isolation.json');records=w.get('records',[]);names=[r.get('name') for r in records]
 if w.get('synthetic') is not False or w.get('backend')!='run' or w.get('result',{}).get('status')!='OBJECT_CALCULATION_COMPLETED_PENDING_SUPERVISION':raise PermissionError('synthetic or incomplete object result')
 if len(records)!=len(c['required_checks']) or set(names)!=set(c['required_checks']) or any(r.get('status')!='PASSED' or not r.get('actual') for r in records):raise PermissionError('missing actual required checks')
 for i,row in enumerate(records,1):
  if old.read(out/('check-%02d.json'%i))!=row:raise PermissionError('individual object record mismatch')
 if budget.get('exit_code')!=0 or budget.get('timeout') is not None or ledger.get('state')!='FINISHED' or any(ledger.get(k)!=budget.get(k) for k in ('exit_code','timeout','gpu_wall_seconds','measured_cpu_seconds')):raise PermissionError('supervisor outcome mismatch')
 if auth.get('authorization')!='interactive exact challenge' or auth.get('scope')!='EXP-036 objects' or budget['gpu_wall_seconds']>auth['gpu_cap'] or budget['measured_cpu_seconds']>auth['cpu_cap']:raise PermissionError('authorization or budget mismatch')
 if any(auth.get('identities',{}).get(k)!=ids.get(k) for k in ('contract_sha256','source_sha256','cpu_sha256','config_sha256','data_plan_sha256','C1_sha256','C2_sha256','prior_failed_ledger_sha256')):raise PermissionError('authorization identities mismatch')
 if runtime.get('synthetic') is not False or runtime.get('manual_sparse_update_attempts')!=0 or runtime.get('manual_sparse_updates_forbidden') is not True or any(runtime.get(k) is not False for k in ('autocast','cudnn_tf32','matmul_tf32','cudnn_benchmark')):raise PermissionError('runtime settings invalid')
 by={r['name']:r['actual'] for r in records};di=by['data_isolation_4_workers']
 if di.get('main_denials')!=iso.get('main_denials') or di.get('workers')!=iso.get('workers') or len(iso.get('main_denials',[]))!=8 or len(iso.get('workers',{}))!=4 or any(x.get('errno')!=13 for x in iso['main_denials']) or any(len(x.get('denials',[]))!=8 or any(y.get('errno')!=13 for y in x['denials']) for x in iso['workers'].values()):raise PermissionError('actual isolation missing')
 fixed=old.read(BASE/'fixed_parent_models.json')['models'];expected={g:fixed[g]['sha256'] for g in ('B0','B1','B2')};expected.update(C1=c['C1_sha256'],C2=c['C2_sha256']);protect=by['fixed_identities_history_protection']
 if protect.get('before')!=expected or protect.get('after')!=expected or protect.get('C2_activity_file')!=old.sha(H/'C2_activity.json') or protect.get('candidate_manifest_file')!=old.sha(H/'candidate_models.json'):raise PermissionError('fixed files protection mismatch')
 if old.sha(out/'C2_activity.json')!=old.sha(H/'C2_activity.json') or old.sha(out/'candidate_models.json')!=old.sha(H/'candidate_models.json'):raise PermissionError('historical metadata changed')
 physical=by['physical_slices_buffers_effective_weights_masks_and_indices'];mode=by['fp32_finite_binary_state_and_zero_manual_updates'];plan=old.read(BASE/'data_id_plan.json')
 if physical.get('effective_weights_and_masks_exact') is not True or physical.get('fc1_indices_per_retained_channel')!=64 or any(mode.get(k) is not True for k in ('models_fp32_eval','binary_and_finite_spikes_checked','parent_and_candidates_state_unchanged')) or mode.get('manual_sparse_updates')!='FORBIDDEN_BY_WORKER':raise PermissionError('structure or runtime evidence invalid')
 for g in ('C1','C2'):
  if physical[g].get('passed') is not True or physical[g].get('parameter_count')!=18754372:raise PermissionError('physical candidate mismatch')
  ops=by['same_shape_conv5_fc1_independent_reference_exact_batch_01'][g];opfile=out/(g+'-batch-01-operators.json')
  if ops!=old.read(opfile) or ops.get('ids')!=plan['D_cal'][64:128] or ops.get('upstream_equal') is not True or set(ops.get('operators',{}))!={'conv5','fc1'} or any(len(v)!=2 or any(x.get('equal') is not True or x.get('max_abs')!=0.0 or not re.fullmatch('[0-9a-f]{64}',str(x.get('input_sha256',''))) or x.get('dtype')!='torch.float32' for x in v) for v in ops['operators'].values()):raise PermissionError('same-shape reference mismatch')
  if by['upstream_same_batch_exact_batch_01'][g]!=ops:raise PermissionError('upstream evidence mismatch')
  batches=by['cross_structure_512_disclosure'][g]['batches'];repeat=by['same_model_logits_and_spikes_repeatability_reset'][g]
  if len(batches)!=8 or [x.get('batch_size') for x in batches]!=[64]*8 or [i for x in batches for i in x['ids']]!=plan['D_cal'] or any(old.read(out/(g+'-batch-%02d.json'%i))!=x for i,x in enumerate(batches)):raise PermissionError('512 sample evidence mismatch')
  for row in batches:
   for key in ('time_logits','mean_logits'):
    if not math.isfinite(row[key]['max_abs']) or not math.isfinite(row[key]['normalized']) or row[key]['max_abs']<0 or row[key]['normalized']<0:raise PermissionError('nonfinite disclosure')
   for key in ('activation5','activation_fc1'):
    n=row[key+'_mismatches'];total=row[key+'_elements'];ratio=row[key+'_ratio']
    if not (isinstance(n,int) and isinstance(total,int) and 0<=n<=total and total>0 and math.isfinite(ratio) and abs(ratio-n/total)<1e-12):raise PermissionError('spike discrepancy evidence invalid')
   if any(not math.isfinite(row[k]) or row[k]<0 for k in ('sample_time_max_sum','sample_mean_max_sum')):raise PermissionError('sample weighted disclosure invalid')
   original=row['time_logits']['normalized']<=1e-5 and row['mean_logits']['normalized']<=1e-5 and row['activation5_mismatches']==0 and row['activation_fc1_mismatches']==0
   if row.get('original_standard_passed')!=original or row.get('original_contract_status')!='FAILED_UNCHANGED':raise PermissionError('historical gate disclosure invalid')
  if ops.get('upstream_observation',{}).get('max_abs')!=0.0 or ops['upstream_observation'].get('finite') is not True:raise PermissionError('upstream actual numeric evidence missing')
  disclosed=by['cross_structure_512_disclosure'][g]
  for k,n in [('sample_weighted_time_max_abs','sample_time_max_sum'),('sample_weighted_mean_max_abs','sample_mean_max_sum')]:
   if not math.isfinite(disclosed[k]) or abs(disclosed[k]-sum(row[n] for row in batches)/512)>1e-12:raise PermissionError('sample weighted summary invalid')
  for prefix in ('activation5','activation_fc1'):
   if abs(disclosed[prefix+'_mismatch_ratio']-sum(x[prefix+'_mismatches'] for x in batches)/sum(x[prefix+'_elements'] for x in batches))>1e-12:raise PermissionError('sample weighted spike summary invalid')
  if abs(disclosed['weighted_prediction_changes']-sum(x['prediction_changes'] for x in batches)/512)>1e-12:raise PermissionError('prediction summary invalid')
  if repeat.get('repeated_equal') is not True or repeat.get('batch_ids')!=[x['ids'] for x in batches] or not repeat.get('reset') or not all(repeat['reset'].values()) or not repeat.get('parent_reset') or not all(repeat['parent_reset'].values()):raise PermissionError('reset or repetition mismatch')
  refs=by['structure_neuron_configuration_and_references']['references'][g]
  if not refs or not all(refs.values()) or not by['structure_neuron_configuration_and_references'][g]:raise PermissionError('neuron reference missing')
  sop=by['sop_reference_C1_C2_64_20'][g];sb=sop.get('batches',[])
  if [x['size'] for x in sb]!=[64,20] or [v for row in sb for v in row['ids']]!=plan['D_cal'][:84] or not sop.get('layers') or any(set(row['layers'])!=set(sop['layers']) or any(not math.isfinite(z['actual']) or not math.isfinite(z['reference']) or abs(z['actual']-z['reference'])>.01+1e-6*abs(z['reference']) for z in row['layers'].values()) for row in sb):raise PermissionError('SOP evidence mismatch')
  if any(old.read(out/g/('sop-%02d.json'%i))!=row for i,row in enumerate(sb)):raise PermissionError('SOP raw record mismatch')
  actual_weighted=sum(v['actual'] for row in sb for v in row['layers'].values())/84;reference_weighted=sum(v['reference'] for row in sb for v in row['layers'].values())/84
  if abs(sop['sample_weighted_SOP']-actual_weighted)>1e-9 or abs(sop['independent_reference_weighted_SOP']-reference_weighted)>1e-9 or abs(actual_weighted-reference_weighted)>.01+1e-6*abs(reference_weighted):raise PermissionError('SOP weighted aggregation mismatch')
 return {'checks':{r['name']:r['status'] for r in records},'files':{str(p.relative_to(out)):old.sha(p) for p in out.rglob('*') if p.is_file()}}
class Real(old.Real):
 def verify(self,ids,stage):
  if stage!='objects':raise PermissionError('screen is blocked')
  cpu=old.read(CPU);rv=old.read(REVIEW)
  required={'actual_object_synthetic','fixed_identity','missing_independent_review','human_authorization_missing','fixed_model_tampering','budget_conflict','direct_worker_refused','screen_refused','synthetic_positive_supervisor','abnormal_exit','timeout','synthetic_lock_refused','missing_required_checks','output_protection','contract_source_tampering','remote_identity_mismatch','prelock_semantic_fixture'}
  tests=cpu.get('tests',[])
  if cpu.get('all_passed') is not True or cpu.get('gpu_calls')!=0 or cpu.get('real_model_forward')!=0 or cpu.get('real_images_read') is not False or cpu.get('source_sha256')!=ids['source_sha256'] or len(tests)!=len(required) or {x.get('name') for x in tests}!=required or any(x.get('passed') is not True for x in tests):raise PermissionError('CPU evidence identity or coverage mismatch')
  if rv.get('status')!='INDEPENDENT_REVIEW_PASSED' or any(rv.get(k)!=ids[k] for k in ('contract_sha256','source_sha256','cpu_sha256')) or not rv.get('reviewer_statement') or not rv.get('review_date_utc'):raise PermissionError('independent entry review mismatch')
  ids['entry_review_sha256']=old.sha(REVIEW)
  sources=[R/item['path'] for item in old.read(SOURCE)['sources']]
  historical=[R/rel for rel in old.read(BASE/'runs/EXP-036-DIAG-PREP-001/cpu_static_audit.json')['raw_files'] if not rel.endswith('/C2.pth')]
  return [REVIEW,SOURCE,CPU,CONTRACT,BASE/'config.json',BASE/'data_id_plan.json',BASE/'runs/EXP-036-DIAG-PREP-001/cpu_static_audit.json']+sources+historical,{'gpu_wall_seconds':0,'measured_cpu_seconds':0}
 def child(self,out,rid,stage,env,fd):
  import subprocess
  env['ROUND060_CONTROL_FD']=env.pop('ROUND054_CONTROL_FD')
  return subprocess.Popen([sys.executable,'-u',str(R/'experiments/ROUND-060/worker.py'),str(out),rid,stage],cwd=R,env=env,pass_fds=(fd,),close_fds=True,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)

def run(svc,rid,commit,uuid,gpu_cap,cpu_cap):
 if type(svc) is Real and rid!='EXP-036-OBJECTS-002':raise PermissionError('only fixed object run ID permitted')
 if gpu_cap>180 or cpu_cap>540:raise PermissionError('object budget exceeds prospective limits')
 old_identity,old_read,old_write=old.identity,old.read,old.write
 def read_contract(p):
  x=old_read(p)
  if Path(p)==CONTRACT:x={**x,'object_checks':x['required_checks']}
  return x
 def guarded_write(p,v):
  p=Path(p)
  if p.name=='candidate_screening_lock.json':
   ids=identities();verified=verify_actual(p.parent,ids);w=old_read(p.parent/'worker_result.json');fixed=old_read(BASE/'fixed_parent_models.json')['models'];config=old_read(CONTRACT)
   v.update(kind='ROUND060_CANDIDATE_OBJECT_ADMISSION',status='PENDING_INDEPENDENT_REVIEW',C1_sha256=config['C1_sha256'],C2_sha256=config['C2_sha256'],cpu_sha256=ids['cpu_sha256'],prior_failed_ledger_sha256=ids['prior_failed_ledger_sha256'],fixed_parent_sha256={g:fixed[g]['sha256'] for g in ('B0','B1','B2')},historical_activity_sha256=old.sha(H/'C2_activity.json'),historical_candidate_manifest_sha256=old.sha(H/'candidate_models.json'),historical_audit_sha256=old.sha(BASE/'runs/EXP-036-DIAG-PREP-001/cpu_static_audit.json'),historical_raw_file_sha256={k:x['sha256'] for k,x in old.read(BASE/'runs/EXP-036-DIAG-PREP-001/cpu_static_audit.json')['raw_files'].items()},runtime_sha256=old.sha(p.parent/'runtime_settings.json'),checks=verified['checks'],actual_file_sha256=verified['files'],supervisor_exit=0)
  return old_write(p,v)
 old.identity=identities;old.read=read_contract;old.write=guarded_write
 try:return old.run(svc,'objects',rid,commit,uuid,gpu_cap,cpu_cap)
 finally:old.identity,old.read,old.write=old_identity,old_read,old_write
if __name__=='__main__':
 if len(sys.argv)!=6:raise SystemExit('usage: supervisor RUN_ID REVIEW_COMMIT GPU_UUID GPU_SECONDS CPU_SECONDS; screening unavailable')
 try:print(json.dumps(run(Real(),sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))))
 except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);raise SystemExit(2)
