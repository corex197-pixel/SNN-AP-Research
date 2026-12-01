"""Read-only audit of recorded preflight data; no model or GPU execution."""
import json,hashlib,csv,time,resource
from pathlib import Path
R=Path(__file__).resolve().parents[4];P=R/'experiments/EXP-035/runs/EXP-035-PREFLIGHT-002';O=Path(__file__).parent;started=time.process_time();errors=[]
def read(p):return json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def require(v,label):
 if not v:errors.append(label)
checks=[read(p) for p in sorted(P.glob('check-*.json'))];by={r['name']:r['actual'] for r in checks};auth=read(P/'preflight_authorization.json');bud=read(P/'budget_finished.json');ledger=read(R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_live_ledger.json');cand=read(P/'candidate_training_admission_lock.json');worker=read(P/'worker_result.json');prov=read(P/'provisional_preflight_evidence.json');con=read(R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_contract.json')
require(len(checks)==20 and len(by)==20 and all(x['status']=='PASSED' and x['exit_code']==0 for x in checks),'20 check records');require(set(con['checks'])<=set(by) and len(con['checks'])==16,'16 contract coverage');require(worker['records']==checks==prov['actual_checks'],'worker / provisional / check content');require(auth['review_commit']=='d66648a6905be9299a0b2f34fbf77041e8d59113' and auth['authorization']=='interactive exact challenge' and auth['gpu_uuid']=='GPU-87b60eb0-0457-a0e2-2b3f-78cb0c68ceff','authorization');require(bud['exit_code']==0 and bud['timeout'] is None and bud['gpu_wall_seconds']<=auth['gpu_cap'] and bud['measured_cpu_seconds']<=auth['cpu_cap'],'budget');require(ledger['state']=='FINISHED' and ledger['exit_code']==0 and ledger['timeout'] is None and ledger['gpu_wall_used']==bud['gpu_wall_seconds'] and ledger['cpu_measured']==bud['measured_cpu_seconds'],'ledger')
ident={'source_sha256':R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/continuation-007/source_identity_manifest.json','config_sha256':R/'experiments/EXP-035/config.json','contract_sha256':R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_contract.json','cpu_evidence_sha256':R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/continuation-007/cpu_evidence.json','targeted_cpu_evidence_sha256':R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-004/targeted_cpu_tests.json'}
for k,p in ident.items():require(sha(p)==auth['identity'][k]==cand['identities'][k],'identity '+k)
manifest=read(ident['source_sha256'])
for e in manifest['sources']:require(sha(R/e['path'])==e['sha256'],'source '+e['path'])
refs={'preflight_authorization_sha256':P/'preflight_authorization.json','preflight_evidence_sha256':P/'provisional_preflight_evidence.json','worker_result_sha256':P/'worker_result.json','supervisor_budget_sha256':P/'budget_finished.json','supervisor_ledger_sha256':R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_live_ledger.json'}
for k,p in refs.items():require(sha(p)==cand[k],'candidate '+k)
require(cand['valid_training_admission'] is False and cand['formal_training_authorized'] is False and cand['independent_review']=='PENDING' and cand['remote_sync']=='PENDING','candidate pending fields')
iso=read(P/'worker_isolation.json');require(len(iso['main_denials'])==8 and all(q['errno']==13 for q in iso['main_denials']) and len(iso['workers'])==4 and all(len(v['denials'])==8 and all(q['errno']==13 for q in v['denials']) for v in iso['workers'].values()),'isolation')
for group in ['A1','B1']:
 d=by['structure_'+group];f=d['finite_checks'];require(d['samples']==512 and d['max_abs_logits_error']<=1e-5 and d['spike_mismatch']==0 and f['batches']==8 and f['samples']==512 and all(f[k] is True for k in ['time_logits','mean_logits','spikes','checked_before_maximum']),'structure '+group)
require(by['cross_batch_sensitivity_disclosure']['original_numeric_gate']=='FAILED','historical disclosure')
for g in ['A0','A1','B0','B1']:
 d=by['fp32_same_batch_repeatability_and_reset'][g];a=by['fixed_partition_sample_coverage_and_weighted_aggregation'][g];require(d['persistent_state_equal'] and d['num_samples']==84 and len(d['batches'])==2 and all(x['exact'] and all(all(v.values()) for k,v in x.items() if k!='exact') for x in d['batches']),'repeat/reset '+g);require(a['batch_sizes']==[64,20] and len(a['ids'])==len(set(a['ids']))==84 and all(a['aggregate'][k]==v for k,v in a['independent_cpu_aggregate'].items()),'aggregation '+g)
with (O/'sop_layers.csv').open('x',newline='') as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['model','batch','layer','actual','reference','abs_error','relative_error','tolerance','pass'])
 for g,v in by['sop_fixed_activity_counting_correctness'].items():
  require(len(v['batches'])==2 and [b['batch_size'] for b in v['batches']]==[64,20],'sop batches '+g)
  for j,b in enumerate(v['batches']):
   require(set(b['layers'])==set(v['monitored_layers']),'sop layers '+g)
   for name,z in b['layers'].items():
    actual=float(z['actual']);reference=float(z['reference']);err=abs(actual-reference);tol=.01+1e-6*abs(reference);ok=err<=tol and abs(err-z['abs_error'])<1e-6 and abs(tol-z['tolerance'])<1e-6;require(ok,'sop '+g+name);w.writerow([g,j+1,name,actual,reference,err,err/abs(reference) if reference else ('0' if err==0 else 'undefined'),tol,ok])
require(by['A2_B2_fc2_optimizer_scope']=={'A2':['fc2.bias','fc2.weight'],'B2':['fc2.bias','fc2.weight']},'optimizer scope')
tmp=[]
for g,d in by['disk_restore_all_optimizer_scheduler_scaler_rng_and_next_step_exact'].items():
 require(d['sample_count']==256 and d['next_update_exact'] and d['finite_gradients'] and d['disk_rng_equals_saved'] and d['final_rng_exact'] and d['successful_steps']==2 and d['skipped_steps']==0 and d['scheduler_saved_epoch']==1 and d['scheduler_after_epoch']==2 and d['thresholds_unchanged'],'recovery '+g)
 for k in ['first_step_protection','continuous_second_step_protection','restored_second_step_protection']:require(not d[k]['threshold_differences'] and (g=='B3' or not d[k]['non_target_differences']),'frozen '+g+' '+k)
 path=Path(d['checkpoint_path']);h=sha(path);require(h==d['disk_sha256'],'checkpoint '+g);tmp.append({'group':g,'path':str(path),'sha256':h,'bytes':path.stat().st_size})
ov=by['isolated_amp_overflow_skip_and_scale'];require(ov['nonfinite_gradient'] and ov['parameter_unchanged'] and ov['scale_before']==65536 and ov['scale_after']==32768 and ov['skipped_steps']==1,'overflow');require(by['manual_penalty_calls_zero']['count']==0 and by['B3_BN_state_adapts_threshold_fixed']['BN_running_mean_changed'],'BN / manual')
fixed={g:d['sha256'] for g,d in by['four_fixed_models_and_structure'].items()};require(fixed==by['fixed_parent_files_after']==cand['fixed_models'],'fixed model before/after')
for g,d in by['four_fixed_models_and_structure'].items():require(sha(Path(d['path']))==d['sha256'],'fixed current '+g)
raw={str(x.relative_to(R)):{'sha256':sha(x),'bytes':x.stat().st_size} for x in sorted(P.iterdir()) if x.is_file()};raw[str((R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_live_ledger.json').relative_to(R))]={'sha256':sha(R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_live_ledger.json')}
summary={'errors':errors,'check_count':len(checks),'contract_count':len(con['checks']),'supervisor_process_exit':'screenshot and user report show exit 0; budget ledger confirms child exit zero; lock remains PENDING_EXTERNAL_AUDIT','budgets':bud,'candidate_sha256':sha(P/'candidate_training_admission_lock.json'),'candidate_original_fields':{'valid_training_admission':False,'formal_training_authorized':False,'independent_review':'PENDING','remote_sync':'PENDING'},'structure':{k:by['structure_'+k] for k in ['A1','B1']},'aggregation_training_only':by['fixed_partition_sample_coverage_and_weighted_aggregation'],'overflow':ov,'recovery':by['disk_restore_all_optimizer_scheduler_scaler_rng_and_next_step_exact'],'fixed_models':fixed,'temporary_checkpoints':tmp,'runtime':by['runtime_precision_and_peak'],'historical_batch_sensitivity':by['cross_batch_sensitivity_disclosure'],'CPU_seconds_after_start':time.process_time()-started,'no_GPU_or_model_compute':True,'scope_limit':'actual aggregation record saves summary but no per-sample CE/prediction rows; independently recorded aggregate uses same in-memory rows; cannot reconstruct each from saved files'}
(O/'raw_file_manifest.json').open('x').write(json.dumps({'files':raw,'temporary_checkpoints':tmp},indent=2)+'\n');(O/'audit_results.json').open('x').write(json.dumps(summary,indent=2)+'\n');print(json.dumps({'errors':errors,'cpu_seconds':summary['CPU_seconds_after_start'],'candidate_sha256':summary['candidate_sha256'],'files':len(raw),'temp':tmp}));raise SystemExit(bool(errors))
