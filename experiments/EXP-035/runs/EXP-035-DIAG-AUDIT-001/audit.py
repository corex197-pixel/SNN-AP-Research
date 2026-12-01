"""ROUND-042 CPU-only audit: persisted diagnosis outputs, identities, no model execution."""
import os,sys,json,csv,hashlib,time,resource,collections
from pathlib import Path
import numpy as np
start=time.process_time();root=Path(__file__).resolve().parents[4];base=root/'experiments/EXP-035/runs/EXP-035-BATCH-DIAG-001';prep=root/'experiments/EXP-035/runs/EXP-035-DIAG-PREP-001';out=Path(__file__).parent
read=lambda p:json.loads(p.read_text())
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(name,x):
 with (out/name).open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
a=read(base/'authorization.json');b=read(base/'budget_finished.json');status=read(base/'status.json');d0=read(base/'D0.json');d1=read(base/'D1.json');d2=read(base/'D2.json');d3=read(base/'D3_skipped.json');iso=read(base/'isolation.json');mi=read(base/'model_integrity.json');env=read(base/'environment.json');inp=read(base/'input_identity.json');ledger=read(prep/'diagnostic_live_ledger.json')
expected={'source_sha256':prep/'source_identity_manifest.json','config_sha256':prep/'diagnostic_contract.json','prior_failure_ledger_sha256':root/'experiments/EXP-035/runs/EXP-035-INTEGRATION-004/preflight_live_ledger.json','failure_manifest_sha256':prep/'failure_evidence_manifest.json','cpu_evidence_sha256':prep/'cpu_entry_tests.json'}
assert all(sha(p)==a['identities'][k] for k,p in expected.items());assert a['review_commit']=='00bafa03d374ccf5b0e2eefd7e83668c2d07456f' and a['authorization']=='interactive exact challenge'
assert all(sha(root/x['path'])==x['sha256'] for x in read(expected['source_sha256'])['sources'])
assert all(sha(root/p)==v['sha256'] for p,v in read(expected['failure_manifest_sha256'])['files'].items())
assert b['exit_code']==0 and b['timeout'] is None and ledger['state']=='FINISHED' and ledger['run_id']=='EXP-035-BATCH-DIAG-001' and ledger['exit_code']==0 and status['execution_status']=='COMPLETED'
assert b['gpu_wall_seconds']<=a['gpu_cap'] and b['measured_cpu_seconds']<=a['cpu_cap'] and b['prior_failed_ledger_sha256']==a['identities']['prior_failure_ledger_sha256']
assert a['gpu_uuid']=='GPU-87b60eb0-0457-a0e2-2b3f-78cb0c68ceff';assert inp['ids']==d0['ids']==[0,1,2] and inp['labels']==d0['labels']==[6,9,9]
assert inp['input_sha256']==d0['input_sha256'];assert env['autocast']==False and env['matmul_tf32']==False and env['cudnn_tf32']==False and env['model_mode']=='eval'
assert mi['before']==mi['after'] and mi['hashes_match'] and mi['A1_persistent_state_equal'] and mi['manual_penalty_calls']==0
models={'A0':'experiments/EXP-018/runs/EXP-018-CONTINUE-001/U0/epoch-300.pth','B0':'experiments/EXP-018/runs/EXP-018-CONTINUE-001/U2/epoch-300.pth','A1':'experiments/EXP-035/models/A1.pth','B1':'experiments/EXP-026/models/50-R1.pth'}
current={k:sha(root/p) for k,p in models.items()};assert current==mi['after']
assert len(iso['main_denials'])==8 and all(x['errno']==13 for x in iso['main_denials']) and len(iso['workers'])==4 and all(len(w['denials'])==8 and all(x['errno']==13 for x in w['denials']) for w in iso['workers'].values());assert iso['process_before']['thread_count']==iso['process_after']['thread_count']==1 and not iso['process_before']['protected_fds'] and not iso['process_after']['protected_fds']
assert d2['instrumentation_output_exact'] and status['D3_run']==False and d3['first_observed_module']==d2['first_observed_different_module']
with np.load(base/'D0_logits.npz',allow_pickle=False) as z:
 t=z['three_time'];t2=np.concatenate([z['two_time'],z['one_time']],axis=1);m=z['three_mean'];m2=np.concatenate([z['two_mean'],z['one_mean']],axis=0)
with np.load(base/'D1_logits.npz',allow_pickle=False) as z:r=z['time'];rm=z['mean']
assert all(np.isfinite(v).all() for v in [t,t2,m,m2,r,rm]);assert np.array_equal(t,r) and np.array_equal(m,rm)
diff=m-m2;tdiff=t-t2;mx=float(np.abs(diff).max());norm=mx/max(1.,float(np.abs(m).max()));tmx=float(np.abs(tdiff).max());assert mx==d0['mean_comparison']['max_abs'] and norm==d0['mean_comparison']['normalized'] and tmx==d0['time_comparison']['max_abs']
labels=np.array(inp['labels']);samples=[]
for i,id in enumerate(inp['ids']):
 def margin(x):return float(x[i,labels[i]]-np.max(np.delete(x[i],labels[i])))
 samples.append({'id':id,'label':int(labels[i]),'mean_max_abs':float(np.abs(diff[i]).max()),'time_max_abs':float(np.abs(tdiff[:,i]).max()),'prediction_3':int(m[i].argmax()),'prediction_2plus1':int(m2[i].argmax()),'correct_3':bool(m[i].argmax()==labels[i]),'correct_2plus1':bool(m2[i].argmax()==labels[i]),'margin_3':margin(m),'margin_2plus1':margin(m2),'margin_difference_3_minus_2plus1':margin(m)-margin(m2)})
nonzero=[{'time_index_zero_based':int(ti),'time_step_one_based':int(ti+1),'sample_id':inp['ids'][int(si)],'class_index':int(ci),'difference_3_minus_2plus1':float(tdiff[ti,si,ci])} for ti,si,ci in np.argwhere(tdiff!=0)]
for key in ['initial_reset_state','after_original_reset_state','after_repeat_reset_state']:
 assert len(d1[key])==7 and all(x['kind']=='scalar' and x['finite'] and x['value']==0.0 for x in d1[key].values())
recalc={'max_abs_mean':mx,'normalized_mean':norm,'max_abs_time':tmx,'samples':samples,'nonzero_time_logits':nonzero,'same_batch_time_exact':True,'same_batch_mean_exact':True,'original_tolerance':1e-5,'original_gate_passed':False,'no_forward':True}
dump('raw_recalculation.json',recalc)
cols=['execution_order','module','status','left_shape_normalized_sample_time','right_shape_normalized_sample_time','left_finite','right_finite','max_abs','normalized','per_sample_max_abs','spike_mismatches_per_time_sample','spike_mismatch_fraction_per_time_sample'];names=[]
with (out/'D2_layers.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=cols,lineterminator='\n');w.writeheader()
 for i,x in enumerate(d2['layers']):
  names.append(x['module']);c=x.get('comparison',{});l=c.get('left',{});r=c.get('right',{});w.writerow({'execution_order':i+1,'module':x['module'],'status':x.get('status','RECORDED'),'left_shape_normalized_sample_time':json.dumps(l.get('shape')),'right_shape_normalized_sample_time':json.dumps(r.get('shape')),'left_finite':l.get('finite','NA'),'right_finite':r.get('finite','NA'),'max_abs':c.get('max_abs','NA'),'normalized':c.get('normalized','NA'),'per_sample_max_abs':json.dumps(c.get('per_sample_max_abs')),'spike_mismatches_per_time_sample':json.dumps(x.get('spike_mismatches_per_time_sample')),'spike_mismatch_fraction_per_time_sample':json.dumps(x.get('spike_mismatch_fraction_per_time_sample'))})
idx=names.index('conv3.conv');assert all(x.get('comparison',{}).get('max_abs')==0 for x in d2['layers'][:idx]);assert d2['layers'][idx]['comparison']['max_abs']>0
raw={str(p.relative_to(root)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(base.iterdir()) if p.is_file()};raw[str((prep/'diagnostic_live_ledger.json').relative_to(root))]={'sha256':sha(prep/'diagnostic_live_ledger.json'),'bytes':(prep/'diagnostic_live_ledger.json').stat().st_size};dump('raw_file_manifest.json',{'files':raw})
dump('integrity_and_resources.json',{'authorization':a,'budget_finished':b,'source_manifest_entries_verified':len(read(expected['source_sha256'])['sources']),'current_model_sha256':current,'run_model_integrity':mi,'main_denials':iso['main_denials'],'worker_denial_count':{k:len(v['denials']) for k,v in iso['workers'].items()},'D2_module_rows':len(names),'D2_duplicate_names':[k for k,v in collections.Counter(names).items() if v>1],'D2_unaligned_or_mismatch':[x for x in d2['layers'] if 'status' in x],'limitations':'hook code overwrites records for repeated calls by module name; unsaved layers or execution call counts cannot be independently reconstructed; input hash is run-recorded, input tensors were not saved'})
dump('audit_resource_ledger.json',{'process_cpu_seconds_after_numpy_import':time.process_time()-start,'cpu_limit_seconds':300,'scope':'this single CPU audit process after numpy import; separate command and interpreter startup CPU not fully measured','gpu_calls':0,'real_model_forward':0,'real_model_backward':0,'optimizer_steps':0,'validation_image_reads':0})
print(json.dumps({'normalized':norm,'mean_max':mx,'time_max':tmx,'sample':samples,'nonzero_count':len(nonzero),'duplicate_names':[k for k,v in collections.Counter(names).items() if v>1],'cpu':time.process_time()-start}))
