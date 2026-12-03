import csv,json,math,hashlib,resource,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2];run=R/'experiments/EXP-036/runs/EXP-036-SCREEN-001';out=R/'experiments/EXP-036/runs/EXP-036-SCREEN-AUDIT-001';prep=R/'experiments/EXP-036/runs/EXP-036-SCREEN-PREP-001'
start=resource.getrusage(resource.RUSAGE_SELF)
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(x,msg):
 if not x:raise ValueError(msg)
def close(a,b,atol=1e-8,rtol=1e-12):return abs(a-b)<=atol+rtol*abs(b)
s=importlib.util.spec_from_file_location('r063check',R/'experiments/ROUND-063/supervisor.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);ids=m.identities();_,previous=m.Real().verify(ids,'screen')
auth=load(run/'authorization.json');b=load(run/'budget_finished.json');ledger=load(prep/'screen_live_ledger.json');worker=load(run/'worker_result.json');runtime=load(run/'runtime_settings.json');iso=load(run/'worker_isolation.json');groups=['B0','B1','B2','C1','C2'];summary=load(run/'screen_summary.json');gates=load(run/'screen_gates.json');comparison=load(run/'screen_comparisons.json');plan=load(R/'experiments/EXP-036/data_id_plan.json');expected=plan['D_screen']
require(len(expected)==4096 and len(set(expected))==4096 and not(set(expected)&set(plan['D_cal'])),'data plan')
require(auth['review_commit']=='b80688427253a42bb7cecb563ad44ed32f10c53d' and auth['scope']=='EXP-036 screen' and auth['authorization']=='interactive exact challenge' and auth['gpu_uuid']=='GPU-87b60eb0-0457-a0e2-2b3f-78cb0c68ceff' and auth['gpu_cap']==120 and auth['cpu_cap']==360 and auth['identities']==ids,'authorization identity')
require(b['exit_code']==0 and b['timeout'] is None and b['gpu_wall_seconds']<=120 and b['measured_cpu_seconds']<=360 and ledger['state']=='FINISHED' and ledger['stage']=='screen' and ledger['run_id']=='EXP-036-SCREEN-001' and all(ledger[k]==b[k] for k in ['exit_code','timeout','gpu_wall_seconds','measured_cpu_seconds']),'supervisor')
require(worker['backend']=='run' and worker['synthetic'] is False and worker['result']=={'status':'SCREEN_COMPLETED','groups':groups,'no_validation':True},'worker')
require(runtime=={'autocast':False,'cudnn_tf32':False,'matmul_tf32':False,'cudnn_benchmark':False,'manual_sparse_update_attempts':0,'manual_sparse_updates_forbidden':True,'synthetic':False},'runtime')
require(iso['stage']=='screen' and not iso['before']['protected_fds'] and not iso['after']['protected_fds'] and len(iso['main_denials'])==8 and all(x['errno']==13 for x in iso['main_denials']) and len(iso['workers'])==4 and all(len(x['denials'])==8 and all(y['errno']==13 for y in x['denials']) for x in iso['workers'].values()),'isolation')
expected_sha={'B0':'19b1312cbaae49ad95a7d001270c4357d7ea23b2584d19698b0084b3da4b094f','B1':'21ad97345e5e738417dd4d0d43439e4cf437c8d171fc4a7acdeec5f827200c3c','B2':'f2786fe5c54dda5f8deeb32fdd2e93c93ab2e96621421ef3d107e80c9b62782a','C1':ids['C1_sha256'],'C2':ids['C2_sha256']}
rows={};res={};labels=None
for g in groups:
 p=run/('group-'+g);v=load(p/'metrics.json');complete=load(p/'COMPLETE.json');require(v==summary[g] and complete=={'group':g,'samples':4096,'status':'GROUP_COMPLETED'},g+' completeness');require(v['identity']['sha256']==expected_sha[g] and v['parameter_dtypes']==['torch.float32'] and v['persistent_state_unchanged'] is True,g+' identity/state');require(all(x=='cupy' for x in v['neuron_backends'].values()),g+' backend')
 with (p/'per_sample.csv').open(newline='') as f:r=list(csv.DictReader(f))
 require(len(r)==4096 and [int(x['sample_id']) for x in r]==expected,g+' IDs')
 labs=[int(x['label']) for x in r];labels=labs if labels is None else labels;require(labs==labels,g+' paired labels')
 for x in r:require(int(x['correct'])==int(int(x['prediction'])==int(x['label'])) and math.isfinite(float(x['ce'])),g+' correctness or CE')
 correct=sum(int(x['correct']) for x in r);ce=sum(float(x['ce']) for x in r)/len(r);sop=sum(v['layer_sops'].values());require(correct==v['correct_count'] and close(correct/4096,v['accuracy']) and close(ce,v['CE']) and close(sop,v['SOP_sample_weighted']) and close(v['SOP_author'],v['SOP_sample_weighted']),g+' summary')
 require(0<=v['effective_nonzero']<=v['weight_total'] and v['effective_nonzero_scope']=='SparseConv2d masks only',g+' effective weight');rows[g]=r;res[g]={'correct':correct,'accuracy':correct/4096,'CE':ce,'sop':sop,'SOP_author':v['SOP_author'],'parameters':v['parameter_count'],'effective_nonzero':v['effective_nonzero'],'weight_total':v['weight_total'],'FR_global':v['FR_global'],'wall_seconds':v['wall_seconds'],'peak_allocated_bytes':v['peak_allocated_bytes'],'peak_reserved_bytes':v['peak_reserved_bytes']}
checks={}
for g in ['C1','C2']:
 v=res[g];ref=res['B1'];delta=v['correct']-ref['correct'];reduction=1-v['sop']/ref['sop'];checks[g]={'correct_count_delta':delta,'SOP_reduction_vs_B1':reduction,'parameter_match':v['parameters']==18754372,'accuracy_gate':delta>=-20,'SOP_gate':reduction>=0.01};checks[g]['passed']=checks[g]['parameter_match'] and checks[g]['accuracy_gate'] and checks[g]['SOP_gate'];old=gates['candidates'][g];require(all(old[k]==checks[g][k] for k in ['correct_count_delta','parameter_match','accuracy_gate','SOP_gate','passed']) and close(old['SOP_reduction_vs_B1'],reduction),'gates '+g)
winners=[g for g in ['C1','C2'] if checks[g]['passed']];winners.sort(key=lambda g:(-res[g]['correct'],res[g]['sop'],0 if g=='C1' else 1));require(gates['preferred']==(winners[0] if winners else None),'preferred')
pairs={}
for x,y in [('C2','C1'),('C2','B0'),('C2','B1'),('C2','B2')]:
 a=rows[x];brows=rows[y];pairs[x+'-'+y]={'both_correct':sum(int(i['correct']) and int(j['correct']) for i,j in zip(a,brows)),'both_wrong':sum(not int(i['correct']) and not int(j['correct']) for i,j in zip(a,brows)),'only_'+x+'_correct':sum(int(i['correct']) and not int(j['correct']) for i,j in zip(a,brows)),'only_'+y+'_correct':sum(not int(i['correct']) and int(j['correct']) for i,j in zip(a,brows)),'accuracy_delta':res[x]['accuracy']-res[y]['accuracy'],'CE_delta':res[x]['CE']-res[y]['CE'],'SOP_delta':res[x]['sop']-res[y]['sop']}
layers={g:{base:{k:summary[base]['layer_sops'][k]-summary[g]['layer_sops'][k] for k in summary[g]['layer_sops']} for base in ['B0','B1','B2']} for g in ['C1','C2']};compression={g:{base:{'parameter_reduction':1-res[g]['parameters']/res[base]['parameters'],'SOP_reduction':1-res[g]['sop']/res[base]['sop']} for base in ['B0','B1','B2']} for g in ['C1','C2']}
files=sorted(p for p in run.rglob('*') if p.is_file())+[prep/'screen_live_ledger.json'];manifest={str(p.relative_to(R)):{'sha256':sha(p),'bytes':p.stat().st_size} for p in files}
end=resource.getrusage(resource.RUSAGE_SELF);audit={'status':'PASSED','identity':ids,'authorization':auth,'budget':load(run/'budget_finished.json'),'groups':res,'gates':checks,'preferred':winners[0] if winners else None,'pairwise_descriptive':pairs,'sop_layer_saved_summary_deltas':layers,'compression':compression,'layer_FR':{g:summary[g]['layer_FR'] for g in groups},'deletion_intersection':gates['intersection'],'deletion_jaccard':gates['jaccard'],'raw_file_count':len(files),'measured_self_cpu_seconds':end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime,'scope':'Saved output CSV and layer SOP summaries only; no model forward or raw images; original spikes and per-batch SOP not independently reconstructible.'}
for name,obj in [('audit.json',audit),('raw_sha256_manifest.json',manifest)]:
 with (out/name).open('x') as f:json.dump(obj,f,indent=2);f.write('\n')
print(json.dumps(audit,indent=2))
