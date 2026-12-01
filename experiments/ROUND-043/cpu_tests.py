"""CPU synthetic tests; does not run true models, optimizers, GPU or protected data."""
import sys,os,json,time,hashlib,types
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'experiments/ROUND-043'),str(ROOT/'vendor/UniSparse'),str(ROOT/'experiments/ROUND-014')]
from cpu_reference import weighted,conv_count_enumerated
from utils.utils import SOPMonitor
start=time.process_time();results={}
def check(name,fn):
 try:results[name]={'passed':True,'actual':fn()}
 except Exception as ex:results[name]={'passed':False,'error':repr(ex)}
def aggregation():
 rows=[{'sample_id':i,'correct':int(i<3),'ce':float(i+1)} for i in range(5)];r=weighted(rows,range(5),[3,2],{'conv':30});assert r['accuracy']==.6 and r['CE']==3 and r['SOP_sample_weighted']==6 and abs((1+0)/2-r['accuracy'])>.09
 for bad in [rows[:-1],rows[:-1]+[rows[0]],list(reversed(rows))]:
  try:weighted(bad,range(5),[3,2],{'conv':30});raise AssertionError('accepted bad IDs')
  except ValueError:pass
 try:weighted(rows[:-1]+[{'sample_id':4,'correct':1,'ce':float('nan')}],range(5),[3,2],{'conv':30});raise AssertionError('accepted nan')
 except ValueError:pass
 return {'accuracy':r['accuracy'],'CE':r['CE'],'SOP_sample_weighted':r['SOP_sample_weighted'],'bad_batch_mean_detected':True,'missing_duplicate_reordered_nonfinite_rejected':True,'real_evaluation_function_wiring':'PENDING'}
def sop():
 rng=np.random.default_rng(43);tests=[];monitor=object.__new__(SOPMonitor);monitor.hooks=[]
 for geometry in [(1,0,1,1),(2,1,1,1),(1,2,2,1),(1,1,1,2)]:
  stride,pad,dilation,groups=geometry;x=(rng.random((3,4,5,5))>.5).astype(np.float32);mask=(rng.random((4,4//groups,3,3))>.5).astype(np.float32);xt=torch.from_numpy(x);mt=torch.from_numpy(mask)
  sparse=types.SimpleNamespace(sparse_mask=lambda:mt,stride=stride,padding=pad,dilation=dilation,groups=groups);plain=types.SimpleNamespace(weight=mt,stride=stride,padding=pad,dilation=dilation,groups=groups)
  for label,m,fn,reference_mask in [('sparse',sparse,monitor.cal_sop,mask),('ordinary',plain,monitor.cal_sop_conv,np.ones_like(mask))]:
   expected=conv_count_enumerated(x,reference_mask,stride,pad,dilation,groups);actual=float(fn(xt,m));parts=float(fn(xt[:2],m))+float(fn(xt[2:],m));assert actual==expected==parts;(tests.append({'path':label,'geometry':geometry,'expected':expected,'actual':actual,'partition_sum':parts}))
 return {'cases':tests,'skip_layer_actual_monitor_wiring':'PENDING','real_GPU_fixed_activity_check':'PENDING'}
def contract():
 p=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_contract.json';c=json.loads(p.read_text());parent=ROOT/c['parent_contract'];old=json.loads(parent.read_text());assert hashlib.sha256(parent.read_bytes()).hexdigest()==c['parent_contract_sha256'];assert set(c['checks'])==set(old['checks'])-{'fp32_reset_tail_and_sop'}|set(c['mapping']['fp32_reset_tail_and_sop']);assert c['historical_tail_normalized_error_tolerance']==old['tolerances']['tail_normalized_error']==1e-5
 for pkey,hkey in [('failed_preflight_ledger','failed_preflight_ledger_sha256'),('diagnostic_ledger','diagnostic_ledger_sha256'),('diagnostic_raw_manifest','diagnostic_raw_manifest_sha256')]:assert hashlib.sha256((ROOT/c[pkey]).read_bytes()).hexdigest()==c[hkey]
 return {'old_check_count':len(old['checks']),'new_check_count':len(c['checks']),'historical_files_sha256_match':True,'historical_gate_unchanged':True}
check('weighted_aggregation_synthetic',aggregation);check('independent_sop_reference',sop);check('contract_inheritance_and_history',contract)
result={'mode':'ROUND043_CPU_SYNTHETIC_ONLY','tests':results,'cpu_seconds_after_torch_import':time.process_time()-start,'gpu_calls':0,'real_model_forwards':0,'optimizer_updates':0,'real_preflight_entry_regression':'NOT_RUN','GPU_object_checks':'PENDING'}
output=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/cpu_synthetic_tests.json';output.open('x').write(json.dumps(result,indent=2)+'\n');print(json.dumps(result));sys.exit(0 if all(x['passed'] for x in results.values()) else 1)
