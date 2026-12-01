"""Additional CPU-only production evidence rejection tests; never starts GPU worker."""
import sys,json,copy,resource
from pathlib import Path
R=Path(__file__).resolve().parents[5];sys.path[:0]=[str(R/'experiments/ROUND-043'),str(R/'experiments/ROUND-038')]
import supervisor as s,finalizer,evidence
cpu0=resource.getrusage(resource.RUSAGE_SELF);c=json.loads(s.CONTRACT.read_text());rows=[]
def rec(name,fn):
 try:rows.append({'name':name,'passed':True,'details':fn()})
 except Exception as e:rows.append({'name':name,'passed':False,'error':repr(e)})
def history():
 for name in ['parent_contract_sha256','failed_preflight_ledger_sha256','diagnostic_ledger_sha256','diagnostic_raw_manifest_sha256']:
  x=copy.deepcopy(c);x[name]='0'*64
  try:evidence.verify(x);raise AssertionError(name+' accepted')
  except PermissionError:pass
 return {'four_identities_tamper_rejected':True}
def old_contract():
 old=s.CONTRACT
 try:
  s.CONTRACT=R/c['parent_contract']
  try:s.verify_identity();raise AssertionError('old contract accepted')
  except PermissionError:return {'old_contract_rejected':True}
 finally:s.CONTRACT=old
def new_checks():
 auth={'authorization':'interactive exact challenge','gpu_cap':600,'cpu_cap':1200};records=[{'name':n,'status':'PASSED','exit_code':0,'actual':{'synthetic':True}} for n in c['checks']];p={'source':'real_GPU_object_preflight','formal_training_authorized':False,'valid_training_admission':False,'preflight_authorization':auth,'required_checks':c['checks'],'actual_checks':records};result={'backend':'run','records':records};budget={'stage':'FINISHED','exit_code':0,'timeout':None,'gpu_wall_seconds':1,'measured_cpu_seconds':1};assert finalizer.validate(p,result,budget,auth,c)
 for target in c['mapping']['fp32_reset_tail_and_sop']:
  a=copy.deepcopy(p);a['actual_checks']=[r for r in a['actual_checks'] if r['name']!=target];b={'backend':'run','records':a['actual_checks']}
  try:finalizer.validate(a,b,budget,auth,c);raise AssertionError('missing check accepted')
  except ValueError:pass
 bad=copy.deepcopy(budget);bad['exit_code']=1
 try:finalizer.validate(p,result,bad,auth,c);raise AssertionError('failed supervisor accepted')
 except ValueError:pass
 return {'missing_each_of_four_rejected':True,'supervisor_failure_rejected':True,'candidate_file_created':False,'synthetic_in_memory_only':True}
def actual_proof():
 proof=json.loads(s.CPU.read_text());s.Real().verify_cpu(proof);s.Real().verify_targeted(json.loads(s.TARGETED.read_text()));return {'production_17_item_evidence_verified':True,'prior_targeted_evidence_verified':True}
for name,fn in [('history_tamper',history),('old_contract_mix',old_contract),('candidate_missing_checks',new_checks),('actual_cpu_proof_binding',actual_proof)]:rec(name,fn)
used=resource.getrusage(resource.RUSAGE_SELF);out={'tests':rows,'cpu_seconds_self':used.ru_utime+used.ru_stime-cpu0.ru_utime-cpu0.ru_stime,'gpu_calls':0,'real_model_forwards':0,'optimizer_updates':0};p=Path(__file__).parent/'entry_extra_tests.json';p.open('x').write(json.dumps(out,indent=2)+'\n');print(json.dumps(out));sys.exit(0 if all(r['passed'] for r in rows) else 1)
