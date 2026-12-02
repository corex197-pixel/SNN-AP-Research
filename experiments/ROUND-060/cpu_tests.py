"""Synthetic CPU tests only; not GPU object admission."""
import json,hashlib,time,resource
from pathlib import Path
import torch
from core import reference_conv,disclose,reject_incomplete_evidence
R=Path(__file__).resolve().parents[2];D=R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-002';torch.set_num_threads(1);s=resource.getrusage(resource.RUSAGE_SELF);t=time.monotonic();tests=[]
def test(n,f):
 try:tests.append({'name':n,'passed':True,'actual':f()})
 except Exception as e:tests.append({'name':n,'passed':False,'error':repr(e)})
def conv():
 x=torch.arange(2*1*3*3,dtype=torch.float32).view(2,1,1,3,3);w=torch.tensor([[[[1.]]],[[[-2.]]],[[[3.]]]]);th=torch.tensor(.5);ref=reference_conv(x,w,th,None,1,0,1,1,output_indices=torch.tensor([0,2]));expected=torch.cat([x*.5,x*2.5],dim=2);assert torch.equal(ref,expected);return {'strict_exact':True,'synthetic_only':True}
def disclosure():
 a=torch.zeros(4,2,3);b=a.clone();b[0,0,0]=1;p=torch.zeros(4,2,3);q=p.clone();q[0,0,0]=1;r=disclose(a,b,p,q,p,p);assert not r['original_standard_passed'] and r['original_contract_status']=='FAILED_UNCHANGED' and r['activation5_mismatches']==1;return {'difference_disclosed':True,'original_failed_preserved':True}
def missing():
 c=json.loads((D/'object_contract.json').read_text());h=hashlib.sha256((D/'object_contract.json').read_bytes()).hexdigest();args=(h,c['C1_sha256'],c['C2_sha256'],c['required_checks']);
 for obj in [{},{'kind':'ROUND060_CANDIDATE_OBJECT_ADMISSION','status':'PENDING_INDEPENDENT_REVIEW','contract_sha256':h,'C1_sha256':c['C1_sha256'],'C2_sha256':c['C2_sha256'],'checks':{},'supervisor_exit':0,'timeout':None,'independent_review':'PASSED','remote_sync':'VERIFIED'}, {'kind':'OLD_FAILURE_LOCK','contract_sha256':c['old_contract_sha256']}]:
  try:reject_incomplete_evidence(obj,*args)
  except PermissionError:continue
  raise AssertionError('incomplete or old lock accepted')
 return {'missing_and_old_rejected':True}
def contract():
 c=json.loads((D/'object_contract.json').read_text());assert c['no_rebuild_or_recount'] and c['cross_structure']['old_logits_normalized_tolerance']==1e-5 and c['old_run_status']=='FAILED' and c['screen_protocol_unchanged']['minimum_correct_delta']==-20;return {'contract_identity':hashlib.sha256((D/'object_contract.json').read_bytes()).hexdigest()}
for n,f in [('independent_synthetic_convolution',conv),('cross_structure_disclosure',disclosure),('old_or_incomplete_lock_rejected',missing),('fixed_contract',contract)]:test(n,f)
e=resource.getrusage(resource.RUSAGE_SELF);v={'mode':'SYNTHETIC_CPU_COMPONENT_ONLY','tests':tests,'passed':sum(x['passed'] for x in tests),'all_passed':all(x['passed'] for x in tests),'cpu_seconds':e.ru_utime+e.ru_stime-s.ru_utime-s.ru_stime,'wall_seconds':time.monotonic()-t,'gpu_calls':0,'real_model_forward':0,'real_images_read':False,'limitations':'component tests only; no actual supervisor, worker, Landlock, object workload, model or screening entry executed'}
with (D/'cpu_component_tests.json').open('x') as f:json.dump(v,f,indent=2);f.write('\n')
print(json.dumps(v))
