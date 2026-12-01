"""ROUND-047 continuation: synthetic only; no real GPU, model or validation data."""
import sys,os,json,time,resource,subprocess,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(R/'experiments/ROUND-047'),str(R/'vendor/UniSparse'),str(R/'experiments/ROUND-014'),str(R/'experiments/ROUND-035'),str(R/'experiments/ROUND-036'),str(R/'experiments/ROUND-037'),str(R/'experiments/ROUND-040'),str(R/'experiments/ROUND-043')]
import evaluate as E,evaluation_core as C,supervisor as S
B=S.BASE;D=B/'cpu-entry-008';D.mkdir(exist_ok=False);start=time.monotonic();r0=resource.getrusage(resource.RUSAGE_SELF);c0=resource.getrusage(resource.RUSAGE_CHILDREN);tests=[]
def record(name,fn):
 try: tests.append({'name':name,'passed':True,'actual':fn()})
 except Exception as e:tests.append({'name':name,'passed':False,'actual':{'error':repr(e)}})
def timing_boundaries():
 events=[]
 class FakeInput:
  def cuda(self,non_blocking):events.append('input');return self
 class FakeModel:
  def eval(self):events.append('eval')
  def __call__(self,x):events.append('synthetic_forward')
 funcs={'synchronize':lambda:events.append('sync'),'reset_peak_memory_stats':lambda:events.append('reset_peak'),'max_memory_allocated':lambda:111,'max_memory_reserved':lambda:222}
 old={k:getattr(C.torch.cuda,k) for k in funcs};oldreset=C.functional.reset_net;oldsnap=C.gpu_snapshot
 try:
  for k,v in funcs.items():setattr(C.torch.cuda,k,v)
  C.functional.reset_net=lambda m:events.append('reset_state');C.gpu_snapshot=lambda:{'status':'synthetic','interpretation':'total, not other-user attribution'}
  x=C.timing(FakeModel(),FakeInput(),lambda:None)
 finally:
  for k,v in old.items():setattr(C.torch.cuda,k,v)
  C.functional.reset_net=oldreset;C.gpu_snapshot=oldsnap
 reset=events.index('reset_peak');assert events[:reset].count('synthetic_forward')==5 and events[reset:].count('synthetic_forward')==30 and len(x['seconds'])==30 and x['timed_peak_allocated_bytes']==111 and x['timed_peak_reserved_bytes']==222 and x['device_load_start']['status']=='synthetic' and x['timed_stage_start_utc']<=x['timed_stage_end_utc']
 # Real run reads the evaluation peak before entering timing, with separate timed fields.
 source=(R/'experiments/ROUND-047/evaluate.py').read_text();assert source.index("v['peak_allocated_bytes']=torch.cuda.max_memory_allocated()")<source.index('times[g]=timing(')
 return {'warmups':5,'measured':30,'peak_reset_after_warmup':True,'evaluation_peak_separate':True,'timed_peaks_synthetic':[111,222],'synthetic_only':True}
def partial_persistence():
 out=D/'partial';out.mkdir();rows=[{'sample_id':i,'label':i%10,'prediction':i%10,'correct':1,'ce':0.1} for i in range(4500)];metrics={'peak_allocated_bytes':555,'peak_reserved_bytes':666,'layer_FR':{'synthetic':.5},'layer_sops':{'synthetic':7},'persistent_state_unchanged':True};timing={'seconds':[.1]*30,'timed_peak_allocated_bytes':111,'timed_peak_reserved_bytes':222};identity={'sha256':'synthetic'}
 E.save_completed_group(out,'A0',identity,rows,metrics,timing)
 try:E.require_complete_groups({'A0':rows});raise AssertionError('partial accepted')
 except RuntimeError:pass
 assert len((out/'group-A0/validation_per_sample.csv').read_text().splitlines())==4501 and (out/'group-A0/COMPLETE.json').is_file() and not (out/'performance_gates.json').exists()
 try:E.save_completed_group(out,'A0',identity,rows,metrics,timing);raise AssertionError('overwrite allowed')
 except FileExistsError:pass
 return {'completed_group_saved':True,'sample_count':4500,'partial_gate_rejected':True,'overwrite_rejected':True,'synthetic_only':True}
def entry_rejections():
 try:S.Real().review('endpoint',{});raise AssertionError('missing review accepted')
 except PermissionError as e:assert 'review missing' in str(e)
 env=os.environ.copy();env.pop('ROUND047_CONTROL_FD',None);env['CUDA_VISIBLE_DEVICES']='';p=subprocess.run([sys.executable,str(R/'experiments/ROUND-047/worker.py'),'/tmp/unused','EXP-035-EVAL-999','evaluate'],env=env,capture_output=True,text=True,timeout=45);assert p.returncode and 'supervisor authorization required' in p.stderr
 return {'unreviewed_rejected':True,'direct_worker_rejected':True,'validation_loader_calls':0,'real_validation_access':0}
def isolation_inheritance():
 previous=json.loads(S.PREVIOUS_SOURCE.read_text());paths=['experiments/ROUND-047/policy.py','experiments/ROUND-047/worker.py','experiments/ROUND-047/cpu_worker.py'];old={x['path']:x['sha256'] for x in previous['sources']};assert all(S.sha(R/p)==old[p] for p in paths)
 v6=json.loads(S.PREVIOUS_CPU.read_text());by={x['name']:x for x in v6['tests']};assert all(by[n]['passed'] and by[n]['actual']['workers']==4 and by[n]['actual']['denied_each']==8 for n in ['positive_endpoint','positive_evaluation'])
 return {'policy_and_worker_unchanged':True,'inherited_real_landlock_worker_results':True,'inherited_workers_each_stage':4,'inherited_denied_each':8}
for n,f in [('timing_boundaries',timing_boundaries),('partial_persistence',partial_persistence),('entry_rejections',entry_rejections),('isolation_inheritance',isolation_inheritance)]:record(n,f)
a=resource.getrusage(resource.RUSAGE_SELF);b=resource.getrusage(resource.RUSAGE_CHILDREN);v={'mode':'ROUND047_FOLLOWUP_CPU_SYNTHETIC','tests':tests,'passed':[x['name'] for x in tests if x['passed']],'gpu_calls':0,'real_model_forward':0,'real_validation_access':0,'fixed_identities':{'source_sha256':S.sha(S.SOURCE),'contract_sha256':S.sha(S.CONTRACT),'models_sha256':S.sha(S.MODELS),'previous_cpu_sha256':S.sha(S.PREVIOUS_CPU)},'cpu_seconds_self':a.ru_utime+a.ru_stime-r0.ru_utime-r0.ru_stime,'cpu_seconds_children':b.ru_utime+b.ru_stime-c0.ru_utime-c0.ru_stime,'wall_seconds':time.monotonic()-start,'limitations':'synthetic CPU tests only; no GPU instrumentation or actual validation; import and other commands partially unmeasured'}
with S.CPU.open('x') as f:json.dump(v,f,indent=2)
print(json.dumps(v));sys.exit(0 if all(x['passed'] for x in tests) else 1)
