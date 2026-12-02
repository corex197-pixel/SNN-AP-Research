"""CPU-only controlled tests of actual object supervisor and confined synthetic worker."""
import os,sys,json,time,resource,tempfile,subprocess,hashlib,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2];spec=importlib.util.spec_from_file_location('round061_supervisor_test',R/'experiments/ROUND-061/supervisor.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);D=s.I;source_sha=s.old.sha(s.SOURCE);start=resource.getrusage(resource.RUSAGE_SELF);ch0=resource.getrusage(resource.RUSAGE_CHILDREN);wall=time.monotonic();tests=[];T=D/'cpu-entry-round061-v11';T.mkdir(exist_ok=False)
def test(n,fn):
 try:tests.append({'name':n,'passed':True,'actual':fn()})
 except Exception as e:tests.append({'name':n,'passed':False,'error':repr(e)})
# This deliberately synthetic CPU evidence is stored only in the fixture directory.
placeholder=T/'synthetic_cpu.json';placeholder.write_text(json.dumps({'all_passed':True,'gpu_calls':0,'real_model_forward':0,'source_sha256':source_sha}));s.CPU=placeholder
class Fake(s.Real):
 authorization='SYNTHETIC_TEST_ONLY'
 def __init__(self):self.approve=True;self.previous={'gpu_wall_seconds':0,'measured_cpu_seconds':0};self.launches=0;self.data=None
 def verify(self,ids,stage):ids['entry_review_sha256']='0'*64;return [],self.previous
 def remote(self,commit,paths):pass
 def confirm(self,challenge):return self.approve
 def gpu(self,uuid):pass
 def child(self,out,rid,stage,env,fd):
  self.launches+=1;env['ROUND061_FAKE_DATA']=str(self.data);return subprocess.Popen([sys.executable,'-u',str(R/'experiments/ROUND-061/cpu_worker.py'),str(out),rid,stage],cwd=R,env=env,pass_fds=(fd,),close_fds=True,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
def reject(f,call):
 try:call()
 except (PermissionError,ValueError,FileNotFoundError,RuntimeError,OSError) as e:assert f.launches==0;return str(e)
 raise AssertionError('incorrect acceptance')
def run(f,rid,gpu=30,cpu=90):return s.run(f,rid,'0'*40,'GPU-'+'0'*36,gpu,cpu)
def missing_review():
 ids=s.identities()
 try:s.Real().verify(ids,'objects');raise AssertionError('accepted without review')
 except FileNotFoundError:return {'missing_review_rejected':True}
def no_human():
 f=Fake();f.approve=False;return {'reason':reject(f,lambda:run(f,'EXP-036-OBJECTS-940'))}
def invalid_identity():
 orig=s.old.sha
 try:
  s.old.sha=lambda p:'0'*64 if str(p).endswith('/C1.pth') else orig(p);f=Fake();reason=reject(f,lambda:run(f,'EXP-036-OBJECTS-940'));return {'rejected':True,'reason':reason}
 finally:s.old.sha=orig
def budget_conflict():
 f=Fake();f.previous={'gpu_wall_seconds':299,'measured_cpu_seconds':0};return {'reason':reject(f,lambda:run(f,'EXP-036-OBJECTS-940',2,90))}
def real_worker_direct():
 env={**os.environ,'CUDA_VISIBLE_DEVICES':''};env.pop('ROUND060_CONTROL_FD',None)
 with tempfile.TemporaryDirectory() as tmp:
  p=subprocess.run([sys.executable,str(R/'experiments/ROUND-060/worker.py'),tmp,'EXP-036-OBJECTS-940','objects'],env=env,text=True,capture_output=True,timeout=45);assert p.returncode!=0 and 'supervisor control channel required' in p.stderr
 return {'direct_worker_rejected':True}
def screen_refused():
 env={**os.environ,'CUDA_VISIBLE_DEVICES':''};p=subprocess.run([sys.executable,str(R/'experiments/ROUND-060/worker.py'),'/tmp','EXP-036-SCREEN-950','screen'],env=env,text=True,capture_output=True,timeout=45);assert p.returncode!=0 and 'screen refused' in p.stderr;return {'screen_rejected':True}
def positive():
 old_i=s.old.I
 try:
  s.old.I=T/'positive-ledger';s.old.I.mkdir();f=Fake()
  with tempfile.TemporaryDirectory(prefix='r061-data-') as tmp:
   f.data=Path(tmp)/'synthetic.bin';f.data.write_bytes(b'ROUND061 SYNTHETIC ONLY');rid='EXP-036-OBJECTS-940';v=run(f,rid);out=R/'experiments/EXP-036/runs'/rid;w=json.loads((out/'worker_result.json').read_text());assert v['exit_code']==0 and w['synthetic'] is True and len(w['records'])==10 and not (out/'candidate_screening_lock.json').exists();iso=json.loads((out/'worker_isolation.json').read_text());assert len(iso['workers'])==4
   return {'actual_supervisor':True,'confined_worker':True,'four_workers':4,'checks':len(w['records']),'synthetic_only':True,'real_lock_created':False}
 finally:s.old.I=old_i
def abnormal(timeout=False):
 old_i=s.old.I
 class Failure(Fake):
  def child(self,out,rid,stage,env,fd):
   self.launches+=1;cmd='import time;time.sleep(3)' if timeout else 'import sys;sys.exit(7)';return subprocess.Popen([sys.executable,'-c',cmd],cwd=R,env=env,pass_fds=(fd,),close_fds=True,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
 try:
  s.old.I=T/('timeout-ledger' if timeout else 'failure-ledger');s.old.I.mkdir();f=Failure();rid='EXP-036-OBJECTS-942' if timeout else 'EXP-036-OBJECTS-941'
  try:run(f,rid,1 if timeout else 30,90);raise AssertionError('failed worker accepted')
  except (RuntimeError,BrokenPipeError):pass
  out=R/'experiments/EXP-036/runs'/rid;assert not (out/'candidate_screening_lock.json').exists();budget=out/'budget_finished.json'
  if budget.exists():v=json.loads(budget.read_text());assert v['timeout']=='gpu_wall' if timeout else v['exit_code']!=0;return {'no_lock':True,'budget':v}
  return {'no_lock':True,'failure_before_budget_finalization':True}
 finally:s.old.I=old_i
def synthetic_cannot_lock():
 root=T/'synthetic-evidence';root.mkdir()
 for n in ['worker_result.json','runtime_settings.json','budget_finished.json','worker_isolation.json','authorization.json']:(root/n).write_text('{}')
 (root/'worker_result.json').write_text(json.dumps({'synthetic':True}));tmp=s.I;s.I=T/'verify-ledger';s.I.mkdir();(s.I/'objects_live_ledger.json').write_text('{}')
 try:
  try:s.verify_actual(root,{});raise AssertionError('synthetic evidence accepted')
  except PermissionError:return {'synthetic_rejected':True}
 finally:s.I=tmp
def contract_check():
 ids=s.identities();assert ids['contract_sha256']=='412b2399e3dd748e4e4f90ccdbf04b61fdd2dc74faf4e8be061968520eb5603b';return {'fixed_identity_verified':True,'source_sha256':ids['source_sha256']}
def actual_object_synthetic():
 p=subprocess.run([sys.executable,str(R/'experiments/ROUND-061/object_fixture.py')],capture_output=True,text=True,timeout=80,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
 if p.returncode:raise RuntimeError('synthetic object workload failed: '+p.stderr[-1800:])
 v=json.loads(p.stdout.strip().splitlines()[-1]);assert v['actual_object_workload_called'] and v['object_checks_emitted']==9 and v['full_512_each'] and v['no_real_model_forward'] and v['no_gpu'];return v
def missing_required_checks():
 root=T/'missing-checks';root.mkdir()
 for name in ['runtime_settings.json','budget_finished.json','worker_isolation.json','authorization.json']:(root/name).write_text('{}')
 (root/'worker_result.json').write_text(json.dumps({'synthetic':False,'backend':'run','result':{'status':'OBJECT_CALCULATION_COMPLETED_PENDING_SUPERVISION'},'records':[]}));tmp=s.I;s.I=T/'missing-ledger';s.I.mkdir();(s.I/'objects_live_ledger.json').write_text('{}')
 try:
  try:s.verify_actual(root,{});raise AssertionError('missing checks accepted')
  except PermissionError as e:assert 'missing actual required checks' in str(e);return {'missing_required_checks_rejected':True}
 finally:s.I=tmp
def output_protection():
 old_runs=s.old.RUNS;old_i=s.old.I
 try:
  s.old.RUNS=T/'protected-runs';s.old.RUNS.mkdir();s.old.I=T/'protected-ledger';s.old.I.mkdir();existing=s.old.RUNS/'EXP-036-OBJECTS-950';existing.mkdir();marker=existing/'preserve.txt';marker.write_text('unchanged');f=Fake();reason=reject(f,lambda:run(f,'EXP-036-OBJECTS-950'));assert marker.read_text()=='unchanged';return {'existing_output_unchanged':True,'reason':reason}
 finally:s.old.RUNS=old_runs;s.old.I=old_i
def contract_source_tampering():
 orig=s.old.sha;results={}
 try:
  for name,target in [('contract',str(s.CONTRACT)),('source_file',str(R/'experiments/ROUND-060/core.py'))]:
   s.old.sha=lambda p,t=target:'0'*64 if str(p)==t else orig(p);f=Fake();results[name]=reject(f,lambda:run(f,'EXP-036-OBJECTS-950'))
  return {'both_rejected':True,'reasons':results}
 finally:s.old.sha=orig
def remote_identity_mismatch():
 orig=s.old.subprocess.check_output
 try:
  def fake(cmd,*a,**kw):
   if len(cmd)>1 and cmd[1]=='ls-remote':return 'f'*40+' refs/heads/'+s.old.BRANCH+'\n'
   return orig(cmd,*a,**kw)
  s.old.subprocess.check_output=fake;head=orig(['git','rev-parse','HEAD'],cwd=R,text=True).strip()
  try:s.Real().remote(head,[]);raise AssertionError('wrong remote accepted')
  except PermissionError as e:assert 'remote branch mismatch' in str(e);return {'wrong_remote_rejected':True}
 finally:s.old.subprocess.check_output=orig
def prelock_semantic_fixture():
 p=subprocess.run([sys.executable,str(R/'experiments/ROUND-061/prelock_fixture.py')],capture_output=True,text=True,timeout=30,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
 if p.returncode:raise RuntimeError('synthetic pre-lock fixture failed: '+p.stderr[-1500:])
 v=json.loads(p.stdout.strip().splitlines()[-1]);assert v['actual_prelock_validator_called'] and v['ten_checks_verified'] and v['tampered_sop_rejected'] and not v['candidate_lock_created'];return v
for n,f in [('prelock_semantic_fixture',prelock_semantic_fixture),('output_protection',output_protection),('contract_source_tampering',contract_source_tampering),('remote_identity_mismatch',remote_identity_mismatch),('missing_required_checks',missing_required_checks),('actual_object_synthetic',actual_object_synthetic),('fixed_identity',contract_check),('missing_independent_review',missing_review),('human_authorization_missing',no_human),('fixed_model_tampering',invalid_identity),('budget_conflict',budget_conflict),('direct_worker_refused',real_worker_direct),('screen_refused',screen_refused),('synthetic_positive_supervisor',positive),('abnormal_exit',lambda:abnormal(False)),('timeout',lambda:abnormal(True)),('synthetic_lock_refused',synthetic_cannot_lock)]:test(n,f)
a=resource.getrusage(resource.RUSAGE_SELF);b=resource.getrusage(resource.RUSAGE_CHILDREN);v={'mode':'SYNTHETIC_CPU_OBJECT_SUPERVISOR','source_sha256':source_sha,'tests':tests,'all_passed':all(x['passed'] for x in tests),'passed':sum(x['passed'] for x in tests),'gpu_calls':0,'real_model_forward':0,'real_images_read':False,'cpu_seconds_self':a.ru_utime+a.ru_stime-start.ru_utime-start.ru_stime,'cpu_seconds_waited_children':b.ru_utime+b.ru_stime-ch0.ru_utime-ch0.ru_stime,'wall_seconds':time.monotonic()-wall,'limitations':'human/remote/GPU and object math are substitutes; actual supervisor and Landlock synthetic worker executed; no real candidate lock or GPU numerical checks; cpu may miss uncounted short descendants'}
with (D/'cpu_entry_round061_v11.json').open('x') as f:json.dump(v,f,indent=2);f.write('\n')
print(json.dumps(v));sys.exit(0 if v['all_passed'] else 1)
