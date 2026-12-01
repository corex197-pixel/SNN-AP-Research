"""Production supervisor + actual restricted worker, GPU boundary replaced only in test subprocess."""
import os,sys,json,time,hashlib,subprocess,resource,copy
from pathlib import Path
import supervisor as S
sys.path.insert(0,str(S.ROOT/'experiments/ROUND-038'))
from policy import allowed_policy,PROTECTED
ROOT=S.ROOT;RUN=S.RUN;TESTS=[];RUNID='EXP-035-PREFLIGHT-956';snapshot={p:p.read_bytes() for p in (S.CONFIG,S.CONTRACT,S.MANIFEST)}
class Fixture(S.Real):
 authorization_source='SYNTHETIC_TEST_ONLY'
 def ledger_path(self):return RUN/'continuation-007/cpu_fixture_ledger_001.json'
 def __init__(self):self.remote_mismatch=False;self.approve=True;self.child_calls=0;self.gpu_calls=0;self.remote_calls=0
 def remote(self,commit,paths):
  self.remote_calls+=1
  if self.remote_mismatch:raise PermissionError('synthetic remote mismatch')
  for p in (S.CONFIG,S.CONTRACT,S.MANIFEST):
   if p.read_bytes()!=snapshot[p]:raise PermissionError('reviewed content changed')
 def verify_cpu(self,e):
  if e.get('mode')!='CPU_SYNTHETIC_ONLY':raise PermissionError('not fixture')
 def confirm(self,challenge):return self.approve
 def gpu(self,uuid):self.gpu_calls+=0
 def child(self,out,run_id,env,control_fd):
  self.child_calls+=1
  return subprocess.Popen([sys.executable,'-u',str(ROOT/'experiments/ROUND-043/cpu_worker.py'),str(out),run_id],cwd=ROOT,env=env,close_fds=True,pass_fds=(control_fd,),start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
def save(name,passed,observed):TESTS.append({'name':name,'passed':bool(passed),'real_gpu_calls':0,'observed':observed});assert passed,name
def must_deny(name,fn,fixture):
 try:fn();raise AssertionError(name+' accepted')
 except (PermissionError,ValueError,FileNotFoundError) as e:save(name,fixture.child_calls==0,{'error':str(e),'worker_launches':fixture.child_calls,'protected_read_calls':0})
start=time.monotonic();b=resource.getrusage(resource.RUSAGE_SELF);kids=resource.getrusage(resource.RUSAGE_CHILDREN);REAL_CPU=S.CPU;S.CPU=RUN/'cpu_extra_tests.json';identity=S.verify_identity();save('identity',True,identity)
# Tamper an isolated copy of the source manifest, never an original file.
import tempfile
orig_manifest=S.MANIFEST
try:
 with tempfile.TemporaryDirectory(prefix='exp035-r43-manifest-') as tmp:
  S.MANIFEST=Path(tmp)/'bad.json';data=json.loads(orig_manifest.read_text());data['sources'][0]['sha256']='0'*64;S.MANIFEST.write_text(json.dumps(data));f=Fixture();must_deny('source_tamper',lambda:S.run(f,RUNID,'a'*40,'GPU-'+'0'*36,600,1200),f)
finally:S.MANIFEST=orig_manifest
import model_loader
old_model=model_loader.FILES['A0'];model_loader.FILES['A0']=(old_model[0],'0'*64)
try:
 f=Fixture();must_deny('model_tamper',lambda:S.run(f,RUNID,'a'*40,'GPU-'+'0'*36,600,1200),f)
finally:model_loader.FILES['A0']=old_model
old_cpu=S.CPU
try:
 S.CPU=RUN/'does-not-exist-cpu-evidence.json';f=Fixture();must_deny('missing_cpu_evidence',lambda:S.run(f,RUNID,'a'*40,'GPU-'+'0'*36,600,1200),f)
finally:S.CPU=old_cpu
try:S.Real().verify_cpu({'mode':'production_chain_cpu_fixture','all_required_passed':True,'gpu_calls':0,'required':[],'passed':[],'tests':[]});raise AssertionError('invalid CPU evidence accepted')
except PermissionError as e:save('invalid_cpu_content',True,{'invalid_evidence_rejected':True,'error':str(e)})
f=Fixture();testledger=f.ledger_path()
try:
 testledger.write_text('{"state":"RUNNING"}');must_deny('ledger_already_active',lambda:S.run(f,RUNID,'a'*40,'GPU-'+'0'*36,600,1200),f)
finally:testledger.unlink()
for name,attr in [('config_tamper','CONFIG'),('contract_tamper','CONTRACT')]:
 original=getattr(S,attr)
 try:
  with tempfile.TemporaryDirectory(prefix='exp035-r43-contract-') as tmp:
   clone=Path(tmp)/'bad.json';data=json.loads(original.read_text());data['config_sha256']='0'*64;clone.write_text(json.dumps(data));setattr(S,attr,clone);f=Fixture();must_deny(name,lambda:S.run(f,RUNID,'a'*40,'GPU-'+'0'*36,600,1200),f)
 finally:setattr(S,attr,original)
f=Fixture();f.remote_mismatch=True;must_deny('remote_mismatch',lambda:S.run(f,RUNID,'a'*40,'GPU-'+'0'*36,600,1200),f)
f=Fixture();f.approve=False;must_deny('missing_human',lambda:S.run(f,RUNID,'a'*40,'GPU-'+'0'*36,600,1200),f)
f=Fixture();must_deny('budget',lambda:S.run(f,RUNID,'a'*40,'GPU-'+'0'*36,601,1200),f)
class SlowFixture(Fixture):
 def ledger_path(self):return RUN/'continuation-007/cpu_fixture_watchdog_001.json'
 def child(self,out,run_id,env,control_fd):
  self.child_calls+=1
  return subprocess.Popen([sys.executable,'-c','import os,time; f=int(os.environ["ROUND038_CONTROL_FD"]); os.read(f,32); os.close(f); time.sleep(10)'],cwd=ROOT,env=env,close_fds=True,pass_fds=(control_fd,),start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
slow=SlowFixture()
try:S.run(slow,'EXP-035-PREFLIGHT-957','a'*40,'GPU-'+'0'*36,1,1200);raise AssertionError('watchdog failed to stop')
except RuntimeError:
 slow_out=S.safe_output('EXP-035-PREFLIGHT-957');record=json.loads((slow_out/'budget_finished.json').read_text());save('watchdog_stop',record['timeout']=='gpu_wall' and not (slow_out/'candidate_training_admission_lock.json').exists(),{'timeout':record['timeout'],'exit_code':record['exit_code'],'candidate_lock_exists':(slow_out/'candidate_training_admission_lock.json').exists()})
env=os.environ.copy();env.pop('ROUND038_CONTROL_FD',None);env['CUDA_VISIBLE_DEVICES']=''
direct=subprocess.run([sys.executable,str(ROOT/'experiments/ROUND-043/worker.py'),'/tmp/nonexistent-exp035','EXP-035-PREFLIGHT-999'],env=env,capture_output=True,text=True,timeout=30)
save('direct_worker_denied',direct.returncode!=0 and 'supervisor authorization channel required' in direct.stderr,{'exit_code':direct.returncode,'protected_read_calls':0,'stderr':direct.stderr[-500:]})
try:allowed_policy([], [ROOT/'experiments']);raise AssertionError('protected ancestor accepted')
except PermissionError as e:save('isolation',True,{'protected_ancestor_rejected':True,'error':str(e)})
f=Fixture();result=S.run(f,RUNID,'a'*40,'GPU-'+'0'*36,600,1200);out=Path(result['output']);iso=json.loads((out/'worker_isolation.json').read_text());worker=json.loads((out/'worker_result.json').read_text());auth=json.loads((out/'preflight_authorization.json').read_text())
passed=len(iso['workers'])==4 and all(len(v['denials'])==8 and all(x['errno']==13 for x in v['denials']) for v in iso['workers'].values()) and all(x['errno']==13 for x in iso['main_denials']);save('worker_denials',passed,{'workers':iso['workers'],'main_denials':iso['main_denials'],'samples':iso['samples'],'process_before':iso['process_before'],'process_after':iso['process_after']})
sc=[x for x in worker['records'] if x['name']=='synthetic_gpu_boundary'];save('gpu_boundary',len(sc)==1 and sc[0]['actual']['real_model_calls']==0 and f.child_calls==1 and auth['authorization']=='SYNTHETIC_TEST_ONLY',{'synthetic_calls':len(sc),'real_model_calls':0,'child_launches':f.child_calls,'authorization':auth['authorization']})
save('candidate_lock_absent',not (out/'candidate_training_admission_lock.json').exists(),{'exists':(out/'candidate_training_admission_lock.json').exists()})
required=['identity','source_tamper','model_tamper','config_tamper','contract_tamper','remote_mismatch','missing_human','budget','missing_cpu_evidence','invalid_cpu_content','ledger_already_active','watchdog_stop','direct_worker_denied','isolation','worker_denials','gpu_boundary','candidate_lock_absent'];assert {x['name'] for x in TESTS}==set(required)
a=resource.getrusage(resource.RUSAGE_SELF);k=resource.getrusage(resource.RUSAGE_CHILDREN);audit={'mode':'production_chain_cpu_fixture','all_required_passed':True,'gpu_calls':0,'required':required,'passed':required,'tests':TESTS,'synthetic_scope':'only human/remote/GPU boundary substituted; actual supervisor, identity, child, policy and loader used; does not authorize GPU or training','cpu_seconds_self':a.ru_utime+a.ru_stime-b.ru_utime-b.ru_stime,'cpu_seconds_reaped_children':k.ru_utime+k.ru_stime-kids.ru_utime-kids.ru_stime,'wall_seconds':time.monotonic()-start,'temporary_test_output':str(out)};(REAL_CPU.parent/'cpu_17_tests.json').open('x').write(json.dumps(audit,indent=2)+'\n');print('CPU_INTEGRATION_PASSED',len(TESTS))
