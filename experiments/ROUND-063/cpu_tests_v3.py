"""Screen entry tests: actual object evidence, controlled reviewer substitution, synthetic compute."""
import os,sys,json,time,resource,tempfile,subprocess,hashlib,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2];spec=importlib.util.spec_from_file_location('r063_supervisor_test',R/'experiments/ROUND-063/supervisor.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);D=s.I;T=D/'cpu-screen-entry-003';T.mkdir(exist_ok=False);source_sha=s.old.sha(s.SOURCE);start=resource.getrusage(resource.RUSAGE_SELF);ch0=resource.getrusage(resource.RUSAGE_CHILDREN);wall=time.monotonic();tests=[]
def test(n,fn):
 try:tests.append({'name':n,'passed':True,'actual':fn()})
 except Exception as e:tests.append({'name':n,'passed':False,'error':repr(e)})
placeholder=T/'synthetic_cpu.json';placeholder.write_text(json.dumps({'mode':'SYNTHETIC_CPU_SCREEN_ENTRY','all_passed':True,'gpu_calls':0,'real_model_forward':0,'source_sha256':source_sha}));s.CPU=placeholder
class Fake(s.Real):
 authorization='SYNTHETIC_TEST_ONLY'
 def __init__(self):self.approve=True;self.previous={'gpu_wall_seconds':0,'measured_cpu_seconds':0};self.launches=0;self.data=None
 def verify(self,ids,stage):ids.update(entry_review_sha256='a'*64,object_lock_sha256='b'*64,object_review_sha256='c'*64,C2_sha256='102773611cc5608f3f80aaec8bc718d2e313191d5df9daf034126e2156c23ed1',C2_path=str(s.BASE/'runs/EXP-036-OBJECTS-001/C2.pth'),C2_deleted=s.old.read(s.O/'candidate_models.json')['C2_deleted']);return [],self.previous
 def remote(self,commit,paths):pass
 def confirm(self,c):return self.approve
 def gpu(self,u):pass
 def child(self,out,rid,stage,env,fd):
  self.launches+=1;env['ROUND063_FAKE_DATA']=str(self.data);return subprocess.Popen([sys.executable,'-u',str(R/'experiments/ROUND-063/cpu_worker.py'),str(out),rid,stage],cwd=R,env=env,pass_fds=(fd,),close_fds=True,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
def reject(f,call):
 try:call()
 except (ValueError,PermissionError,FileNotFoundError,RuntimeError,OSError) as e:assert f.launches==0;return str(e)
 raise AssertionError('incorrect acceptance')
def run(f,rid,gpu=30,cpu=90):return s.run(f,rid,'0'*40,'GPU-'+'0'*36,gpu,cpu)
def fixture_review(path,ids):path.write_text(json.dumps({'status':'INDEPENDENT_REVIEW_PASSED','lock_sha256':s.old.sha(s.LOCK),'contract_sha256':ids['contract_sha256'],'object_source_sha256':s.OBJECT_SOURCE,'evidence_scope':'REVISED_OBJECT_PROTOCOL','reviewer_statement':'SYNTHETIC TEST ONLY, NOT ACTUAL REVIEW','review_date_utc':'2000-01-01'}))
def identities():
 ids=s.identities();assert ids['object_source_sha256']==s.OBJECT_SOURCE and ids['source_sha256']==source_sha;return {'object_and_screen_sources_separate':True,'object_lock_sha256':s.old.sha(s.LOCK)}
def missing_object_review():
 ids=s.identities()
 try:s.verify_object(ids);raise AssertionError('review missing accepted')
 except PermissionError as e:assert 'independent object review missing' in str(e);return {'rejected':True,'reason':str(e)}
def object_real_evidence():
 ids=s.identities()
 with tempfile.TemporaryDirectory(prefix='r063-review-fixture-') as tmp:
  review=Path(tmp)/'synthetic_review.json';fixture_review(review,ids);paths,budget=s.verify_object(ids,review);assert len(paths)>=44 and budget['exit_code']==0
 return {'actual_object_evidence_verified':True,'review_is_temporary_synthetic':True,'candidate_lock_unchanged':True,'paths':len(paths)}
def tamper():
 results={};orig=s.old.sha
 try:
  for name,target in [('lock',s.LOCK),('object_record',s.O/'C1-batch-00.json'),('resource_ledger',s.BASE/'runs/EXP-036-INTEGRATION-002/objects_live_ledger.json'),('screen_source',R/'experiments/ROUND-063/worker.py')]:
   ids=s.identities();s.old.sha=lambda p,t=target:'0'*64 if Path(p).resolve()==t.resolve() else orig(p)
   try:
    if name=='screen_source':s.identities()
    else:
     with tempfile.TemporaryDirectory(prefix='r063-review-test-') as tmp:
      rev=Path(tmp)/'review.json';fixture_review(rev,ids);s.verify_object(ids,rev)
    raise AssertionError('tampering accepted '+name)
   except PermissionError as e:results[name]=str(e)
   finally:s.old.sha=orig
  return {'all_rejected':True,'reasons':results}
 finally:s.old.sha=orig
def fake_old_lock():
 orig=s.EXPECTED_LOCK
 try:
  s.EXPECTED_LOCK='0'*64
  try:s.verify_object(s.identities());raise AssertionError('wrong lock accepted')
  except PermissionError as e:return {'wrong_lock_rejected':True,'reason':str(e)}
 finally:s.EXPECTED_LOCK=orig
def direct_worker():
 env={**os.environ,'CUDA_VISIBLE_DEVICES':''};env.pop('ROUND063_CONTROL_FD',None)
 with tempfile.TemporaryDirectory() as tmp:
  (Path(tmp)/'authorization.json').write_text('{}');p=subprocess.run([sys.executable,str(R/'experiments/ROUND-063/worker.py'),tmp,'EXP-036-SCREEN-946','screen'],env=env,text=True,capture_output=True,timeout=30);assert p.returncode!=0 and 'supervisor authorization required' in p.stderr
 return {'rejected':True,'exit_code':p.returncode}
def screen_loop():
 p=subprocess.run([sys.executable,str(R/'experiments/ROUND-063/screen_fixture.py')],capture_output=True,text=True,timeout=60,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'});assert p.returncode==0,p.stderr;v=json.loads(p.stdout.strip().splitlines()[-1]);assert len(v['positive']['completed_groups'])==5 and v['positive']['gates_created'] and not any(v[x]['gates_created'] for x in ['failure','labels','order']);return {'actual_screen_group_loop':v,'synthetic_only':True}
def no_human():
 f=Fake();f.approve=False;return {'rejected':True,'reason':reject(f,lambda:run(f,'EXP-036-SCREEN-946'))}
def budget():
 f=Fake();f.previous={'gpu_wall_seconds':299,'measured_cpu_seconds':0};return {'rejected':True,'reason':reject(f,lambda:run(f,'EXP-036-SCREEN-946',2,90))}
def positive():
 old_i=s.old.I
 try:
  s.old.I=T/'positive-ledger';s.old.I.mkdir();f=Fake()
  with tempfile.TemporaryDirectory(prefix='r063-data-') as tmp:
   f.data=Path(tmp)/'synthetic.bin';f.data.write_bytes(b'ROUND063-SYNTHETIC-ONLY');rid='EXP-036-SCREEN-946';v=run(f,rid);out=R/'experiments/EXP-036/runs'/rid;w=json.loads((out/'worker_result.json').read_text());iso=json.loads((out/'worker_isolation.json').read_text());assert v['exit_code']==0 and w['synthetic'] is True and len(iso['workers'])==4 and not (out/'screen_gates.json').exists();return {'actual_supervisor_and_confined_worker':True,'four_workers':4,'synthetic_only':True,'no_scientific_gate_generated':True}
 finally:s.old.I=old_i
def failure(timeout=False):
 old_i=s.old.I
 class F(Fake):
  def child(self,out,rid,stage,env,fd):
   self.launches+=1;cmd='import time;time.sleep(3)' if timeout else 'import sys;sys.exit(7)';return subprocess.Popen([sys.executable,'-c',cmd],cwd=R,env=env,pass_fds=(fd,),close_fds=True,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
 try:
  s.old.I=T/('timeout-ledger' if timeout else 'failure-ledger');s.old.I.mkdir();f=F();rid='EXP-036-SCREEN-948' if timeout else 'EXP-036-SCREEN-947'
  try:run(f,rid,1 if timeout else 30,90);raise AssertionError('bad worker accepted')
  except (RuntimeError,BrokenPipeError):pass
  out=R/'experiments/EXP-036/runs'/rid;assert not (out/'screen_gates.json').exists();p=out/'budget_finished.json';v=json.loads(p.read_text()) if p.exists() else {};assert (v.get('timeout')=='gpu_wall') if timeout else (v.get('exit_code',7)!=0);return {'no_gates':True,'budget':v}
 finally:s.old.I=old_i
def old_contract_and_synthetic_lock():
 orig=s.old.read;results={}
 try:
  for case in ['old_contract','synthetic_kind']:
   def substitute(p,case=case):
    v=orig(p)
    if Path(p).resolve()==s.LOCK.resolve():
     v=dict(v)
     if case=='old_contract':v['contract_sha256']='1694f9ee22594feaf5fb6b5d41df313fb530cdee3d35ee8ddf915ffd6411a73d'
     else:v['kind']='SYNTHETIC_ONLY'
    return v
   ids=s.identities();s.old.read=substitute
   try:s.verify_object(ids);raise AssertionError('invalid lock accepted')
   except PermissionError as e:results[case]=str(e)
   finally:s.old.read=orig
  return {'both_rejected':True,'reasons':results}
 finally:s.old.read=orig
def missing_screen_review():
 original=s.verify_object;ids=s.identities()
 with tempfile.TemporaryDirectory(prefix='r063-review-') as tmp:
  review=Path(tmp)/'object_review.json';fixture_review(review,ids)
  try:
   s.verify_object=lambda values:original(values,review)
   try:s.Real().verify(ids,'screen');raise AssertionError('missing screen review accepted')
   except PermissionError as e:assert 'screen entry review missing' in str(e);return {'rejected':True,'reason':str(e),'object_review_fixture_temporary':True}
  finally:s.verify_object=original
def output_protection():
 old_runs=s.old.RUNS;old_i=s.old.I
 try:
  s.old.RUNS=T/'protected-runs';s.old.RUNS.mkdir();s.old.I=T/'protected-ledger';s.old.I.mkdir();existing=s.old.RUNS/'EXP-036-SCREEN-946';existing.mkdir();marker=existing/'existing.txt';marker.write_text('preserve');f=Fake();reason=reject(f,lambda:run(f,'EXP-036-SCREEN-946'));assert marker.read_text()=='preserve';return {'rejected':True,'existing_output_unchanged':True,'reason':reason}
 finally:s.old.RUNS=old_runs;s.old.I=old_i
def remote_identity_mismatch():
 orig=s.old.subprocess.check_output
 try:
  def mock(cmd,*a,**kw):
   if len(cmd)>1 and cmd[1]=='ls-remote':return 'f'*40+' refs/heads/'+s.old.BRANCH+'\n'
   return orig(cmd,*a,**kw)
  s.old.subprocess.check_output=mock;head=orig(['git','rev-parse','HEAD'],cwd=R,text=True).strip()
  try:s.Real().remote(head,[]);raise AssertionError('wrong remote accepted')
  except PermissionError as e:assert 'remote branch mismatch' in str(e);return {'wrong_remote_rejected':True}
 finally:s.old.subprocess.check_output=orig
def object_entry_review_tampering():
 ids=s.identities();orig=s.old.sha;target=s.BASE/'runs/EXP-036-INTEGRATION-002/entry_review_round061.json'
 try:
  s.old.sha=lambda p:'0'*64 if Path(p).resolve()==target.resolve() else orig(p)
  try:s.verify_object(ids);raise AssertionError('changed object entry review accepted')
  except PermissionError as e:assert 'historical object entry review or source mismatch' in str(e);return {'rejected':True,'reason':str(e)}
 finally:s.old.sha=orig
for n,f in [('object_entry_review_tampering',object_entry_review_tampering),('old_contract_and_synthetic_lock',old_contract_and_synthetic_lock),('missing_screen_review',missing_screen_review),('output_protection',output_protection),('remote_identity_mismatch',remote_identity_mismatch),('identities',identities),('missing_object_review',missing_object_review),('actual_object_evidence',object_real_evidence),('tamper_rejection',tamper),('old_lock_rejection',fake_old_lock),('direct_worker',direct_worker),('screen_group_loop',screen_loop),('missing_human',no_human),('budget_conflict',budget),('synthetic_supervisor_worker',positive),('failure_preservation',lambda:failure(False)),('timeout_preservation',lambda:failure(True))]:test(n,f)
a=resource.getrusage(resource.RUSAGE_SELF);b=resource.getrusage(resource.RUSAGE_CHILDREN);out={'mode':'SYNTHETIC_CPU_SCREEN_ENTRY','source_sha256':source_sha,'tests':tests,'passed':sum(x['passed'] for x in tests),'all_passed':all(x['passed'] for x in tests),'gpu_calls':0,'real_model_forward':0,'real_images_read':False,'cpu_seconds_self':a.ru_utime+a.ru_stime-start.ru_utime-start.ru_stime,'cpu_seconds_waited_children':b.ru_utime+b.ru_stime-ch0.ru_utime-ch0.ru_stime,'wall_seconds':time.monotonic()-wall,'limitations':'object review synthetic and temporary for validator only; screen human, remote, GPU and model evaluation are substitutes; actual object files, actual supervisor, Landlock and group loop verified separately; no real screening'}
with (D/'cpu_entry_tests_v3.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out));sys.exit(0 if out['all_passed'] else 1)
