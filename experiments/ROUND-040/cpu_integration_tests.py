"""Limited CPU-only tests of the real supervision and confinement paths."""
import os,sys,json,subprocess,resource,tempfile,time
from pathlib import Path
import supervisor as s
from metrics import compare
import numpy as np
R=s.ROOT; started=time.monotonic(); before=resource.getrusage(resource.RUSAGE_SELF);before_ch=resource.getrusage(resource.RUSAGE_CHILDREN);rows=[]
def rec(name,fn):
 try:
  v=fn();rows.append({'name':name,'passed':True,'actual':v});print(name,'PASS',flush=True)
 except Exception as e:
  rows.append({'name':name,'passed':False,'actual':{'error':repr(e)}});print(name,'FAIL',repr(e),flush=True)
def rejected(f):
 try:f()
 except (PermissionError,ValueError,FileExistsError,TimeoutError):return {'rejected':True,'real_model_calls':0}
 raise AssertionError('expected rejection')
class Fixture(s.Real):
 authorization_source='CPU_FIXTURE_ONLY'
 def ledger_path(self):return s.RUN/'cpu_fixture_live_ledger.json'
 def remote(self,commit,paths):pass
 def verify_cpu(self,e):pass
 def confirm(self,c):return True
 def gpu(self,uuid):pass
 def child(self,out,rid,env,fd):
  return subprocess.Popen([sys.executable,'-u',str(R/'experiments/ROUND-040/cpu_worker.py'),str(out),rid],cwd=R,env=env,close_fds=True,pass_fds=(fd,),start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
fixture=Fixture();rid='EXP-035-BATCH-DIAG-901';fakecommit='0'*40;uuid='GPU-00000000-0000-0000-0000-000000000000'
def attempt(svc=fixture,gpu=120,cpu=600):return s.run(svc,rid,fakecommit,uuid,gpu,cpu)
rec('fixed_identities',s.identity)
def tamper_ledger():
 orig=s.LEDGER
 try:
  with tempfile.TemporaryDirectory() as tmp:
   s.LEDGER=Path(tmp)/'ledger.json';s.LEDGER.write_text('{}');return rejected(s.identity)
 finally:s.LEDGER=orig
rec('prior_ledger_tamper',tamper_ledger)
def tamper_source():
 orig=s.MANIFEST
 try:
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'manifest.json';m=json.loads(orig.read_text());m['sources'][0]['sha256']='0'*64;p.write_text(json.dumps(m));s.MANIFEST=p;return rejected(s.identity)
 finally:s.MANIFEST=orig
rec('source_tamper',tamper_source)
class NoRemote(Fixture):
 def remote(self,*args):raise PermissionError('fixture remote mismatch')
rec('remote_mismatch',lambda:rejected(lambda:attempt(NoRemote())))
class NoHuman(Fixture):
 def confirm(self,*args):return False
rec('missing_human',lambda:rejected(lambda:attempt(NoHuman())))
rec('budget',lambda:rejected(lambda:attempt(gpu=121)))
sys.path.insert(0,str(R/'experiments/ROUND-038'));import policy
rec('protected_ancestor',lambda:rejected(lambda:policy.allowed_policy([], [R/'experiments'])))
def direct():
 env=os.environ.copy();env.pop('ROUND040_CONTROL_FD',None);p=subprocess.run([sys.executable,str(R/'experiments/ROUND-040/worker.py'),'/tmp/not-used','EXP-035-BATCH-DIAG-999'],cwd=R,env=env,capture_output=True,text=True,timeout=60);assert p.returncode!=0 and 'supervisor human authorization required' in p.stderr;return {'rejected':True,'real_model_calls':0}
rec('direct_worker_denied',direct)
def positive():
 result=attempt();out=Path(result['output']);i=json.loads((out/'isolation.json').read_text());boundary=json.loads((out/'synthetic_boundary.json').read_text());workers=i['workers'];assert len(workers)==4 and boundary['real_model_calls']==0
 den=i['main_denials'];assert len(den)==8 and all(x['errno']==13 for x in den)
 assert all(len(w['denials'])==8 and all(q['errno']==13 for q in w['denials']) for w in workers.values())
 return {'workers':4,'real_model_calls':0,'synthetic_boundary':1,'main_paths':[x['path'] for x in den],'all_errno_13':True,'worker_records':workers,'resource':result}
rec('actual_loader_boundary',positive)
def nonfinite():
 x=compare(np.array([[np.nan,np.inf]],dtype=np.float32),np.zeros((1,2),dtype=np.float32));assert x['normalized'] is None and x['left']['nan']==1 and x['left']['posinf']==1;return {'nonfinite_preserved':True}
rec('nonfinite_logic',nonfinite)
def candidate():
 out=s.output_path(rid);assert not list(out.glob('*lock*')) and not (out/'status.json').exists();return {'exists':False}
rec('candidate_lock_absent',candidate)
a=resource.getrusage(resource.RUSAGE_SELF);b=resource.getrusage(resource.RUSAGE_CHILDREN);total=a.ru_utime+a.ru_stime-before.ru_utime-before.ru_stime+b.ru_utime+b.ru_stime-before_ch.ru_utime-before_ch.ru_stime
result={'mode':'diagnostic_production_chain_cpu_fixture','required':[r['name'] for r in rows],'passed':[r['name'] for r in rows if r['passed']],'tests':rows,'gpu_calls':0,'real_model_calls':0,'cpu_seconds_measured':total,'wall_seconds':time.monotonic()-started,'limitations':'CPU usage includes this process and waited children; may omit reaped grandchildren'}
with (s.RUN/'cpu_entry_tests.json').open('w') as f:json.dump(result,f,indent=2)
if not all(r['passed'] for r in rows):sys.exit(1)
