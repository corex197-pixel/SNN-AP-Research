"""Actual stage supervisors and confined worker; only synthetic validation files."""
import os,sys,json,time,resource,subprocess,tempfile
from pathlib import Path
import numpy as np
import supervisor as S,model_access as M
R=S.ROOT;B=S.BASE;D=B/'cpu-entry-006';D.mkdir(exist_ok=False);start=time.monotonic();r0=resource.getrusage(resource.RUSAGE_SELF);c0=resource.getrusage(resource.RUSAGE_CHILDREN);tests=[];real_cpu=S.CPU;S.CPU=R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/continuation-007/cpu_evidence.json';source_sha=S.sha(S.SOURCE);contract_sha=S.sha(S.CONTRACT);models_sha=S.sha(S.MODELS)
class Fixture(S.Real):
 authorization='SYNTHETIC_TEST_ONLY'
 def __init__(self,label):self.label=label;self.approve=True;self.launches=0;self.fake_data=None;self.fake_sha=None;self.endpoint_case=None;self.actual_review=False
 def ledger(self,stage):return D/(self.label+'-'+stage+'-ledger.json')
 def verify_cpu(self):pass
 def review(self,stage,ident):
  if self.actual_review:return S.Real.review(self,stage,ident)
  if self.endpoint_case:
   q=D/self.label;q.mkdir();c=json.loads(S.CONTRACT.read_text());required=c['endpoint']['required_checks'];records=[{'name':x,'status':'PASSED','actual':{'synthetic':True}} for x in required];case=self.endpoint_case
   if case=='missing_forward':records=[x for x in records if x['name']!='reload_exact_A2']
   if case=='missing_check':records=[x for x in records if x['name']!='state_and_file_protection']
   result=q/'result.json';budget=q/'budget.json';ledger=q/'ledger.json';lock=q/'lock.json';review=q/'review.json'
   result.write_text(json.dumps({'backend':'run','synthetic':case=='synthetic','records':records}));budget.write_text(json.dumps({'exit_code':0,'timeout':None,'gpu_wall_seconds':1,'measured_cpu_seconds':1}));ledger.write_text(json.dumps({'state':'FINISHED','stage':'endpoint','exit_code':0,'timeout':None,'gpu_wall_seconds':1,'measured_cpu_seconds':1}));auth=q/'authorization.json';auth.write_text(json.dumps({'authorization':'interactive exact challenge','scope':'EXP-035 endpoint','identities':{'contract_sha256':ident['contract_sha256'],'models_sha256':S.sha(S.MODELS),'source_sha256':S.sha(S.SOURCE)},'gpu_cap':120,'cpu_cap':600}));lock.write_text(json.dumps({'kind':'candidate_evaluation_admission','valid_evaluation_admission':False,'formal_evaluation_authorized':False,'contract_sha256':ident['contract_sha256'],'models_sha256':S.sha(S.MODELS),'source_sha256':S.sha(S.SOURCE),'authorization_sha256':S.sha(auth),'worker_result_sha256':S.sha(result),'budget_sha256':S.sha(budget),'supervisor_ledger_sha256':S.sha(ledger)}));review.write_text(json.dumps({'status':'PENDING' if case=='unreviewed' else 'INDEPENDENT_REVIEW_PASSED','endpoint_lock_sha256':S.sha(lock),'contract_sha256':ident['contract_sha256'],'reviewer_statement':'synthetic fixture only','review_date_utc':'2000-01-01'}))
   ident.update(S.check_endpoint_evidence(lock,result,budget,ledger,review,ident['contract_sha256']))
  ident['source_review_sha256']='0'*64
  if stage=='evaluate':ident.setdefault('endpoint_lock_sha256','1'*64);ident.setdefault('endpoint_review_sha256','2'*64)
  return []
 def remote(self,commit,paths):pass
 def confirm(self,c):return self.approve
 def gpu(self,uuid):pass
 def child(self,out,rid,stage,env,fd):
  self.launches+=1;env['ROUND047_FAKE_DATA']=str(self.fake_data);env['ROUND047_FAKE_SHA']=self.fake_sha or S.sha(self.fake_data);return subprocess.Popen([sys.executable,'-u',str(R/'experiments/ROUND-047/cpu_worker.py'),str(out),rid,stage],cwd=R,env=env,pass_fds=(fd,),close_fds=True,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
def record(name,fn):
 try:tests.append({'name':name,'passed':True,'actual':fn()})
 except Exception as e:tests.append({'name':name,'passed':False,'actual':{'error':repr(e)}})
def run(f,stage='evaluate',rid='EXP-035-EVAL-988'):return S.run(f,stage,rid,'0'*40,'GPU-'+'0'*36,120,600)
def rejected(fn,f):
 try:fn()
 except (PermissionError,ValueError,FileNotFoundError,OSError,AssertionError,KeyError,RuntimeError) as e:
  assert f.launches==0;return {'rejected':True,'reason':str(e),'validation_loader_calls':0,'evaluation_calls':0,'actual_supervisor':True}
 raise AssertionError('unexpected acceptance')
def missing_endpoint():
 old=M.sha;target=json.loads(S.MODELS.read_text())['A2']['path'];f=Fixture('missing')
 try:
  def fake(p):
   if str(p)==target:raise FileNotFoundError('synthetic missing A2')
   return old(p)
  M.sha=fake;return rejected(lambda:run(f),f)
 finally:M.sha=old
def endpoint_hash():
 old=M.sha;target=json.loads(S.MODELS.read_text())['A2']['path'];f=Fixture('hash')
 try:M.sha=lambda p:'0'*64 if str(p)==target else old(p);return rejected(lambda:run(f),f)
 finally:M.sha=old
def case(label):
 f=Fixture(label);f.endpoint_case=label;return rejected(lambda:run(f),f)
def incomplete_training():
 old=S.TRAIN_LEDGER;f=Fixture('incomplete')
 try:
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'ledger.json';p.write_text('{"state":"RUNNING","exit_code":0}');S.TRAIN_LEDGER=p;return rejected(lambda:run(f),f)
 finally:S.TRAIN_LEDGER=old
def source_config():
 old=S.SOURCE;hashfn=S.sha;f=Fixture('source');g=Fixture('config')
 try:
  with tempfile.TemporaryDirectory() as t:
   p=Path(t)/'source.json';v=json.loads(old.read_text());v['sources'][0]['sha256']='0'*64;p.write_text(json.dumps(v));S.SOURCE=p;x=rejected(lambda:run(f),f);S.SOURCE=old
   S.sha=lambda p:'0'*64 if str(p).endswith('/experiments/EXP-035/config.json') else hashfn(p);y=rejected(lambda:run(g),g)
   return {'rejected':x['rejected'] and y['rejected'],'source_rejected':True,'config_rejected':True,'validation_loader_calls':0,'evaluation_calls':0}
 finally:S.SOURCE=old;S.sha=hashfn
def missing_human():
 f=Fixture('human');f.approve=False;return rejected(lambda:run(f),f)
def unreviewed_source():
 f=Fixture('unreviewed_source');f.actual_review=True;return rejected(lambda:run(f),f)
def direct_worker():
 env=os.environ.copy();env.pop('ROUND047_CONTROL_FD',None);env['CUDA_VISIBLE_DEVICES']='';p=subprocess.run([sys.executable,str(R/'experiments/ROUND-047/worker.py'),'/tmp/not-used','EXP-035-EVAL-999','evaluate'],env=env,text=True,capture_output=True,timeout=45);assert p.returncode!=0 and 'supervisor authorization required' in p.stderr;return {'rejected':True,'validation_loader_calls':0,'evaluation_calls':0,'exit_code':p.returncode}
def ledger_conflict():
 f=Fixture('conflict');p=f.ledger('evaluate');p.write_text('{"state":"RUNNING"}')
 return rejected(lambda:run(f),f)
def validation_identity():
 with tempfile.TemporaryDirectory(prefix='exp035-r47-bad-') as t:
  p=Path(t)/'synthetic.npz';np.savez(p,marker=np.array([47]));f=Fixture('validation_hash');f.fake_data=p;f.fake_sha='0'*64;rid='EXP-035-EVAL-983'
  try:run(f,rid=rid);raise AssertionError('bad validation identity accepted')
  except RuntimeError:pass
  out=S.output_path('evaluate',rid);counts=json.loads((out/'cpu_fixture_counters.json').read_text());assert f.launches==1 and counts=={'loader_constructions':0,'backend_calls':0} and not (out/'candidate_evaluation_admission_lock.json').exists()
  return {'rejected':True,'validation_loader_calls':0,'evaluation_calls':0,'synthetic_file_only':True,'actual_worker':True}
record('missing_endpoint',missing_endpoint);record('endpoint_hash',endpoint_hash);record('missing_forward_evidence',lambda:case('missing_forward'));record('incomplete_training',incomplete_training);record('unreviewed_endpoint',lambda:case('unreviewed'));record('source_config',source_config);record('missing_human',missing_human);record('validation_identity',validation_identity);record('direct_worker',direct_worker);record('ledger_conflict',ledger_conflict);record('missing_check',lambda:case('missing_check'));record('synthetic_not_authorized',lambda:case('synthetic'))
def positive(stage,rid,label):
 with tempfile.TemporaryDirectory(prefix='exp035-r47-ok-') as t:
  p=Path(t)/'data.npz';np.savez(p,marker=np.array([47]));f=Fixture(label);f.fake_data=p;result=run(f,stage,rid);out=S.output_path(stage,rid);iso=json.loads((out/'worker_isolation.json').read_text());wr=json.loads((out/'worker_result.json').read_text());counts=json.loads((out/'cpu_fixture_counters.json').read_text());assert result['exit_code']==0 and f.launches==1 and len(iso['workers'])==4 and all(len(v['denials'])==8 and all(x['errno']==13 for x in v['denials']) for v in iso['workers'].values()) and wr['synthetic'] is True and counts=={'loader_constructions':1,'backend_calls':1} and not (out/'candidate_evaluation_admission_lock.json').exists()
  return {'workers':4,'denied_each':8,'real_model_calls':0,'real_validation_access':0,'candidate_lock_exists':False,'output':str(out)}
record('positive_endpoint',lambda:positive('endpoint','EXP-035-ENDPOINT-995','positive_endpoint'));record('positive_evaluation',lambda:positive('evaluate','EXP-035-EVAL-995','positive_evaluation'))
def paired_statistics():
 import importlib.util
 spec=importlib.util.spec_from_file_location('round047_statistics_test',R/'experiments/ROUND-036/statistics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 labels=[0,1,2,3];base=[{'sample_id':i,'label':i,'prediction':i,'correct':1,'ce':.1*i} for i in labels];groups={g:[dict(x) for x in base] for g in ['A0','A1','A2','B0','B1','B2','B3']};groups['B2'][0]['correct']=0;groups['B2'][0]['prediction']=3
 x=m.paired(groups,replicates=2000,seed=20261128);y=m.paired(groups,replicates=2000,seed=20261128);assert x==y and x['B2-B3']['accuracy_delta_pp']==-25.0 and x['B2-B3']['SOP_ci']=='NA'
 groups['B3'][0]['label']=9
 try:m.paired(groups,replicates=2);raise AssertionError('unpaired label accepted')
 except ValueError:pass
 return {'deterministic':True,'unpaired_rejected':True,'replicates':2000,'seed':20261128,'synthetic_only':True}
def precision_contract():
 ep=(R/'experiments/ROUND-047/endpoint.py').read_text();ev=(R/'experiments/ROUND-047/evaluate.py').read_text();core=(R/'experiments/ROUND-047/evaluation_core.py').read_text();assert all(x in ep and x in ev for x in ['allow_tf32=False','is_autocast_enabled()','torch.float32']) and 'torch.isfinite(zt)' in core and "'peak_allocated_bytes'" in ev
 return {'static_checks_pass':True,'gpu_calls':0,'actual_runtime':'PENDING'}
record('paired_statistics',paired_statistics);record('precision_contract',precision_contract)
a=resource.getrusage(resource.RUSAGE_SELF);b=resource.getrusage(resource.RUSAGE_CHILDREN);d={'mode':'ROUND047_REAL_ENTRY_CPU_FIXTURE','tests':tests,'passed':[x['name'] for x in tests if x['passed']],'gpu_calls':0,'real_model_forward':0,'real_validation_access':0,'fixed_identities':{'source_sha256':source_sha,'contract_sha256':contract_sha,'models_sha256':models_sha},'cpu_seconds_self':a.ru_utime+a.ru_stime-r0.ru_utime-r0.ru_stime,'cpu_seconds_children':b.ru_utime+b.ru_stime-c0.ru_utime-c0.ru_stime,'wall_seconds':time.monotonic()-start,'limitations':'review, human and GPU boundary use explicit synthetic fixtures; actual stage supervisor and worker are exercised; no actual inference; polling may miss reaped children'};S.CPU=real_cpu
with real_cpu.open('x') as f:json.dump(d,f,indent=2)
print(json.dumps(d));sys.exit(0 if all(x['passed'] for x in tests) else 1)
