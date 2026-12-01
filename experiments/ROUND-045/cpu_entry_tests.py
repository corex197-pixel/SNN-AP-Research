"""Production supervisor and real confined worker with CPU-only boundary substitution."""
import os,sys,json,time,subprocess,resource,tempfile,copy
from pathlib import Path
import supervisor as S,admission as A
from policy import allowed_policy
R=A.ROOT;BASE=A.BASE;outbase=BASE/'cpu-entry-009';outbase.mkdir(exist_ok=False);tests=[];start=time.monotonic();b=resource.getrusage(resource.RUSAGE_SELF);k=resource.getrusage(resource.RUSAGE_CHILDREN);actual_cpu=A.CPU;A.CPU=ROOT_CPU=R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/continuation-007/cpu_evidence.json'
class Fixture(S.Real):
 authorization_source='SYNTHETIC_TEST_ONLY'
 def __init__(self):self.allow=True;self.launches=0
 def ledger(self):return outbase/'synthetic_live_ledger.json'
 def review(self,commit,ident):return {'review_sha256':'0'*64,'review_statement':'CPU fixture only; not real review'}
 def verify_cpu(self):pass
 def confirm(self,challenge):return self.allow
 def gpu(self,uuid):pass
 def child(self,out,rid,env,fd):
  self.launches+=1;return subprocess.Popen([sys.executable,'-u',str(R/'experiments/ROUND-045/cpu_worker.py'),str(out),rid],cwd=R,env=env,close_fds=True,pass_fds=(fd,),start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
def record(n,f):
 try:tests.append({'name':n,'passed':True,'observed':f()})
 except Exception as e:tests.append({'name':n,'passed':False,'error':repr(e)})
def denied(fn):
 try:fn()
 except (PermissionError,ValueError,OSError) as e:return {'rejected':True,'error':str(e),'real_model_calls':0}
 raise AssertionError('unexpected acceptance')
def preflight():
 old=A.CANDIDATE;run=A.RUN
 try:
  A.CANDIDATE='0'*64;x=denied(A.verify_identity);A.CANDIDATE=old
  with tempfile.TemporaryDirectory(prefix='exp035-r45-missing-') as d:
   A.RUN=Path(d);y=denied(A.verify_identity)
  return {'tampered_rejected':x['rejected'],'missing_rejected':y['rejected'],'real_model_calls':0}
 finally:A.CANDIDATE=old;A.RUN=run
def review_missing():
 ident=A.verify_identity();return denied(lambda:A.verify_review('a'*40,ident))
def run(f,cap=100):return S.run(f,'EXP-035-TRAIN-984','a'*40,'GPU-'+'0'*36,cap,600)
def nohuman():
 f=Fixture();f.allow=False;x=denied(lambda:run(f));assert f.launches==0;return x
def source_config():
 old=A.CONFIG;source=A.MANIFEST
 try:
  with tempfile.TemporaryDirectory(prefix='exp035-r45-') as d:
   p=Path(d)/'bad';p.write_text('{}');A.CONFIG=p;x=denied(A.verify_identity);A.CONFIG=old
   m=json.loads(source.read_text());m['sources'][0]['sha256']='0'*64;p.write_text(json.dumps(m));A.MANIFEST=p;y=denied(A.verify_identity)
   return {'config_rejected':x['rejected'],'source_rejected':y['rejected'],'real_model_calls':0}
 finally:A.CONFIG=old;A.MANIFEST=source
def model_data():
 A.verify_identity();import model_loader
 old=model_loader.FILES['A1'];hashfn=A.sha
 try:
  model_loader.FILES['A1']=(old[0],'0'*64);x=denied(A.verify_identity);model_loader.FILES['A1']=old
  A.sha=lambda p: '0'*64 if str(p).endswith('/data/train.npz') else hashfn(p);y=denied(A.verify_identity)
  return {'model_rejected':x['rejected'],'train_data_rejected':y['rejected'],'real_model_calls':0}
 finally:model_loader.FILES['A1']=old;A.sha=hashfn
def isolate():
 x=denied(lambda:allowed_policy([], [R/'experiments']))
 target=S.output_path('EXP-035-TRAIN-985');target.mkdir(exist_ok=False)
 with tempfile.TemporaryDirectory(prefix='exp035-r45-deny-') as temp:
  env=os.environ.copy();env.update(TMPDIR=temp,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
  p=subprocess.run([sys.executable,str(R/'experiments/ROUND-045/cpu_deny_worker.py'),str(target),'EXP-035-TRAIN-985'],cwd=R,env=env,text=True,capture_output=True,timeout=60)
 assert p.returncode==0 and 'ACTUAL_WORKER_REFUSED_BEFORE_DATASET' in p.stdout and not (target/'synthetic_only.json').exists()
 return {'rejected':x['rejected'],'actual_worker_isolation_failure_rejected':True,'boundary_reached':False}

def direct():
 env=os.environ.copy();env.pop('ROUND045_CONTROL_FD',None);env['CUDA_VISIBLE_DEVICES']='';p=subprocess.run([sys.executable,str(R/'experiments/ROUND-045/worker.py'),'/tmp/no-training','EXP-035-TRAIN-999'],env=env,text=True,capture_output=True,timeout=30);assert p.returncode!=0 and 'supervisor authorization required' in p.stderr;return {'rejected':True,'exit_code':p.returncode}
def budget():
 f=Fixture();a=denied(lambda:run(f,7201));f.ledger().write_text('{"state":"RUNNING"}')
 try:c=denied(lambda:run(f))
 finally:f.ledger().unlink()
 old_sha=A.sha
 try:
  A.sha=lambda p: '0'*64 if str(p).endswith('INTEGRATION-005/preflight_live_ledger.json') else old_sha(p);history=denied(A.verify_identity)
 finally:A.sha=old_sha
 assert f.launches==0;return {'budget_rejected':a['rejected'],'ledger_rejected':c['rejected'],'history_rejected':history['rejected']}

record('preflight_tamper',preflight);record('review_missing',review_missing);record('no_human',nohuman);record('source_config_tamper',source_config);record('model_data_tamper',model_data);record('isolation_failure',isolate);record('direct_worker',direct);record('budget_history',budget)
def positive():
 f=Fixture();result=run(f);p=S.output_path('EXP-035-TRAIN-984');iso=json.loads((p/'worker_isolation.json').read_text());stub=json.loads((p/'synthetic_only.json').read_text());assert result['exit_code']==0 and f.launches==1 and len(iso['workers'])==4 and all(len(x['denials'])==8 and all(v['errno']==13 for v in x['denials']) for x in iso['workers'].values()) and stub['real_model_calls']==0 and stub['result']['actual_train_stage']==str(R/'experiments/ROUND-045/train_stage.py') and stub['result']['actual_training_engine']==str(R/'experiments/ROUND-045/training.py');return {'worker_count':len(iso['workers']),'main_denials':len(iso['main_denials']),'actual_child_launches':f.launches,'real_model_calls':0,'synthetic_output':str(p),'runtime_configuration':iso['runtime_configuration']}
record('synthetic_boundary',positive)
def no_lock():
 p=S.output_path('EXP-035-TRAIN-984');assert not (p/'training_manifest.json').exists() and not list(p.glob('*lock*'));return {'training_manifest_exists':False,'lock_exists':False}
record('no_real_training_lock',no_lock)
def sparsebn_cleanup():
 import torch,ast,inspect,importlib.util
 sys.path.insert(0,str(R/'experiments/ROUND-045'));import runtime
 spec=importlib.util.spec_from_file_location('round045_training_for_cpu_test',R/'experiments/ROUND-045/training.py');training=importlib.util.module_from_spec(spec);spec.loader.exec_module(training)
 from models.submodules.layers import SparseBN,SparseConv2d
 model=torch.nn.Sequential(SparseBN(2),SparseConv2d(2,2,1));before={n:v.clone() for n,v in model.state_dict().items()};model[0].pre_norm_input=torch.tensor([7.]);runtime.clear_ephemeral(model)
 assert model[0].pre_norm_input is None and all(torch.equal(v,model.state_dict()[n]) for n,v in before.items());assert training.clear_ephemeral is runtime.clear_ephemeral
 tree=ast.parse(inspect.getsource(training.fit_group));adjacent=False
 for n in ast.walk(tree):
  body=getattr(n,'body',[])
  if not isinstance(body,list):continue
  for x,y in zip(body,body[1:]):
   if isinstance(x,ast.Expr) and isinstance(x.value,ast.Call) and isinstance(x.value.func,ast.Attribute) and x.value.func.attr=='reset_net' and isinstance(y,ast.Expr) and isinstance(y.value,ast.Call) and isinstance(y.value.func,ast.Name) and y.value.func.id=='clear_ephemeral':adjacent=True
 assert adjacent;return {'cleared':True,'all_parameters_and_persistent_state_equal':True,'actual_training_after_reset':True,'no_forward':True}
def disk_guard():
 from unittest.mock import patch
 from types import SimpleNamespace
 f=Fixture()
 with patch.object(S.shutil,'disk_usage',return_value=SimpleNamespace(free=3*1024**3-1)):x=denied(lambda:run(f))
 assert x['rejected'] and f.launches==0
 with patch.object(S.shutil,'disk_usage',return_value=SimpleNamespace(free=3*1024**3)):assert S.Real().disk()==3*1024**3
 return {'below_3gib_rejected_before_worker':True,'exact_3gib_accepted':True}
def gpu_snapshot_and_group_markers():
 import runtime
 from unittest.mock import patch
 from types import SimpleNamespace
 uuid='GPU-00000000-0000-0000-0000-000000000000'
 with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':uuid}),patch.object(runtime.subprocess,'run',return_value=SimpleNamespace(stdout=uuid+', 23, 1024, 15000')):snap=runtime.shared_gpu_snapshot()
 assert snap['status']=='recorded' and snap['utilization_percent']==23 and 'includes this experiment' in snap['interpretation']
 src=(R/'experiments/ROUND-045/train_stage.py').read_text();assert src.count('shared_gpu_snapshot()')==2 and src.count('utc_now()')==2 and src.index('group_start=')<src.index('fit_group(')<src.index('group_end=')
 return {'synthetic_snapshot_parsed':True,'total_utilization_not_attributed':True,'actual_train_stage_brackets_fit_group':True,'gpu_calls':0}
def candidate_unchanged():
 import hashlib
 p=R/'experiments/EXP-035/runs/EXP-035-PREFLIGHT-002/candidate_training_admission_lock.json';actual=hashlib.sha256(p.read_bytes()).hexdigest();assert actual==A.CANDIDATE
 return {'sha256':actual,'unchanged':True}
record('sparsebn_cleanup',sparsebn_cleanup);record('disk_guard',disk_guard);record('gpu_snapshot_and_group_markers',gpu_snapshot_and_group_markers);record('candidate_unchanged',candidate_unchanged)
t=resource.getrusage(resource.RUSAGE_SELF);q=resource.getrusage(resource.RUSAGE_CHILDREN);d={'mode':'round045_cpu_training_entry','tests':tests,'passed':[x['name'] for x in tests if x['passed']],'gpu_calls':0,'real_model_forward':0,'optimizer_updates':0,'cpu_seconds_self':t.ru_utime+t.ru_stime-b.ru_utime-b.ru_stime,'cpu_seconds_children':q.ru_utime+q.ru_stime-k.ru_utime-k.ru_stime,'wall_seconds':time.monotonic()-start,'limitations':'fixture substitutes external review, human and GPU boundary only; no actual training; short/reaped descendants may be undercounted'};A.CPU=actual_cpu
with actual_cpu.open('x') as f:json.dump(d,f,indent=2)
print(json.dumps(d));sys.exit(0 if all(x['passed'] for x in tests) else 1)
