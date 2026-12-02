"""Actual EXP-036 supervisor and confined worker; synthetic data only."""
import os,sys,json,time,resource,tempfile,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments/ROUND-054'),str(R/'experiments/ROUND-043')]
import supervisor as S
from metrics import gates
import numpy as np
T=S.I/'cpu-entry-004';T.mkdir(exist_ok=False);start=resource.getrusage(resource.RUSAGE_SELF);child0=resource.getrusage(resource.RUSAGE_CHILDREN);wall=time.monotonic();tests=[];real_cpu=S.CPU;S.CPU=S.BASE/'cpu_tests.json'
def test(n,fn):
 try:tests.append({'name':n,'passed':True,'actual':fn()})
 except Exception as e:tests.append({'name':n,'passed':False,'actual':{'error':repr(e)}})
ids=S.identity()
class Fake(S.Real):
 authorization='SYNTHETIC_TEST_ONLY'
 def __init__(self):self.approve=True;self.data=None;self.launches=0;self.previous={'gpu_wall_seconds':0,'measured_cpu_seconds':0}
 def verify(self,ident,stage):
  ident['entry_review_sha256']='a'*64
  if stage=='screen':ident.update(object_lock_sha256='b'*64,object_review_sha256='c'*64,C2_sha256='d'*64,C2_path=str(R/'experiments/EXP-036/models/C1.pth'),C2_deleted=list(range(16)))
  return [],self.previous
 def remote(self,commit,paths):pass
 def confirm(self,c):return self.approve
 def gpu(self,u):pass
 def child(self,out,rid,stage,env,fd):
  self.launches+=1;env['ROUND054_FAKE_DATA']=str(self.data);env['ROUND054_FAKE_SHA']=S.sha(self.data);return subprocess.Popen([sys.executable,'-u',str(R/'experiments/ROUND-054/cpu_worker.py'),str(out),rid,stage],cwd=R,env=env,pass_fds=(fd,),close_fds=True,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
def rejected(f,fun):
 try:fun()
 except (ValueError,PermissionError,FileNotFoundError,OSError,RuntimeError,KeyError) as e:
  assert f.launches==0;return {'rejected':True,'reason':str(e),'real_loader_calls':0,'real_gpu_calls':0}
 raise AssertionError('accepted')
def stage(f,stage='objects',rid='EXP-036-OBJECTS-987',gc=30,cc=90):return S.run(f,stage,rid,'0'*40,'GPU-'+'0'*36,gc,cc)
def missing_human():f=Fake();f.approve=False;return rejected(f,lambda:stage(f))
def remote_identity():
 f=Fake();old=S.subprocess.check_output
 try:
  def mock(cmd,*a,**kw):
   if len(cmd)>1 and cmd[1]=='ls-remote':return 'f'*40+' refs/heads/'+S.BRANCH+'\n'
   return old(cmd,*a,**kw)
  S.subprocess.check_output=mock;head=old(['git','rev-parse','HEAD'],cwd=R,text=True).strip();result=rejected(f,lambda:S.Real.remote(f,head,[]));assert 'remote branch mismatch' in result['reason'];return result
 finally:S.subprocess.check_output=old
def fixed_tamper():
 old=S.sha;results={}
 targets={'config':'/experiments/EXP-036/config.json','contract':'/experiments/EXP-036/candidate_contract.json','data_plan':'/experiments/EXP-036/data_id_plan.json','model':'/experiments/EXP-036/models/C1.pth','source':'/experiments/ROUND-054/metrics.py'}
 try:
  for key,target in targets.items():
   f=Fake();S.sha=lambda p,t=target:'0'*64 if str(p).endswith(t) else old(p);results[key]=rejected(f,lambda:stage(f))['rejected']
  assert all(results.values());return {'rejected':True,'tamper_cases':results,'real_loader_calls':0,'real_gpu_calls':0}
 finally:S.sha=old
def object_missing():
 f=Fake();return rejected(f,lambda:S.object_evidence(dict(ids)))
def make_object_fixture(mode):
 root=T/mode;root.mkdir();obj=root/'object';obj.mkdir();review=root/'review.json';contract=root/'contract.json';ledgerdir=root/'i';ledgerdir.mkdir();lock=obj/'candidate_screening_lock.json';res=obj/'worker_result.json';budget=obj/'budget_finished.json';auth=obj/'authorization.json';manifest=obj/'candidate_models.json';activity=obj/'C2_activity.json';isolation=obj/'worker_isolation.json';activity.write_text('{}');isolation.write_text('{}');ledger=ledgerdir/'objects_live_ledger.json';c2=obj/'C2.pth';c2.write_bytes(b'SYNTHETIC_ONLY');required=['synthetic_check'];contract.write_text(json.dumps({'object_checks':required}));records=[{'name':'synthetic_check','status':'FAILED' if mode=='failed' else 'PASSED','actual':{'fixture':True}}];res.write_text(json.dumps({'backend':'run','synthetic':mode=='synthetic','records':records,'result':{'status':'OBJECTS_COMPLETED'}}));budget.write_text(json.dumps({'exit_code':0,'timeout':None,'gpu_wall_seconds':1,'measured_cpu_seconds':1}));ledger.write_text(json.dumps({'state':'FINISHED','stage':'objects','exit_code':0,'timeout':None,'gpu_wall_seconds':1,'measured_cpu_seconds':1}));auth.write_text(json.dumps({'authorization':'interactive exact challenge','scope':'EXP-036 objects','gpu_cap':10,'cpu_cap':20}));manifest.write_text(json.dumps({'C1_sha256':ids['C1_sha256'],'C2_path':str(c2),'C2_sha256':S.sha(c2),'C2_deleted':list(range(16))}));lock.write_text(json.dumps({'kind':'candidate_screening_lock','valid_screening_authorization':False,'source_sha256':ids['source_sha256'],'contract_sha256':ids['contract_sha256'],'candidate_manifest_sha256':S.sha(manifest),'activity_sha256':S.sha(activity),'isolation_sha256':S.sha(isolation),'worker_result_sha256':S.sha(res),'budget_sha256':S.sha(budget),'ledger_sha256':S.sha(ledger),'authorization_sha256':S.sha(auth)}));review.write_text(json.dumps({'status':'INDEPENDENT_REVIEW_PASSED','lock_sha256':S.sha(lock),'contract_sha256':ids['contract_sha256'],'reviewer_statement':'SYNTHETIC','review_date_utc':'2000-01-01'}));return obj,review,contract,ledgerdir
def invalid_object(mode):
 obj,review,contract,idir=make_object_fixture(mode);old=(S.OBJECT,S.OBJECT_REVIEW,S.CONTRACT,S.I);f=Fake()
 try:S.OBJECT=obj;S.OBJECT_REVIEW=review;S.CONTRACT=contract;S.I=idir;return rejected(f,lambda:S.object_evidence(dict(ids)))
 finally:S.OBJECT,S.OBJECT_REVIEW,S.CONTRACT,S.I=old
def synthetic_refused():
 a=invalid_object('synthetic');b=invalid_object('failed');return {'rejected':a['rejected'] and b['rejected'],'synthetic_and_failed_rejected':True,'real_loader_calls':0,'real_gpu_calls':0}
def screen_missing_review():
 obj,review,contract,idir=make_object_fixture('no_review');old=(S.OBJECT,S.OBJECT_REVIEW,S.CONTRACT,S.I);f=Fake()
 try:
  S.OBJECT=obj;S.OBJECT_REVIEW=obj/'nonexistent-independent-review.json';S.CONTRACT=contract;S.I=idir
  result=rejected(f,lambda:S.object_evidence(dict(ids)));assert 'independent review' in result['reason'];return result
 finally:S.OBJECT,S.OBJECT_REVIEW,S.CONTRACT,S.I=old
def direct_worker():
 env=os.environ.copy();env.pop('ROUND054_CONTROL_FD',None);env['CUDA_VISIBLE_DEVICES']='';p=subprocess.run([sys.executable,str(R/'experiments/ROUND-054/worker.py'),'/tmp/unused','EXP-036-SCREEN-999','screen'],env=env,capture_output=True,text=True,timeout=45);assert p.returncode!=0 and 'supervisor authorization required' in p.stderr
 return {'rejected':True,'real_loader_calls':0,'real_gpu_calls':0,'exit_code':p.returncode}
def budget_conflict():
 f=Fake();f.previous={'gpu_wall_seconds':299,'measured_cpu_seconds':0};return rejected(f,lambda:stage(f,'screen','EXP-036-SCREEN-987',2,90))
def output_protection():
 f=Fake();x=rejected(f,lambda:S.outpath('screen','../EXP-035'));old=S.RUNS
 try:
  S.RUNS=T/'isolated-runs';S.RUNS.mkdir();existing=S.RUNS/'EXP-036-OBJECTS-987';existing.mkdir();marker=existing/'historical.txt';marker.write_text('preserve');y=rejected(f,lambda:stage(f));assert marker.read_text()=='preserve'
  return {'rejected':x['rejected'] and y['rejected'],'existing_output_unchanged':True,'real_loader_calls':0,'real_gpu_calls':0}
 finally:S.RUNS=old
def positive(stage_name,rid):
 # CPU test substitutes only the stage budget ledger and compute boundary, leaving real supervisor, isolation and worker.
 old_i=S.I
 try:
  S.I=T/(stage_name+'-run');S.I.mkdir();f=Fake()
  with tempfile.TemporaryDirectory(prefix='exp036-synth-') as tmp:
   p=Path(tmp)/'synthetic.npz';np.savez(p,marker=np.array([54]));f.data=p;v=stage(f,stage_name,rid);out=S.outpath(stage_name,rid);iso=json.loads((out/'worker_isolation.json').read_text());w=json.loads((out/'worker_result.json').read_text());cnt=json.loads((out/'synthetic_counts.json').read_text());assert v['exit_code']==0 and f.launches==1 and len(iso['workers'])==4 and all(len(x['denials'])==8 and all(z['errno']==13 for z in x['denials']) for x in iso['workers'].values()) and w['synthetic'] is True and cnt['backend_calls']==1 and not (out/'candidate_screening_lock.json').exists()
   return {'workers':4,'denied_each':8,'synthetic_only':True,'candidate_lock_exists':False,'output':str(out)}
 finally:S.I=old_i
def supervisor_failure():
 old_i=S.I
 class Failed(Fake):
  def child(self,out,rid,stage,env,fd):
   self.launches+=1
   code="import os,sys; fd=int(os.environ['ROUND054_CONTROL_FD']);os.read(fd,32);sys.exit(7)"
   return subprocess.Popen([sys.executable,'-c',code],cwd=R,env=env,pass_fds=(fd,),close_fds=True,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
 try:
  S.I=T/'failed-worker-run';S.I.mkdir();f=Failed();rid='EXP-036-OBJECTS-994'
  try:stage(f,'objects',rid);raise AssertionError('failed worker accepted')
  except RuntimeError as e:assert 'stage failed' in str(e)
  out=S.outpath('objects',rid);ledger=json.loads((S.I/'objects_live_ledger.json').read_text());assert ledger['state']=='FINISHED' and ledger['exit_code']==7 and not (out/'candidate_screening_lock.json').exists()
  return {'failed_worker_preserved':True,'candidate_lock_exists':False,'real_gpu_calls':0}
 finally:S.I=old_i
def screen_gate_integers():
 groups={g:{'parameter_count':18754372,'correct_count':3900,'SOP_sample_weighted':100.} for g in ['B0','B1','B2','C1','C2']};groups['C1'].update(correct_count=3880,SOP_sample_weighted=99.);groups['C2'].update(correct_count=3879,SOP_sample_weighted=99.);v=gates(groups,list(range(16)),list(range(16)),True);assert v['candidates']['C1']['accuracy_gate'] and not v['candidates']['C2']['accuracy_gate'] and v['preferred']=='C1' and v['jaccard']==1
 try:gates(groups,list(range(16)),list(range(16)),False);raise AssertionError('unreviewed allowed')
 except ValueError:pass
 return {'minus20_pass_minus21_fail':True,'no_admission_rejected':True,'synthetic_only':True}
for n,f in [('missing_human',missing_human),('remote_identity',remote_identity),('fixed_tamper',fixed_tamper),('object_missing',object_missing),('synthetic_refused',synthetic_refused),('screen_missing_review',screen_missing_review),('direct_worker',direct_worker),('budget_conflict',budget_conflict),('output_protection',output_protection),('positive_objects',lambda:positive('objects','EXP-036-OBJECTS-993')),('positive_screen',lambda:positive('screen','EXP-036-SCREEN-993')),('screen_gate_integers',screen_gate_integers),('supervisor_failure',supervisor_failure)]:test(n,f)
def sample_id_mapping():
 from data_map import positions
 reverse=list(range(44999,-1,-1));assert positions(reverse,[10,5])==[44989,44994]
 try:positions(reverse,[10,10]);raise AssertionError('duplicate IDs accepted')
 except ValueError:pass
 return {'nonpositional_mapping':True,'duplicates_rejected':True,'synthetic_only':True}
test('sample_id_mapping',sample_id_mapping)
# Data isolation is verified by both actual worker subprocesses above, not by a standalone validator.
def isolation():
 ok=all(x['passed'] for x in tests if x['name'] in ['positive_objects','positive_screen']);assert ok;return {'both_actual_workers_passed':ok}
test('isolation',isolation)
end=resource.getrusage(resource.RUSAGE_SELF);child=resource.getrusage(resource.RUSAGE_CHILDREN);out={'mode':'SYNTHETIC_CPU_ENTRY','tests':tests,'passed':[x['name'] for x in tests if x['passed']],'identities':{k:ids[k] for k in ['source_sha256','contract_sha256','config_sha256','data_plan_sha256','C1_sha256']},'gpu_calls':0,'real_model_forward':0,'real_images':0,'cpu_seconds_self':end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime,'cpu_seconds_children':child.ru_utime+child.ru_stime-child0.ru_utime-child0.ru_stime,'wall_seconds':time.monotonic()-wall,'limitations':'supervisor human, remote, GPU, and workload boundaries are synthetic fixtures; actual worker and Landlock run on synthetic data; no real model/image forward'}
with real_cpu.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out));sys.exit(0 if all(x['passed'] for x in tests) else 1)
