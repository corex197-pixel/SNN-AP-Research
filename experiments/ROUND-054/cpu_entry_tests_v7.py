"""Actual EXP-036 supervisor and confined worker; synthetic data only."""
import os,sys,json,time,resource,tempfile,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments/ROUND-054'),str(R/'experiments/ROUND-043')]
import supervisor as S
from metrics import gates
import numpy as np
T=S.I/'cpu-entry-007';T.mkdir(exist_ok=False);start=resource.getrusage(resource.RUSAGE_SELF);child0=resource.getrusage(resource.RUSAGE_CHILDREN);wall=time.monotonic();tests=[];real_cpu=S.CPU;S.CPU=S.BASE/'cpu_tests.json'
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
  S.I=T/'failed-worker-run';S.I.mkdir();f=Failed();rid='EXP-036-OBJECTS-978'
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
for n,f in [('missing_human',missing_human),('remote_identity',remote_identity),('fixed_tamper',fixed_tamper),('object_missing',object_missing),('synthetic_refused',synthetic_refused),('screen_missing_review',screen_missing_review),('direct_worker',direct_worker),('budget_conflict',budget_conflict),('output_protection',output_protection),('positive_objects',lambda:positive('objects','EXP-036-OBJECTS-979')),('positive_screen',lambda:positive('screen','EXP-036-SCREEN-979')),('screen_gate_integers',screen_gate_integers),('supervisor_failure',supervisor_failure)]:test(n,f)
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
# ROUND-055 targeted CPU tests: no real images or real model forward.
def production_imports():
 import worker,object_workload,screen_workload,deterministic_data,metrics
 assert str(metrics.__file__).endswith('ROUND-054/metrics.py')
 assert object_workload.run and screen_workload.run and deterministic_data.EvalTrain
 return {'objects_and_screen_imported':True,'metrics_path':metrics.__file__,'synthetic_only':True}
def adapter_equivalence():
 import importlib.util,types,torch
 import metrics as newmetrics
 spec=importlib.util.spec_from_file_location('oldmetrics',R/'experiments/ROUND-040/metrics.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
 previous=sys.modules['metrics'];sys.modules['metrics']=old
 try:
  spec=importlib.util.spec_from_file_location('legacy_diag055',R/'experiments/ROUND-040/diagnostic.py');legacy=importlib.util.module_from_spec(spec);spec.loader.exec_module(legacy)
 finally:sys.modules['metrics']=previous
 from deterministic_data import EvalTrain
 data=types.SimpleNamespace(images=np.arange(3*3*32*32,dtype=np.uint8).reshape(3,3,32,32),labels=np.array([3,8,5]),ids=np.array([91,7,1003]))
 a,b=EvalTrain(data),legacy.EvalTrain(data)
 for i in range(3):
  x,y,z=a[i];xx,yy,zz=b[i];assert torch.equal(x,xx) and (y,z)==(yy,zz)
 return {'samples':3,'nonpositional_ids':[91,7,1003],'bitwise_equal_to_historical_transform_false':True,'synthetic_only':True}
def historical_manifest_tamper():
 from fixed_identity import check
 fixed=json.loads((S.BASE/'fixed_parent_models.json').read_text());fake=T/'altered-fixed-models.json';fake.write_text('{}')
 try:check(fixed,fake);raise AssertionError('tamper accepted')
 except PermissionError as e:assert 'manifest mismatch' in str(e)
 return {'tamper_rejected':True,'synthetic_only':True}
def fixed_loader_identity():
 from fixed_identity import check
 fixed=json.loads((S.BASE/'fixed_parent_models.json').read_text());history=check(fixed)
 assert all(history[g]==fixed['models'][g] for g in ('B0','B1','B2'))
 return {'B0_B1_B2_match':True,'manifest_sha256':fixed['parent_manifest_sha256']}
def post_sop_state():
 import torch
 from object_workload import state,verify_post_sop
 a=torch.nn.BatchNorm1d(2);b=torch.nn.BatchNorm1d(2);sa=state(a);sb=state(b)
 assert verify_post_sop(a,b,sa,sb)
 a.running_mean[0]=1
 try:verify_post_sop(a,b,sa,sb);raise AssertionError('state mutation accepted')
 except ValueError:pass
 return {'unchanged_accepted':True,'post_sop_mutation_rejected':True,'synthetic_only':True}
for n,f in [('production_imports',production_imports),('adapter_equivalence',adapter_equivalence),('historical_manifest_tamper',historical_manifest_tamper),('post_sop_state',post_sop_state),('fixed_loader_identity',fixed_loader_identity)]:test(n,f)
# Exercise the actual worker.run non-synthetic-data branch with controlled substitutes.
def production_data_control_flow():
 import types,torch,worker,fixed_identity
 from unittest.mock import patch
 import deterministic_data
 original_check=fixed_identity.check
 original_fixed=json.loads((R/'experiments/EXP-036/fixed_parent_models.json').read_text())
 original_plan=json.loads((R/'experiments/EXP-036/data_id_plan.json').read_text())
 original_c1=json.loads((R/'experiments/EXP-036/C1_manifest.json').read_text())
 train_ids=list(range(45000));denials=[{'errno':13} for _ in range(8)]
 class TrainDataset:
  def __init__(self):
   self.ids=np.array(train_ids,dtype=np.int64)
   self.images=np.zeros((1,3,32,32),dtype=np.uint8);self.labels=np.array([7])
 class BadIds(TrainDataset):
  def __init__(self):super().__init__();self.ids[0]=999999
 class ProbeLoader:
  def __init__(self,*a,**kw):pass
  def __iter__(self):
   for n in range(4):yield [n],[100+n],[json.dumps(denials)]
 class MockCuda:
  def device_count(self):return 1
  def get_device_name(self):return 'synthetic RTX 4090'
 calls=[];seen=[]
 def backend(ds,plan,out,refs,guard,emit):
  assert isinstance(ds,deterministic_data.EvalTrain) and isinstance(ds.ds,TrainDataset)
  image,label,ident=ds[0];assert image.shape==(3,32,32) and (label,ident)==(7,0)
  assert all(refs['fixed_models'][g]==original_fixed['models'][g] for g in ['B0','B1','B2'])
  calls.append('backend');return {'status':'SYNTHETIC_ONLY'}
 def checked(v):
  seen.append(type(v).__name__)
  return original_check(v)
 import tempfile
 with tempfile.TemporaryDirectory(prefix='round056-control-') as tmp:
  root=Path(tmp);(root/'experiments/EXP-036/runs').mkdir(parents=True)
  def setup(rid,kind):
   out=root/'experiments/EXP-036/runs'/rid;out.mkdir();(out/'authorization.json').write_text('{}')
   for name,obj in [('experiments/EXP-036/fixed_parent_models.json', ([] if kind=='bad_type' else (original_fixed if kind!='bad_manifest' else {**original_fixed,'parent_manifest_sha256':'0'*64}))),('experiments/EXP-036/data_id_plan.json',original_plan),('experiments/EXP-036/C1_manifest.json',original_c1),('experiments/EXP-004/splits/indices.json',{'train':train_ids})]:
    path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(obj))
   return out
  fakeisolated=types.ModuleType('isolated_data');fakeisolated.TrainDataset=TrainDataset
  with patch.object(worker,'R',root),patch.object(worker,'boundary',return_value={'threads':1,'protected_fds':[]}),patch.object(worker,'restrict',return_value={'synthetic':True}),patch.object(worker,'denied',return_value=denials),patch.object(worker,'sha',return_value=original_plan['train_data_sha256']),patch.object(worker,'DataLoader',ProbeLoader),patch.object(worker.torch.cuda,'device_count',return_value=1),patch.object(worker.torch.cuda,'get_device_name',return_value='synthetic RTX 4090'),patch.object(fixed_identity,'check',side_effect=checked),patch.dict(sys.modules,{'isolated_data':fakeisolated}),patch.dict(os.environ,{'TMPDIR':tmp}):
   for kind,rid in [('ok','EXP-036-OBJECTS-980'),('bad_ids','EXP-036-OBJECTS-981'),('bad_manifest','EXP-036-OBJECTS-982'),('bad_type','EXP-036-OBJECTS-983')]:
    out=setup(rid,kind);fakeisolated.TrainDataset=BadIds if kind=='bad_ids' else TrainDataset
    try:
     worker.run(out,rid,'objects',backend)
     if kind!='ok':raise AssertionError('invalid case accepted '+kind)
    except (ValueError,PermissionError,TypeError) as exc:
     if kind=='ok':raise
     if kind=='bad_ids':assert isinstance(exc,ValueError) and 'train IDs mismatch' in str(exc)
     if kind=='bad_manifest':assert isinstance(exc,PermissionError) and 'manifest mismatch' in str(exc)
     if kind=='bad_type':assert isinstance(exc,TypeError)
   assert calls==['backend'] and seen==['dict','dict']
   assert not list(root.rglob('candidate_screening_lock.json'))
 return {'production_branch_without_synthetic_data_argument':True,'actual_worker_run':True,'adapter_executed':True,'valid_backend_calls':len(calls),'check_argument_types':seen,'wrong_ids_rejected':True,'wrong_manifest_rejected':True,'wrong_type_rejected':True,'gpu_boundary_is_mock':True,'data_are_synthetic':True,'candidate_lock_created':False}
test('production_data_control_flow',production_data_control_flow)
end=resource.getrusage(resource.RUSAGE_SELF);child=resource.getrusage(resource.RUSAGE_CHILDREN);out={'mode':'SYNTHETIC_CPU_ENTRY','tests':tests,'passed':[x['name'] for x in tests if x['passed']],'identities':{k:ids[k] for k in ['source_sha256','contract_sha256','config_sha256','data_plan_sha256','C1_sha256']},'gpu_calls':0,'real_model_forward':0,'real_images':0,'cpu_seconds_self':end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime,'cpu_seconds_children':child.ru_utime+child.ru_stime-child0.ru_utime-child0.ru_stime,'wall_seconds':time.monotonic()-wall,'limitations':'supervisor human, remote, GPU, and workload boundaries are synthetic fixtures; actual worker and Landlock run on synthetic data; no real model/image forward'}
with real_cpu.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out));sys.exit(0 if all(x['passed'] for x in tests) else 1)
