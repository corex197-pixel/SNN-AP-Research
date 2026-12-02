"""ROUND-060 continued: targeted CPU only, no real forward, GPU, or dataset."""
import os,sys,json,time,resource,subprocess,tempfile,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2];D=R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-002';start=resource.getrusage(resource.RUSAGE_SELF);wall=time.monotonic();rows=[]
def check(name,fn):
 try:rows.append({'name':name,'passed':True,'actual':fn()})
 except Exception as e:rows.append({'name':name,'passed':False,'error':repr(e)})
def import_actual():
 spec=importlib.util.spec_from_file_location('round060_worker_production_path',R/'experiments/ROUND-060/worker.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
 assert Path(w.workload._inherited.__file__).resolve()==(R/'experiments/ROUND-054/object_workload.py').resolve() and Path(w.workload._numeric.__file__).resolve()==(R/'experiments/ROUND-060/core.py').resolve()
 return w
def imports():
 w=import_actual();return {'production_worker_imported':True,'round054_object_source':w.workload._inherited.__file__,'round060_numeric_source':w.workload._numeric.__file__,'actual_GPU_calls':0}
def narrow():
 w=import_actual();captured={};w.production.restrict=lambda stage,files,dirs:captured.update(stage=stage,files=files,dirs=dirs) or 'synthetic';files=w.install_narrow_read_permissions();base=[R/'experiments/EXP-035/data/train.npz'];assert w.production.restrict('endpoint',base,[])=='synthetic';assert set(captured['files'])==set(base+files) and len(files)==3 and w.C2DIR not in captured['dirs']
 try:w.production.restrict('endpoint',base,[w.C2DIR]);raise AssertionError('history directory allowed')
 except PermissionError:pass
 return {'three_historical_files_read_only_grant':True,'history_directory_rejected':True,'real_landlock_called':False,'model_forward':0}
def saved_evidence():
 w=import_actual();f=w.workload.persist_second_batch
 with tempfile.TemporaryDirectory(prefix='r060-ref-') as tmp:
  refs={'conv5':[{'equal':True,'max_abs':0.0}]*2,'fc1':[{'equal':True,'max_abs':0.0}]*2};v=f(tmp,'C1',[1,2],'a'*64,True,refs);refs={};assert v['operators']['conv5'][0]['equal'] and json.loads((Path(tmp)/'C1-batch-01-operators.json').read_text())==v
  try:f(tmp,'C2',[3,4],'b'*64,True,{'conv5':[{'equal':False},{'equal':True}],'fc1':[{'equal':True}]*2});raise AssertionError('failure accepted')
  except ValueError:pass
  bad=json.loads((Path(tmp)/'C2-batch-01-operators.json').read_text());assert bad['operators']['conv5'][0]['equal'] is False
 return {'second_batch_persisted':True,'failure_saved_before_refusal':True,'synthetic_only':True}
def direct_rejected():
 p=subprocess.run([sys.executable,str(R/'experiments/ROUND-060/worker.py')],capture_output=True,text=True,timeout=30,env={**os.environ,'CUDA_VISIBLE_DEVICES':''});assert p.returncode!=0 and 'ROUND060_INCOMPLETE' in p.stderr;return {'direct_worker_rejected':True,'exit_code':p.returncode}
def object_blocked():
 w=import_actual()
 try:w.workload.run(None,None,None,None,None,None);raise AssertionError('incomplete workload accepted')
 except RuntimeError as e:assert 'ROUND060_INCOMPLETE' in str(e)
 return {'incomplete_actual_workload_refused':True,'model_calls':0}
def actual_landlock():
 p=subprocess.run([sys.executable,str(R/'experiments/ROUND-060/landlock_c2_fixture.py')],capture_output=True,text=True,timeout=40,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'});assert p.returncode==0;v=json.loads(p.stdout.strip().splitlines()[-1]);assert len(v['allowed_names'])==3 and len(v['denied'])==9 and all(x['errno']==13 for x in v['denied']);return {'actual_landlock':v,'exit_code':p.returncode,'stderr':p.stderr,'write_isolation_claimed':False}
def activity_validation():
 w=import_actual();ids=list(range(512));counts=list(range(256));den=524288;order=list(range(256));activity={'ids':ids,'batch_sizes':[64]*8,'counts':counts,'scores':[x/den for x in counts],'denominator':den,'score_order':order,'selected_order':order[:16]};candidate={'C2_deleted':order[:16],'C2_sha256':w.workload.C2_SHA};assert w.validate_activity(activity,candidate,ids)
 import copy
 for key in ['ids','scores','selected_order']:
  bad=copy.deepcopy(activity)
  if key=='ids':bad['ids'][0]=-1
  elif key=='scores':bad['scores'][1]=.25
  else:bad['selected_order'][0]=99
  try:w.validate_activity(bad,candidate,ids);raise AssertionError('invalid activity accepted '+key)
  except PermissionError:pass
 return {'synthetic_valid_accepted':True,'wrong_ids_scores_or_ranking_rejected':True}
def evidence_refusal():
 import importlib.util
 spec=importlib.util.spec_from_file_location('round060_evidence_validator',R/'experiments/ROUND-060/evidence.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 with tempfile.TemporaryDirectory(prefix='r060-lock-') as tmp:
  root=Path(tmp);review=root/'review.json';review.write_text('{}')
  try:m.validate(root,review,'0'*64);raise AssertionError('missing evidence accepted')
  except PermissionError:pass
  for name in ['candidate_screening_lock.json','worker_result.json','budget_finished.json','worker_isolation.json','authorization.json']:(root/name).write_text('{}')
  try:m.validate(root,review,'0'*64);raise AssertionError('old or empty evidence accepted')
  except PermissionError:pass
 return {'actual_validator_missing_and_empty_evidence_rejected':True,'synthetic_only':True}
def confined_worker_synthetic():
 import hashlib
 rid='EXP-036-OBJECTS-962';out=R/'experiments/EXP-036/runs'/rid;out.mkdir(exist_ok=False);(out/'authorization.json').write_text('{}')
 with tempfile.TemporaryDirectory(prefix='r060-full-worker-') as tmp:
  data=Path(tmp)/'synthetic.bin';data.write_bytes(b'ROUND060-SYNTHETIC-ONLY');env={**os.environ,'TMPDIR':tmp,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'}
  p=subprocess.run([sys.executable,str(R/'experiments/ROUND-060/confined_cpu_fixture.py'),str(out),rid,str(data)],capture_output=True,text=True,env=env,timeout=60)
  if p.returncode!=0:raise RuntimeError('confined worker failed: '+p.stderr[-1500:])
  result=json.loads((out/'worker_result.json').read_text());iso=json.loads((out/'worker_isolation.json').read_text());assert result['synthetic'] is True and result['result']['status']=='SYNTHETIC_ONLY';assert result['records'][0]['name']=='data_isolation_4_workers' and len(iso['workers'])==4 and all(len(w['denials'])==8 and all(d['errno']==13 for d in w['denials']) for w in iso['workers'].values());assert not (out/'candidate_screening_lock.json').exists()
  return {'actual_worker_control_flow':True,'real_landlock':True,'four_workers':True,'synthetic_data_and_backend':True,'candidate_lock_created':False,'output':str(out),'stderr':p.stderr}
def control_channel():
 import hashlib
 w=import_actual();secret=b'X'*32
 with tempfile.TemporaryDirectory(prefix='r060-control-') as tmp:
  out=Path(tmp);(out/'authorization.json').write_text(json.dumps({'authorization':'interactive exact challenge','scope':'EXP-036 objects','control_token_sha256':hashlib.sha256(secret).hexdigest()}))
  rd,wr=os.pipe();os.write(wr,secret);os.close(wr);os.environ['ROUND060_CONTROL_FD']=str(rd);assert w.verify_control(out,'objects')
  rd,wr=os.pipe();os.write(wr,b'Y'*32);os.close(wr);os.environ['ROUND060_CONTROL_FD']=str(rd)
  try:w.verify_control(out,'objects');raise AssertionError('wrong token accepted')
  except PermissionError:pass
  try:w.verify_control(out,'objects');raise AssertionError('missing token accepted')
  except PermissionError:pass
 return {'valid_synthetic_control_accepted':True,'wrong_and_missing_tokens_rejected':True,'no_real_authorization_created':True}
def actual_supervisor_identity():
 import importlib.util
 spec=importlib.util.spec_from_file_location('round060_supervisor_identity',R/'experiments/ROUND-060/supervisor.py');v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v);ids=v.identities();assert ids['contract_sha256']=='412b2399e3dd748e4e4f90ccdbf04b61fdd2dc74faf4e8be061968520eb5603b'
 try:v.run();raise AssertionError('unfinished supervisor accepted')
 except RuntimeError as e:assert 'ROUND060_INCOMPLETE' in str(e)
 return {'actual_identity_validation':True,'incomplete_supervisor_rejected':True,'identities':ids}
for n,f in [('actual_supervisor_identity',actual_supervisor_identity),('control_channel',control_channel),('confined_worker_synthetic',confined_worker_synthetic),('evidence_validator_refusal',evidence_refusal),('C2_activity_validation',activity_validation),('actual_landlock_read_scope',actual_landlock),('production_import_resolution',imports),('fixed_C2_permission_scope',narrow),('second_batch_evidence_persistence',saved_evidence),('direct_worker_rejected',direct_rejected),('unfinished_workload_rejected',object_blocked)]:check(n,f)
end=resource.getrusage(resource.RUSAGE_SELF);child=resource.getrusage(resource.RUSAGE_CHILDREN);v={'mode':'SYNTHETIC_CPU_TARGETED_PARTIAL','tests':rows,'passed':sum(q['passed'] for q in rows),'all_passed':all(q['passed'] for q in rows),'cpu_seconds_self':end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime,'cpu_seconds_waited_children':child.ru_utime+child.ru_stime,'wall_seconds':time.monotonic()-wall,'gpu_calls':0,'real_model_forward':0,'real_images_read':False,'limitations':'partial targeted tests only; independent real Landlock read scope fixture executed, not the production supervisor or four-worker path; Landlock is not write isolation; no actual object or screen workload; fixed C2 file read and hashed only'}
with (D/'cpu_continuation_tests_v9.json').open('x') as f:json.dump(v,f,indent=2);f.write('\n')
print(json.dumps(v));sys.exit(0 if v['all_passed'] else 1)
