"""Separate screen entry bound to real object evidence and two independent reviews."""
import sys,json,hashlib,importlib.util,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments'/x) for x in ['ROUND-054','ROUND-060','ROUND-037']]+[str(R/'vendor/UniSparse')]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
old=load('round063_inherited_supervisor',R/'experiments/ROUND-054/supervisor.py');obj=load('round063_object_supervisor',R/'experiments/ROUND-061/supervisor.py');I=R/'experiments/EXP-036/runs/EXP-036-SCREEN-PREP-001';O=R/'experiments/EXP-036/runs/EXP-036-OBJECTS-002';BASE=R/'experiments/EXP-036';SOURCE=I/'source_manifest_v3.json';CPU=I/'cpu_entry_tests_v3.json';OBJ_REVIEW=I/'object_review.json';ENTRY_REVIEW=I/'screen_entry_review.json';CONTRACT=BASE/'runs/EXP-036-INTEGRATION-002/object_contract.json';LOCK=O/'candidate_screening_lock.json'
old.I=I;old.SOURCE=SOURCE;old.CPU=CPU;old.CONTRACT=CONTRACT
OBJECT_SOURCE='ac1f20962951d242d27414a2ad46c7ac606eca6de8321d068cddf6c93dda8848';OBJECT_CPU='f55ecf3536af22465f4cd8b791a004ced660551491726847f043c34c0b6cc7fd';EXPECTED_LOCK='4f13fc2b041072c6b83ee50e91b52f513a77a2b4275091105e29da54290e90a5'
def identities():
 ids=obj.identities()
 if ids['source_sha256']!=OBJECT_SOURCE or ids['cpu_sha256']!=OBJECT_CPU:raise PermissionError('historical object source identity mismatch')
 for item in old.read(SOURCE)['sources']:
  p=(R/item['path']).resolve()
  if R not in p.parents or old.sha(p)!=item['sha256']:raise PermissionError('screen source mismatch '+item['path'])
 ids.update(object_source_sha256=ids['source_sha256'],object_cpu_sha256=ids['cpu_sha256'],source_sha256=old.sha(SOURCE),cpu_sha256=old.sha(CPU));return ids

def verify_object(ids,review_path=OBJ_REVIEW):
 if not LOCK.is_file() or old.sha(LOCK)!=EXPECTED_LOCK:raise PermissionError('actual object lock missing or changed')
 lock=old.read(LOCK);required={'worker_result_sha256':'b9f862311411fcbd55f0b3cec673a1ebfc37e41cf3e4f742ad96b6d1cf463756','budget_sha256':'f80593ff82e8d3a2c1b21392ebc36347470d525ec1976c625ce5cb4733d29e6b','ledger_sha256':'d1b91b442c5b2a90b792482d10df9b8e91d79b88cfe343041fc7368657049166'}
 if lock.get('kind')!='ROUND060_CANDIDATE_OBJECT_ADMISSION' or lock.get('valid_screening_authorization') is not False or lock.get('status')!='PENDING_INDEPENDENT_REVIEW' or lock.get('independent_review')!='PENDING' or lock.get('remote_sync')!='PENDING' or lock.get('contract_sha256')!=ids['contract_sha256'] or lock.get('source_sha256')!=OBJECT_SOURCE or lock.get('cpu_sha256')!=OBJECT_CPU or lock.get('C1_sha256')!=ids['C1_sha256'] or lock.get('C2_sha256')!=ids['C2_sha256'] or lock.get('prior_failed_ledger_sha256')!=ids['prior_failed_ledger_sha256'] or any(lock.get(k)!=v for k,v in required.items()):raise PermissionError('old, synthetic, changed or invalid object lock')
 paths=[]
 for rel,h in lock['actual_file_sha256'].items():
  p=(O/rel).resolve()
  if O.resolve() not in p.parents or not p.is_file() or old.sha(p)!=h:raise PermissionError('object raw evidence mismatch '+rel)
  paths.append(p)
 if len(paths)!=41:raise PermissionError('object evidence file count mismatch')
 for rel,h in lock['historical_raw_file_sha256'].items():
  p=(R/rel).resolve()
  if R not in p.parents or old.sha(p)!=h:raise PermissionError('historical evidence mismatch '+rel)
  if not rel.endswith('/C2.pth'):paths.append(p)
 ledger=BASE/'runs/EXP-036-INTEGRATION-002/objects_live_ledger.json';budget=old.read(O/'budget_finished.json');auth=old.read(O/'authorization.json')
 if old.sha(ledger)!=required['ledger_sha256'] or old.sha(O/'budget_finished.json')!=required['budget_sha256'] or old.sha(O/'worker_result.json')!=required['worker_result_sha256'] or old.sha(O/'authorization.json')!=lock['authorization_sha256']:raise PermissionError('supervision binding mismatch')
 object_entry_review=BASE/'runs/EXP-036-INTEGRATION-002/entry_review_round061.json'
 if old.sha(object_entry_review)!=auth['identities']['entry_review_sha256'] or old.sha(obj.SOURCE)!=OBJECT_SOURCE or old.sha(obj.CPU)!=OBJECT_CPU:raise PermissionError('historical object entry review or source mismatch')
 obj.verify_actual(O,auth['identities'])
 if not Path(review_path).is_file():raise PermissionError('independent object review missing')
 review=old.read(review_path)
 if review.get('status')!='INDEPENDENT_REVIEW_PASSED' or review.get('lock_sha256')!=old.sha(LOCK) or review.get('contract_sha256')!=ids['contract_sha256'] or review.get('object_source_sha256')!=OBJECT_SOURCE or review.get('evidence_scope')!='REVISED_OBJECT_PROTOCOL' or not review.get('reviewer_statement') or not review.get('review_date_utc'):raise PermissionError('independent object review mismatch')
 m=old.read(O/'candidate_models.json');c2=Path(m['C2_path'])
 if c2.resolve()!=(BASE/'runs/EXP-036-OBJECTS-001/C2.pth').resolve() or old.sha(c2)!=ids['C2_sha256']:raise PermissionError('C2 file mismatch')
 ids.update(object_lock_sha256=old.sha(LOCK),object_review_sha256=old.sha(review_path),C2_sha256=m['C2_sha256'],C2_path=str(c2),C2_deleted=m['C2_deleted']);return [LOCK,ledger,Path(review_path),object_entry_review,obj.SOURCE,obj.CPU]+paths,budget
class Real(old.Real):
 def verify(self,ids,stage):
  if stage!='screen':raise PermissionError('screen-only entry')
  objpaths,previous=verify_object(ids)
  if not ENTRY_REVIEW.is_file():raise PermissionError('independent screen entry review missing')
  cpu=old.read(CPU);rv=old.read(ENTRY_REVIEW)
  required={'identities','missing_object_review','actual_object_evidence','tamper_rejection','old_lock_rejection','direct_worker','screen_group_loop','missing_human','budget_conflict','synthetic_supervisor_worker','failure_preservation','timeout_preservation','old_contract_and_synthetic_lock','missing_screen_review','output_protection','remote_identity_mismatch','object_entry_review_tampering'}
  tests=cpu.get('tests',[])
  if cpu.get('mode')!='SYNTHETIC_CPU_SCREEN_ENTRY' or cpu.get('all_passed') is not True or cpu.get('gpu_calls')!=0 or cpu.get('real_model_forward')!=0 or cpu.get('real_images_read') is not False or cpu.get('source_sha256')!=ids['source_sha256'] or len(tests)!=len(required) or {x.get('name') for x in tests}!=required or any(x.get('passed') is not True for x in tests):raise PermissionError('screen CPU proof invalid')
  if rv.get('status')!='INDEPENDENT_REVIEW_PASSED' or any(rv.get(k)!=ids[k] for k in ['contract_sha256','source_sha256','cpu_sha256','object_lock_sha256','object_review_sha256']) or not rv.get('reviewer_statement') or not rv.get('review_date_utc'):raise PermissionError('independent screen entry review mismatch')
  ids['entry_review_sha256']=old.sha(ENTRY_REVIEW);sources=[R/x['path'] for x in old.read(SOURCE)['sources']];return [ENTRY_REVIEW,SOURCE,CPU,CONTRACT,BASE/'config.json',BASE/'data_id_plan.json']+sources+objpaths,previous
 def child(self,out,rid,stage,env,fd):
  env['ROUND063_CONTROL_FD']=env.pop('ROUND054_CONTROL_FD');return subprocess.Popen([sys.executable,'-u',str(R/'experiments/ROUND-063/worker.py'),str(out),rid,stage],cwd=R,env=env,pass_fds=(fd,),close_fds=True,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
def run(svc,rid,commit,uuid,gpu_cap,cpu_cap):
 if type(svc) is Real and rid!='EXP-036-SCREEN-001':raise PermissionError('fixed screen run ID required')
 if gpu_cap>120 or cpu_cap>360:raise PermissionError('screen budget exceeds proposed caps')
 previous=old.identity;old.identity=identities
 try:return old.run(svc,'screen',rid,commit,uuid,gpu_cap,cpu_cap)
 finally:old.identity=previous
if __name__=='__main__':
 if len(sys.argv)!=6:raise SystemExit('usage: supervisor RUN_ID REVIEW_COMMIT GPU_UUID GPU_SECONDS CPU_SECONDS')
 try:print(json.dumps(run(Real(),sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))))
 except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);raise SystemExit(2)
