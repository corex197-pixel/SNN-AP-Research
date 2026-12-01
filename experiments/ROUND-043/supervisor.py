"""One-shot EXP-035 GPU preflight supervisor; no test mode in production CLI."""
import os,sys,json,time,hashlib,subprocess,resource,signal,threading,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005';CONFIG=ROOT/'experiments/EXP-035/config.json';CONTRACT=RUN/'preflight_contract.json';MANIFEST=RUN/'continuation-007/source_identity_manifest.json';CPU=RUN/'continuation-007/cpu_evidence.json';TARGETED=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-004/targeted_cpu_tests.json';BRANCH='research/round-043-fixed-batch-preflight'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def safe_output(run_id):
 if not re.fullmatch(r'EXP-035-PREFLIGHT-[0-9]{3}',run_id):raise ValueError('use unique EXP-035-PREFLIGHT-NNN id')
 base=(ROOT/'experiments/EXP-035/runs').resolve();p=(base/run_id).resolve()
 if base not in p.parents:raise ValueError('output escape')
 return p
def write_exclusive(p,data):
 with p.open('x') as f:json.dump(data,f,indent=2);f.flush();os.fsync(f.fileno())
class Real:
 authorization_source='interactive exact challenge'
 def ledger_path(self):return RUN/'preflight_live_ledger.json'
 def remote(self,commit,paths):
  if not re.fullmatch('[0-9a-f]{40}',commit):raise PermissionError('invalid reviewed commit')
  ref='refs/heads/'+BRANCH
  if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=commit:raise PermissionError('local commit mismatch')
  if subprocess.check_output(['git','ls-remote','--exit-code','origin',ref],cwd=ROOT,text=True,timeout=30).split()!=[commit,ref]:raise PermissionError('remote branch identity mismatch')
  for p in paths:
   rel=str(p.relative_to(ROOT))
   if subprocess.check_output(['git','show',commit+':'+rel],cwd=ROOT,timeout=20)!=p.read_bytes():raise PermissionError('reviewed content mismatch '+rel)
 def verify_cpu(self,e):
  if e.get('mode')!='production_chain_cpu_fixture' or not e.get('all_required_passed') or e.get('gpu_calls')!=0:raise PermissionError('CPU integration evidence incomplete')
  required={'identity','source_tamper','model_tamper','config_tamper','contract_tamper','remote_mismatch','missing_human','budget','missing_cpu_evidence','invalid_cpu_content','ledger_already_active','watchdog_stop','direct_worker_denied','isolation','worker_denials','gpu_boundary','candidate_lock_absent'}
  if set(e.get('required',[]))!=required or set(e.get('passed',[]))!=required:raise PermissionError('CPU evidence coverage mismatch')
  for x in e.get('tests',[]):
   if x.get('name') not in required or x.get('passed') is not True or x.get('real_gpu_calls')!=0:raise PermissionError('invalid CPU test evidence')
  if {x['name'] for x in e.get('tests',[])}!=required:raise PermissionError('missing CPU test records')
  by={x['name']:x.get('observed',{}) for x in e['tests']}
  if by['identity']!={'source_sha256':sha(MANIFEST),'config_sha256':sha(CONFIG),'contract_sha256':sha(CONTRACT)}:raise PermissionError('CPU identity test content mismatch')
  for name in ('source_tamper','model_tamper','config_tamper','contract_tamper','remote_mismatch','missing_human','budget','missing_cpu_evidence','ledger_already_active'):
   if by[name].get('worker_launches')!=0 or by[name].get('protected_read_calls')!=0 or not by[name].get('error'):raise PermissionError('invalid negative evidence '+name)
  if by['direct_worker_denied'].get('exit_code')==0 or by['direct_worker_denied'].get('protected_read_calls')!=0:raise PermissionError('direct worker was not rejected')
  if by['watchdog_stop'].get('timeout')!='gpu_wall' or by['watchdog_stop'].get('candidate_lock_exists') is not False:raise PermissionError('watchdog test missing')
  if by['invalid_cpu_content'].get('invalid_evidence_rejected') is not True:raise PermissionError('invalid CPU evidence was not rejected')
  if by['isolation'].get('protected_ancestor_rejected') is not True:raise PermissionError('protected ancestor test absent')
  w=by['worker_denials'];workers=w.get('workers',{});main=w.get('main_denials',[])
  if any(w.get(k,{}).get('threads')!=1 or w.get(k,{}).get('protected_open_descriptors')!=[] for k in ['process_before','process_after']):raise PermissionError('process thread or inherited descriptor evidence missing')
  if len(workers)!=4 or len({v.get('pid') for v in workers.values()})!=4 or len(main)!=8 or any(d.get('errno')!=13 for d in main):raise PermissionError('main/worker isolation evidence missing')
  expected_paths={str(ROOT/'experiments/EXP-035/data/validation.npz'),str(ROOT/'experiments/EXP-035/data/diagnostic.npz')}|{str(Path('/home/hym/dataset/cifar10/cifar-10-batches-py')/('data_batch_'+str(i))) for i in range(1,6)}|{str(Path('/home/hym/dataset/cifar10/cifar-10-batches-py/test_batch'))}
  if {d.get('path') for d in main}!=expected_paths:raise PermissionError('protected main path coverage incomplete')
  if any(len(v.get('denials',[]))!=8 or {d.get('path') for d in v['denials']}!=expected_paths or any(d.get('errno')!=13 for d in v['denials']) or not v.get('ids') or v.get('shape')!=[3,32,32] for v in workers.values()):raise PermissionError('invalid worker evidence')
  bd=by['gpu_boundary']
  if bd.get('synthetic_calls')!=1 or bd.get('real_model_calls')!=0 or bd.get('child_launches')!=1 or bd.get('authorization')!='SYNTHETIC_TEST_ONLY' or by['candidate_lock_absent'].get('exists') is not False:raise PermissionError('synthetic boundary invalid')
  additional=e.get('additional_checks',{});extra=additional.get('entry_extra',{});primitive=additional.get('primitive',{})
  if extra.get('gpu_calls')!=0 or primitive.get('gpu_calls')!=0 or primitive.get('real_model_forward')!=0:raise PermissionError('additional CPU scope invalid')
  if {v.get('name') for v in extra.get('tests',[])}!={'history_tamper','old_contract_mix','candidate_missing_checks','actual_cpu_proof_binding'} or not all(v.get('passed') is True for v in extra['tests']):raise PermissionError('additional entry checks incomplete')
  if {v.get('name') for v in primitive.get('tests',[])}!={'integer_sop_fanout','exact_batch_sequence'} or not all(v.get('ok') is True for v in primitive['tests']):raise PermissionError('integer and batch checks incomplete')
 def verify_targeted(self,e):
  t=e.get('tests',{})
  if e.get('mode')!='targeted_synthetic_CPU_only' or e.get('gpu_calls')!=0 or e.get('model_forward_calls')!=0 or e.get('optimizer_step_calls')!=0 or set(t)!={'disk_rng','scheduler','amp_overflow','freeze','candidate'} or any(v.get('passed') is not True for v in t.values()):raise PermissionError('targeted CPU evidence incomplete')
  if not t['disk_rng'].get('disk_state_exact') or not t['disk_rng'].get('next_draw_exact') or t['scheduler'].get('saved_epoch')!=1 or t['scheduler'].get('continued_epoch')!=2 or t['scheduler'].get('optimizer_step_calls')!=0:raise PermissionError('RNG or scheduler CPU evidence invalid')
  if not t['amp_overflow'].get('bad_scale_rejected') or not t['freeze'].get('non_target_mutation_rejected') or not t['freeze'].get('B3_threshold_mutation_rejected') or not t['candidate'].get('failed_exit_timeout_overrun_missing_check_rejected') or not t['candidate'].get('actual_bind_function_tested') or not t['candidate'].get('ledger_mismatch_rejected') or not t['candidate'].get('external_supervisor_exit_still_required') or t['candidate'].get('real_training_authorization_created') is not False:raise PermissionError('targeted negative evidence invalid')
 def confirm(self,challenge):
  if not sys.stdin.isatty():return False
  print('Type exactly: '+challenge,flush=True);return input().strip()==challenge
 def gpu(self,uuid):
  if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',uuid):raise PermissionError('single GPU UUID required')
  line=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).strip().split(',')
  if len(line)!=3 or '4090' not in line[0] or int(line[1])<10240 or int(line[2])>=20:raise PermissionError('GPU shared-use check failed')
 def child(self,out,run_id,env,control_fd):
  return subprocess.Popen([sys.executable,'-u',str(ROOT/'experiments/ROUND-043/worker.py'),str(out),run_id],cwd=ROOT,env=env,close_fds=True,pass_fds=(control_fd,),start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)

def verify_identity():
 sys.path.insert(0,str(ROOT/'experiments/ROUND-037'));from model_loader import FILES
 sys.path.insert(0,str(ROOT/'experiments/ROUND-043'));from evidence import verify
 manifest=json.loads(MANIFEST.read_text())
 for e in manifest['sources']:
  p=(ROOT/e['path']).resolve()
  if ROOT not in p.parents or not p.is_file() or sha(p)!=e['sha256']:raise PermissionError('source identity '+e['path'])
 for name,(path,h) in FILES.items():
  if sha(ROOT/path)!=h:raise PermissionError('model identity '+name)
 if sha(ROOT/'experiments/EXP-035/data/train.npz')!='adc25cc0aa6e14ade6e1900573f96fa8e28da0cf8d9475f3f17234b0290be69d':raise PermissionError('train identity')
 c=json.loads(CONTRACT.read_text());
 if c.get('version')!='ROUND043-1' or 'parent_contract' not in c:raise PermissionError('legacy or invalid prospective contract')
 old=json.loads((ROOT/c['parent_contract']).read_text());added={'fp32_same_batch_repeatability_and_reset','fixed_partition_sample_coverage_and_weighted_aggregation','sop_fixed_activity_counting_correctness','cross_batch_sensitivity_disclosure'}
 if c.get('version')!='ROUND043-1' or c.get('config_sha256')!=sha(CONFIG) or set(c.get('checks',[]))!=set(old['checks'])-{'fp32_reset_tail_and_sop'}|added or c.get('historical_tail_normalized_error_tolerance')!=1e-5:raise PermissionError('contract inheritance mismatch')
 verify(c)
 return {'source_sha256':sha(MANIFEST),'config_sha256':sha(CONFIG),'contract_sha256':sha(CONTRACT)}

def run(service,run_id,commit,uuid,gpu_cap,cpu_cap):
 cpu0=resource.getrusage(resource.RUSAGE_SELF);child0=resource.getrusage(resource.RUSAGE_CHILDREN)
 def prior_cpu():
  c=resource.getrusage(resource.RUSAGE_SELF);k=resource.getrusage(resource.RUSAGE_CHILDREN);return c.ru_utime+c.ru_stime-cpu0.ru_utime-cpu0.ru_stime+k.ru_utime+k.ru_stime-child0.ru_utime-child0.ru_stime
 if not (0<gpu_cap<=600 and 0<cpu_cap<=1200):raise PermissionError('invalid separately approved preflight budget')
 out=safe_output(run_id);persistent=service.ledger_path()
 if persistent.exists():raise PermissionError('prior preflight ledger exists; audit and explicit new authorization required')
 if out.exists():raise FileExistsError('preflight attempt already exists; no automatic retry')
 ident=verify_identity();service.remote(commit,[CONFIG,CONTRACT,MANIFEST,CPU,TARGETED]);cpu_evidence=json.loads(CPU.read_text());service.verify_cpu(cpu_evidence);service.verify_targeted(json.loads(TARGETED.read_text()));ident['cpu_evidence_sha256']=sha(CPU);ident['targeted_cpu_evidence_sha256']=sha(TARGETED)
 challenge='APPROVE EXP-035 PREFLIGHT '+commit+' '+ident['source_sha256']+' '+ident['config_sha256']+' '+ident['contract_sha256']+' '+ident['cpu_evidence_sha256']+' '+ident['targeted_cpu_evidence_sha256']+' '+uuid+' '+str(gpu_cap)+' '+str(cpu_cap)
 if not service.confirm(challenge):raise PermissionError('human preflight authorization missing')
 if prior_cpu()>=cpu_cap:raise TimeoutError('CPU budget exhausted before GPU check')
 start=time.monotonic();service.gpu(uuid);
 if prior_cpu()>=cpu_cap or time.monotonic()-start>=gpu_cap:raise TimeoutError('budget exhausted during GPU check')
 token=os.urandom(32);token_hash=hashlib.sha256(token).hexdigest();write_exclusive(persistent,{'state':'RUNNING','run_id':run_id,'review_commit':commit,'gpu_cap':gpu_cap,'cpu_cap':cpu_cap,'prior_ledgers':['experiments/EXP-035/resource_ledger.json','experiments/EXP-035/runs/EXP-035-INTEGRATION-001/resource_ledger.json','experiments/EXP-035/runs/EXP-035-INTEGRATION-002/resource_ledger.json','experiments/EXP-035/runs/EXP-035-INTEGRATION-003/resource_ledger.json','experiments/EXP-035/runs/EXP-035-INTEGRATION-004/resource_ledger.json','experiments/EXP-035/runs/EXP-035-INTEGRATION-004/preflight_live_ledger.json','experiments/EXP-035/runs/EXP-035-DIAG-PREP-001/diagnostic_live_ledger.json'],'created_unix':time.time()});out.mkdir(exist_ok=False);write_exclusive(out/'preflight_authorization.json',{'scope':'GPU object preflight only; no formal training or validation','review_commit':commit,'identity':ident,'gpu_uuid':uuid,'gpu_cap':gpu_cap,'cpu_cap':cpu_cap,'authorization':service.authorization_source,'control_token_sha256':token_hash})
 # Mutable ledger is per attempt, independently bound to prior immutable audit records.
 ledger={'history_ledgers':['experiments/EXP-035/resource_ledger.json','experiments/EXP-035/runs/EXP-035-INTEGRATION-001/resource_ledger.json','experiments/EXP-035/runs/EXP-035-INTEGRATION-002/resource_ledger.json','experiments/EXP-035/runs/EXP-035-INTEGRATION-003/resource_ledger.json','experiments/EXP-035/runs/EXP-035-INTEGRATION-004/resource_ledger.json','experiments/EXP-035/runs/EXP-035-INTEGRATION-004/preflight_live_ledger.json','experiments/EXP-035/runs/EXP-035-DIAG-PREP-001/diagnostic_live_ledger.json'],'stage':'RUNNING','gpu_wall_cap':gpu_cap,'cpu_cap':cpu_cap,'start_unix':time.time()};write_exclusive(out/'budget_started.json',ledger)
 temp=Path('/tmp')/('exp035-'+run_id.lower());temp.mkdir(mode=0o700,exist_ok=False);env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,TMPDIR=str(temp),CUPY_CACHE_DIR=str(temp/'cupy-cache'),CUPY_CACHE_IN_MEMORY='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');readfd,writefd=os.pipe();env['ROUND038_CONTROL_FD']=str(readfd)
 try:
  p=service.child(out,run_id,env,readfd)
 finally:os.close(readfd)
 try:os.write(writefd,token)
 finally:os.close(writefd)
 log=(out/'preflight.log').open('x')
 def output():
  for line in p.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 thread=threading.Thread(target=output,daemon=True);thread.start();timeout=None
 try:
  import psutil
  while p.poll() is None:
   if time.monotonic()-start>=gpu_cap:timeout='gpu_wall';break
   try:
    proc=psutil.Process(p.pid);members=[proc]+proc.children(recursive=True);used=sum(q.cpu_times().user+q.cpu_times().system for q in members if q.is_running())
    if prior_cpu()+used>=cpu_cap:timeout='cpu';break
   except (psutil.Error,ProcessLookupError):pass
   time.sleep(.25)
  if timeout:os.killpg(p.pid,signal.SIGTERM)
  try:rc=p.wait(timeout=5)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);rc=p.wait()
 finally:thread.join(timeout=2);log.close()
 wall=time.monotonic()-start;cpu=prior_cpu()
 write_exclusive(out/'budget_finished.json',{'stage':'FINISHED','exit_code':rc,'timeout':timeout,'gpu_wall_seconds':wall,'measured_cpu_seconds':cpu,'limitations':'includes supervisor, setup and waited child; polling may miss short or already reaped grandchildren','prior_ledgers':ledger['history_ledgers']})
 ledger_done={'state':'FINISHED','run_id':run_id,'exit_code':rc,'timeout':timeout,'gpu_wall_used':wall,'cpu_measured':cpu,'gpu_cap':gpu_cap,'cpu_cap':cpu_cap,'prior_ledgers':ledger['history_ledgers'],'limitations':'partial CPU count; active ledger on interruption blocks retry'};tmp=persistent.with_suffix('.tmp');write_exclusive(tmp,ledger_done);os.replace(tmp,persistent)
 if rc or timeout:raise RuntimeError('preflight failed; no automatic retry')
 if service.authorization_source=='interactive exact challenge':
  from finalizer import bind
  candidate=bind(out,json.loads(CONTRACT.read_text()),json.loads((out/'preflight_authorization.json').read_text()),persistent)
  write_exclusive(out/'candidate_training_admission_lock.json',candidate)
 return {'output':str(out),'exit_code':rc,'gpu_wall_seconds':wall,'cpu_seconds_measured':cpu}
if __name__=='__main__':
 if len(sys.argv)!=6:raise SystemExit('usage: supervisor.py RUN_ID REVIEW_COMMIT GPU_UUID GPU_SECONDS CPU_SECONDS')
 try:print(json.dumps(run(Real(),sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))))
 except Exception as ex:print(type(ex).__name__+': '+str(ex),file=sys.stderr);raise SystemExit(2)
