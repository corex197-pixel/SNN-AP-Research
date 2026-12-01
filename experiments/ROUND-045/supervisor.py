"""One-shot formal training supervisor; independent review and human authorization required."""
import os,sys,json,time,subprocess,resource,signal,threading,hashlib,re,shutil
from pathlib import Path
import admission as a
ROOT=a.ROOT;BASE=a.BASE

def write(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())
def output_path(rid):
 if not re.fullmatch(r'EXP-035-TRAIN-[0-9]{3}',rid):raise ValueError('unique training Run ID required')
 p=(ROOT/'experiments/EXP-035/runs'/rid).resolve()
 if (ROOT/'experiments/EXP-035/runs').resolve() not in p.parents:raise ValueError('unsafe output')
 return p
class Real:
 authorization_source='interactive exact challenge'
 def ledger(self):return BASE/'training_live_ledger.json'
 def verify_identity(self):return a.verify_identity()
 def review(self,commit,ident):return a.verify_review(commit,ident)
 def verify_cpu(self):
  d=json.loads(a.CPU.read_text());required={'preflight_tamper','review_missing','no_human','source_config_tamper','model_data_tamper','isolation_failure','direct_worker','budget_history','synthetic_boundary','no_real_training_lock','sparsebn_cleanup','disk_guard','gpu_snapshot_and_group_markers','candidate_unchanged'}
  if d.get('mode')!='round045_cpu_training_entry' or d.get('gpu_calls')!=0 or d.get('real_model_forward')!=0 or set(d.get('passed',[]))!=required or {x.get('name') for x in d.get('tests',[])}!=required or len(d.get('tests',[]))!=len(required) or any(x.get('passed') is not True for x in d.get('tests',[])):raise PermissionError('CPU entry evidence incomplete')
  by={x['name']:x['observed'] for x in d['tests']}
  if not all(by['preflight_tamper'].get(k) is True for k in ['tampered_rejected','missing_rejected']) or not all(by['source_config_tamper'].get(k) is True for k in ['config_rejected','source_rejected']) or not all(by['model_data_tamper'].get(k) is True for k in ['model_rejected','train_data_rejected']):raise PermissionError('identity rejection tests incomplete')
  if not by['review_missing'].get('rejected') or not by['no_human'].get('rejected') or not by['isolation_failure'].get('rejected') or not by['isolation_failure'].get('actual_worker_isolation_failure_rejected') or by['direct_worker'].get('exit_code')==0:raise PermissionError('authorization or isolation tests incomplete')
  if not by['budget_history'].get('budget_rejected') or not by['budget_history'].get('ledger_rejected') or not by['budget_history'].get('history_rejected') or by['synthetic_boundary'].get('worker_count')!=4 or by['synthetic_boundary'].get('main_denials')!=8 or by['synthetic_boundary'].get('real_model_calls')!=0 or by['no_real_training_lock'].get('lock_exists') is not False or by['no_real_training_lock'].get('training_manifest_exists') is not False:raise PermissionError('synthetic boundary or budget evidence incomplete')
  rt=by['synthetic_boundary'].get('runtime_configuration',{})
  if rt.get('cpu_threads')!=2 or rt.get('cudnn_allow_tf32') is not False or rt.get('matmul_allow_tf32') is not False or rt.get('cudnn_benchmark') is not False or rt.get('training_amp_enabled') is not True:raise PermissionError('worker runtime configuration evidence incomplete')
  if not all(by['sparsebn_cleanup'].get(k) is True for k in ['cleared','all_parameters_and_persistent_state_equal','actual_training_after_reset']) or not by['disk_guard'].get('below_3gib_rejected_before_worker') or not by['disk_guard'].get('exact_3gib_accepted') or not by['gpu_snapshot_and_group_markers'].get('actual_train_stage_brackets_fit_group') or not by['gpu_snapshot_and_group_markers'].get('total_utilization_not_attributed') or by['candidate_unchanged'].get('sha256')!=a.CANDIDATE:raise PermissionError('runtime, disk or evidence protection checks incomplete')
 def confirm(self,challenge):
  if not sys.stdin.isatty():return False
  print('Type exactly: '+challenge,flush=True);return input().strip()==challenge
 def disk(self):
  free=shutil.disk_usage(ROOT/'experiments/EXP-035/runs').free
  if free<3*1024**3:raise OSError('insufficient disk: require at least 3 GiB free')
  return free
 def gpu(self,uuid):
  if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',uuid):raise PermissionError('exactly one GPU UUID required')
  v=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).strip().split(',')
  if len(v)!=3 or '4090' not in v[0] or int(v[1])<16384 or int(v[2])>=20:raise PermissionError('shared GPU not suitable: require 16 GiB free and low load')
 def child(self,out,rid,env,fd):return subprocess.Popen([sys.executable,'-u',str(ROOT/'experiments/ROUND-045/worker.py'),str(out),rid],cwd=ROOT,env=env,close_fds=True,pass_fds=(fd,),start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
def run(service,rid,commit,uuid,gpu_cap,cpu_cap):
 if not (0<gpu_cap<=7200 and 0<cpu_cap<=14400):raise PermissionError('separately authorized positive budget required, maximum 7200 GPU / 14400 CPU seconds')
 out=output_path(rid);ledger=service.ledger()
 if out.exists() or ledger.exists():raise PermissionError('prior run or training ledger exists; no automatic restart')
 t0=resource.getrusage(resource.RUSAGE_SELF);k0=resource.getrusage(resource.RUSAGE_CHILDREN)
 def used():
  t=resource.getrusage(resource.RUSAGE_SELF);k=resource.getrusage(resource.RUSAGE_CHILDREN);return t.ru_utime+t.ru_stime-t0.ru_utime-t0.ru_stime+k.ru_utime+k.ru_stime-k0.ru_utime-k0.ru_stime
 disk_free=service.disk();ident=service.verify_identity();review=service.review(commit,ident);service.verify_cpu();cpu_sha=a.sha(a.CPU)
 challenge='APPROVE EXP-035 TRAIN '+commit+' '+ident['source_sha256']+' '+ident['config_sha256']+' '+ident['candidate_sha256']+' '+review['review_sha256']+' '+cpu_sha+' '+uuid+' '+str(gpu_cap)+' '+str(cpu_cap)
 if not service.confirm(challenge):raise PermissionError('training human authorization missing')
 if used()>=cpu_cap:raise TimeoutError('CPU budget exhausted before GPU check')
 started=time.monotonic();service.gpu(uuid);disk_free=service.disk()
 if used()>=cpu_cap or time.monotonic()-started>=gpu_cap:raise TimeoutError('budget exhausted in precheck')
 token=os.urandom(32);write(ledger,{'state':'RUNNING','run_id':rid,'history_preserved':True,'preflight_ledger_sha256':a.sha(ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_live_ledger.json'),'gpu_cap':gpu_cap,'cpu_cap':cpu_cap});out.mkdir(exist_ok=False);write(out/'training_authorization.json',{'authorization':service.authorization_source,'scope':'EXP-035 A2 B2 B3 formal training only','review_commit':commit,'config_sha256':ident['config_sha256'],'source_sha256':ident['source_sha256'],'candidate_sha256':ident['candidate_sha256'],'review_sha256':review['review_sha256'],'cpu_evidence_sha256':cpu_sha,'gpu_uuid':uuid,'gpu_cap':gpu_cap,'cpu_cap':cpu_cap,'disk_free_bytes':disk_free,'control_token_sha256':hashlib.sha256(token).hexdigest()})
 tmp=Path('/tmp')/('exp035-'+rid.lower());tmp.mkdir(mode=0o700,exist_ok=False);env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,TMPDIR=str(tmp),CUPY_CACHE_DIR=str(tmp/'cupy'),CUPY_CACHE_IN_MEMORY='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');readfd,writefd=os.pipe();env['ROUND045_CONTROL_FD']=str(readfd)
 try:p=service.child(out,rid,env,readfd)
 finally:os.close(readfd)
 try:os.write(writefd,token)
 finally:os.close(writefd)
 log=(out/'training.log').open('x')
 def forward():
  for line in p.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 th=threading.Thread(target=forward,daemon=True);th.start();reason=None
 try:
  import psutil
  while p.poll() is None:
   if time.monotonic()-started>=gpu_cap:reason='gpu_wall';break
   try:
    proc=psutil.Process(p.pid);live=[proc]+proc.children(recursive=True);cpu=sum(v.cpu_times().user+v.cpu_times().system for v in live if v.is_running())
    if used()+cpu>=cpu_cap:reason='cpu';break
   except (psutil.Error,ProcessLookupError):pass
   time.sleep(.25)
  if reason:os.killpg(p.pid,signal.SIGTERM)
  try:rc=p.wait(timeout=5)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);rc=p.wait()
 finally:th.join(timeout=2);log.close()
 elapsed=time.monotonic()-started;cpu_total=used()
 if reason is None and elapsed>gpu_cap:reason='gpu_wall_observed_after_exit'
 if reason is None and cpu_total>cpu_cap:reason='cpu_observed_after_exit'
 result={'exit_code':rc,'timeout':reason,'gpu_wall_seconds':elapsed,'measured_cpu_seconds':cpu_total,'scope':'process wall includes GPU availability check and supervision; CPU polling can miss short/reaped grandchildren','formal_evaluation':False};write(out/'budget_finished.json',result);temp=ledger.with_suffix('.tmp');write(temp,{'state':'FINISHED','run_id':rid,**result});os.replace(temp,ledger)
 if rc or reason:raise RuntimeError('training failed or timed out; no automatic retry')
 if service.authorization_source=='interactive exact challenge' and not (out/'training_manifest.json').is_file():raise RuntimeError('training result manifest missing')
 return result
if __name__=='__main__':
 if len(sys.argv)!=6:raise SystemExit('usage: supervisor.py RUN_ID REVIEW_COMMIT GPU_UUID GPU_SECONDS CPU_SECONDS')
 try:print(json.dumps(run(Real(),sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))))
 except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);raise SystemExit(2)
