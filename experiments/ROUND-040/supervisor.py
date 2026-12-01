"""One-shot batch diagnostic: prior failure evidence + new independent authorization."""
import os,sys,json,time,hashlib,subprocess,resource,signal,threading,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'experiments/EXP-035/runs/EXP-035-DIAG-PREP-001';CONFIG=RUN/'diagnostic_contract.json';MANIFEST=RUN/'source_identity_manifest.json';CPU=RUN/'cpu_entry_tests.json';FAIL=RUN/'failure_evidence_manifest.json';LEDGER=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-004/preflight_live_ledger.json';BRANCH='research/round-040-batch-consistency-diagnosis'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def output_path(run_id):
 if not re.fullmatch(r'EXP-035-BATCH-DIAG-[0-9]{3}',run_id):raise ValueError('unique diagnostic run id required')
 base=(ROOT/'experiments/EXP-035/runs').resolve();p=(base/run_id).resolve()
 if base not in p.parents:raise ValueError('output escape')
 return p
def write(p,obj):
 with Path(p).open('x') as f:json.dump(obj,f,indent=2);f.flush();os.fsync(f.fileno())
def identity():
 c=json.loads(CONFIG.read_text());f=json.loads(FAIL.read_text());l=json.loads(LEDGER.read_text());m=json.loads(MANIFEST.read_text())
 if c['failed_ledger_sha256']!=sha(LEDGER) or c['failure_manifest_sha256']!=sha(FAIL) or l['state']!='FINISHED' or l['exit_code']!=1 or l['timeout'] is not None or l['run_id']!='EXP-035-PREFLIGHT-001':raise PermissionError('failed run ledger mismatch')
 for path,v in f['files'].items():
  p=(ROOT/path).resolve()
  if ROOT not in p.parents or sha(p)!=v['sha256']:raise PermissionError('failed evidence mismatch '+path)
 for e in m['sources']:
  p=(ROOT/e['path']).resolve()
  if ROOT not in p.parents or sha(p)!=e['sha256']:raise PermissionError('source mismatch '+e['path'])
 sys.path.insert(0,str(ROOT/'experiments/ROUND-037'));from model_loader import FILES
 for g,(path,h) in FILES.items():
  if sha(ROOT/path)!=h:raise PermissionError('model identity '+g)
 if sha(ROOT/'experiments/EXP-035/data/train.npz')!=c['train_sha256'] or c['sample_ids']!=[0,1,2] or c['gpu_cap_seconds']!=120 or c['cpu_cap_seconds']!=600:raise PermissionError('diagnostic configuration mismatch')
 if sha(ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-004/preflight_contract.json')!=c['original_preflight_contract_sha256']:raise PermissionError('original preflight contract changed')
 return {'source_sha256':sha(MANIFEST),'config_sha256':sha(CONFIG),'prior_failure_ledger_sha256':sha(LEDGER),'failure_manifest_sha256':sha(FAIL)}
class Real:
 authorization_source='interactive exact challenge'
 def ledger_path(self):return RUN/'diagnostic_live_ledger.json'
 def remote(self,commit,paths):
  if not re.fullmatch('[a-f0-9]{40}',commit):raise PermissionError('full reviewed commit required')
  ref='refs/heads/'+BRANCH
  if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=commit:raise PermissionError('local HEAD mismatch')
  if subprocess.check_output(['git','ls-remote','--exit-code','origin',ref],cwd=ROOT,text=True,timeout=30).split()!=[commit,ref]:raise PermissionError('remote branch mismatch')
  for p in paths:
   rel=str(p.relative_to(ROOT))
   if subprocess.check_output(['git','show',commit+':'+rel],cwd=ROOT,timeout=20)!=p.read_bytes():raise PermissionError('remote content mismatch '+rel)
 def verify_cpu(self,e):
  required={'fixed_identities','prior_ledger_tamper','source_tamper','remote_mismatch','missing_human','budget','protected_ancestor','direct_worker_denied','actual_loader_boundary','nonfinite_logic','candidate_lock_absent'}
  if e.get('mode')!='diagnostic_production_chain_cpu_fixture' or set(e.get('required',[]))!=required or set(e.get('passed',[]))!=required or e.get('gpu_calls')!=0:raise PermissionError('CPU proof coverage incomplete')
  tests=e.get('tests',[])
  if len(tests)!=len(required) or {x.get('name') for x in tests}!=required or any(x.get('passed') is not True for x in tests):raise PermissionError('CPU proof records incomplete')
  by={x['name']:x['actual'] for x in tests}
  if by['fixed_identities']!=identity():raise PermissionError('CPU evidence identities differ')
  for n in ['prior_ledger_tamper','source_tamper','remote_mismatch','missing_human','budget','protected_ancestor','direct_worker_denied']:
   if not by[n].get('rejected') or by[n].get('real_model_calls')!=0:raise PermissionError('CPU negative proof invalid '+n)
  p=by['actual_loader_boundary'];expected_paths={str(ROOT/'experiments/EXP-035/data/validation.npz'),str(ROOT/'experiments/EXP-035/data/diagnostic.npz')}|{str(Path('/home/hym/dataset/cifar10/cifar-10-batches-py')/('data_batch_'+str(i))) for i in range(1,6)}|{str(Path('/home/hym/dataset/cifar10/cifar-10-batches-py/test_batch'))}
  if p.get('workers')!=4 or p.get('real_model_calls')!=0 or p.get('synthetic_boundary')!=1 or set(p.get('main_paths',[]))!=expected_paths or not p.get('all_errno_13'):raise PermissionError('actual loader proof invalid')
  if not by['nonfinite_logic'].get('nonfinite_preserved') or by['candidate_lock_absent'].get('exists') is not False:raise PermissionError('numerical or authorization proof invalid')
 def confirm(self,challenge):
  if not sys.stdin.isatty():return False
  print('Type exactly: '+challenge,flush=True);return input().strip()==challenge
 def gpu(self,uuid):
  if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',uuid):raise PermissionError('single GPU UUID required')
  v=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).strip().split(',')
  if len(v)!=3 or '4090' not in v[0] or int(v[1])<10240 or int(v[2])>=20:raise PermissionError('shared GPU unsuitable')
 def child(self,out,rid,env,fd):return subprocess.Popen([sys.executable,'-u',str(ROOT/'experiments/ROUND-040/worker.py'),str(out),rid],cwd=ROOT,env=env,close_fds=True,pass_fds=(fd,),start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
def run(svc,rid,commit,uuid,gpu_cap,cpu_cap):
 cpu0=resource.getrusage(resource.RUSAGE_SELF);ch0=resource.getrusage(resource.RUSAGE_CHILDREN)
 def cpu():
  a=resource.getrusage(resource.RUSAGE_SELF);b=resource.getrusage(resource.RUSAGE_CHILDREN);return a.ru_utime+a.ru_stime-cpu0.ru_utime-cpu0.ru_stime+b.ru_utime+b.ru_stime-ch0.ru_utime-ch0.ru_stime
 if not (0<gpu_cap<=120 and 0<cpu_cap<=600):raise PermissionError('separately approved diagnostic budget required')
 out=output_path(rid);live=svc.ledger_path()
 if out.exists() or live.exists():raise FileExistsError('attempt/diagnostic ledger already exists; no retry')
 ids=identity();svc.remote(commit,[CONFIG,MANIFEST,CPU,FAIL,LEDGER]);proof=json.loads(CPU.read_text());svc.verify_cpu(proof);ids['cpu_evidence_sha256']=sha(CPU)
 challenge='APPROVE EXP-035 BATCH-DIAG '+commit+' '+ids['source_sha256']+' '+ids['config_sha256']+' '+ids['cpu_evidence_sha256']+' '+ids['prior_failure_ledger_sha256']+' '+uuid+' '+str(gpu_cap)+' '+str(cpu_cap)
 if not svc.confirm(challenge):raise PermissionError('human diagnostic authorization missing')
 if cpu()>=cpu_cap:raise TimeoutError('CPU budget exhausted before GPU check')
 start=time.monotonic();svc.gpu(uuid)
 if cpu()>=cpu_cap or time.monotonic()-start>=gpu_cap:raise TimeoutError('budget exhausted during GPU availability check')
 secret=os.urandom(32);write(live,{'state':'RUNNING','run_id':rid,'previous_failed_ledger_sha256':ids['prior_failure_ledger_sha256'],'gpu_cap':gpu_cap,'cpu_cap':cpu_cap,'prior_budget_transfer':False});out.mkdir(exist_ok=False);write(out/'authorization.json',{'scope':'TRAIN_ONLY_BATCH_DIAGNOSIS','authorization':svc.authorization_source,'review_commit':commit,'identities':ids,'gpu_uuid':uuid,'gpu_cap':gpu_cap,'cpu_cap':cpu_cap,'control_token_sha256':hashlib.sha256(secret).hexdigest()})
 temp=Path('/tmp')/('exp035-'+rid.lower());temp.mkdir(mode=0o700,exist_ok=False);env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,TMPDIR=str(temp),CUPY_CACHE_DIR=str(temp/'cupy-cache'),CUPY_CACHE_IN_MEMORY='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');r,w=os.pipe();env['ROUND040_CONTROL_FD']=str(r)
 try:p=svc.child(out,rid,env,r)
 finally:os.close(r)
 try:os.write(w,secret)
 finally:os.close(w)
 f=(out/'diagnostic.log').open('x')
 def forward():
  for line in p.stdout:f.write(line);f.flush();print(line,end='',flush=True)
 thread=threading.Thread(target=forward,daemon=True);thread.start();reason=None
 try:
  import psutil
  while p.poll() is None:
   if time.monotonic()-start>=gpu_cap:reason='gpu_wall';break
   try:
    proc=psutil.Process(p.pid);running=[proc]+proc.children(recursive=True);livecpu=sum(q.cpu_times().user+q.cpu_times().system for q in running if q.is_running())
    if cpu()+livecpu>=cpu_cap:reason='cpu';break
   except (psutil.Error,ProcessLookupError):pass
   time.sleep(.25)
  if reason:os.killpg(p.pid,signal.SIGTERM)
  try:rc=p.wait(timeout=5)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);rc=p.wait()
 finally:thread.join(timeout=2);f.close()
 report={'exit_code':rc,'timeout':reason,'gpu_wall_seconds':time.monotonic()-start,'measured_cpu_seconds':cpu(),'prior_failed_ledger_sha256':ids['prior_failure_ledger_sha256'],'limits':'polling can miss already-reaped descendants; setup imports excluded','prior_budget_transfer':False};write(out/'budget_finished.json',report);tmp=live.with_suffix('.tmp');write(tmp,{'state':'FINISHED','run_id':rid,**report});os.replace(tmp,live)
 if rc or reason:raise RuntimeError('diagnosis failed; no automatic retry')
 if svc.authorization_source=='interactive exact challenge':
  status=out/'status.json';termination=out/'termination.json'
  if not status.exists():raise RuntimeError('diagnosis partial or nonfinite; outputs retained: '+str(termination.exists()))
 return {'output':str(out),'exit_code':rc,'gpu_wall_seconds':report['gpu_wall_seconds'],'cpu_seconds_measured':report['measured_cpu_seconds']}
if __name__=='__main__':
 if len(sys.argv)!=6:raise SystemExit('usage: supervisor.py RUN_ID REVIEW_COMMIT GPU_UUID GPU_SECONDS CPU_SECONDS')
 try:print(json.dumps(run(Real(),sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))))
 except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);raise SystemExit(2)
