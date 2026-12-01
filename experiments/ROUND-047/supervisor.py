"""Separate one-shot endpoint and evaluation supervision; never access validation pre-authorization."""
import os,sys,json,time,subprocess,resource,signal,threading,hashlib,re,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/ROUND-047'));from model_access import verify_files,sha,BASE,CONTRACT,MODELS
BRANCH='research/round-047-endpoint-evaluation-preparation';SOURCE=BASE/'source_manifest_v8.json';CPU=BASE/'entry_cpu_tests_v8.json';PREVIOUS_CPU=BASE/'entry_cpu_tests_v6.json';PREVIOUS_SOURCE=BASE/'source_manifest_v6.json';TRAIN=ROOT/'experiments/EXP-035/runs/EXP-035-TRAIN-001';TRAIN_LEDGER=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-006/training_live_ledger.json';ENDPOINT_REVIEW=BASE/'endpoint_review.json';SOURCE_REVIEW=BASE/'entry_review.json'
def write(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def output_path(stage,rid):
 tag='ENDPOINT' if stage=='endpoint' else 'EVAL' if stage=='evaluate' else None
 if tag is None or not re.fullmatch('EXP-035-'+tag+'-[0-9]{3}',rid):raise ValueError('invalid stage or run ID')
 return ROOT/'experiments/EXP-035/runs'/rid
def identity():
 c=json.loads(CONTRACT.read_text());audit=json.loads((BASE/'training_audit.json').read_text());ep=json.loads((BASE/'endpoint_state_audit.json').read_text());recovery=json.loads((BASE/'recovery_completeness_audit.json').read_text());ledger=json.loads(TRAIN_LEDGER.read_text());raw=json.loads((BASE/'training_raw_manifest.json').read_text())
 if sha(MODELS)!=c['fixed_models_sha256'] or sha(BASE/'training_audit.json')!=c['training_audit_sha256'] or sha(BASE/'endpoint_state_audit.json')!=c['endpoint_state_audit_sha256'] or sha(BASE/'training_raw_manifest.json')!=c['training_raw_manifest_sha256'] or sha(ROOT/'experiments/EXP-035/config.json')!=c['config_sha256'] or audit['errors'] or ep['errors'] or recovery['errors'] or recovery['recovery_count']!=15 or ledger['state']!='FINISHED' or ledger['exit_code']!=0:raise PermissionError('training evidence invalid')
 for p,v in raw['files'].items():
  if sha(ROOT/p)!=v['sha256']:raise PermissionError('training raw mismatch '+p)
 for x in json.loads(SOURCE.read_text())['sources']:
  p=(ROOT/x['path']).resolve()
  if ROOT not in p.parents or sha(p)!=x['sha256']:raise PermissionError('source mismatch '+x['path'])
 verify_files()
 return {'source_sha256':sha(SOURCE),'contract_sha256':sha(CONTRACT),'models_sha256':sha(MODELS),'cpu_sha256':sha(CPU),'training_raw_manifest_sha256':sha(BASE/'training_raw_manifest.json')}
def check_endpoint_evidence(lock,result,budget,ledger,review,contract_sha):
 auth=Path(result).parent/'authorization.json'
 if not all(Path(x).is_file() for x in [lock,result,budget,ledger,review,auth]):raise PermissionError('endpoint evidence or independent review missing')
 l=json.loads(Path(lock).read_text());r=json.loads(Path(result).read_text());b=json.loads(Path(budget).read_text());lg=json.loads(Path(ledger).read_text());rv=json.loads(Path(review).read_text());au=json.loads(auth.read_text());required=set(json.loads(CONTRACT.read_text())['endpoint']['required_checks']);seen=[x['name'] for x in r['records']]
 if l.get('kind')!='candidate_evaluation_admission' or l.get('valid_evaluation_admission') is not False or l.get('formal_evaluation_authorized') is not False or l.get('contract_sha256')!=contract_sha or l.get('models_sha256')!=sha(MODELS) or l.get('source_sha256')!=sha(SOURCE) or l.get('authorization_sha256')!=sha(auth) or au.get('authorization')!='interactive exact challenge' or au.get('scope')!='EXP-035 endpoint' or au.get('identities',{}).get('contract_sha256')!=contract_sha or au.get('identities',{}).get('models_sha256')!=sha(MODELS) or au.get('identities',{}).get('source_sha256')!=sha(SOURCE) or r.get('backend')!='run' or r.get('synthetic') is not False:raise PermissionError('endpoint candidate identity or synthetic scope invalid')
 if set(seen)!=required or any(seen.count(x)!=1 for x in required) or any(x.get('status')!='PASSED' or not isinstance(x.get('actual'),dict) or not x['actual'] for x in r['records']) or l.get('worker_result_sha256')!=sha(result) or l.get('budget_sha256')!=sha(budget) or l.get('supervisor_ledger_sha256')!=sha(ledger) or b.get('exit_code')!=0 or b.get('timeout') is not None or lg.get('state')!='FINISHED' or lg.get('stage')!='endpoint' or lg.get('exit_code')!=0 or lg.get('timeout') is not None or lg.get('gpu_wall_seconds')!=b.get('gpu_wall_seconds') or lg.get('measured_cpu_seconds')!=b.get('measured_cpu_seconds') or b.get('gpu_wall_seconds',float('inf'))>au.get('gpu_cap',0) or b.get('measured_cpu_seconds',float('inf'))>au.get('cpu_cap',0):raise PermissionError('endpoint evidence incomplete')
 if rv.get('status')!='INDEPENDENT_REVIEW_PASSED' or not rv.get('reviewer_statement') or not rv.get('review_date_utc') or rv.get('endpoint_lock_sha256')!=sha(lock) or rv.get('contract_sha256')!=contract_sha:raise PermissionError('endpoint independent review missing/mismatch')
 return {'endpoint_lock_sha256':sha(lock),'endpoint_review_sha256':sha(review)}
class Real:
 authorization='interactive exact challenge'
 def ledger(self,stage):return BASE/(stage+'_live_ledger.json')
 def verify_cpu(self):
  d=json.loads(PREVIOUS_CPU.read_text());required={'missing_endpoint','endpoint_hash','missing_forward_evidence','incomplete_training','unreviewed_endpoint','source_config','missing_human','validation_identity','direct_worker','ledger_conflict','missing_check','synthetic_not_authorized','positive_endpoint','positive_evaluation','paired_statistics','precision_contract'}
  if d.get('mode')!='ROUND047_REAL_ENTRY_CPU_FIXTURE' or d.get('gpu_calls')!=0 or d.get('real_model_forward')!=0 or set(d.get('passed',[]))!=required or len(d.get('tests',[]))!=len(required) or any(x.get('passed') is not True for x in d['tests']):raise PermissionError('CPU entry evidence incomplete')
  if d.get('fixed_identities')!={'source_sha256':sha(PREVIOUS_SOURCE),'contract_sha256':sha(CONTRACT),'models_sha256':sha(MODELS)}:raise PermissionError('previous CPU evidence bound to different source/contract/models')
  by={x['name']:x['actual'] for x in d['tests']}
  for n in required-{'positive_endpoint','positive_evaluation','paired_statistics','precision_contract'}:
   if by[n].get('rejected') is not True or by[n].get('validation_loader_calls')!=0 or by[n].get('evaluation_calls')!=0:raise PermissionError('CPU negative evidence incomplete '+n)
  if not by['paired_statistics'].get('deterministic') or not by['paired_statistics'].get('unpaired_rejected') or not by['precision_contract'].get('static_checks_pass'):raise PermissionError('statistics/precision evidence incomplete')
  for n in ['positive_endpoint','positive_evaluation']:
   if by[n].get('workers')!=4 or by[n].get('denied_each')!=8 or by[n].get('real_model_calls')!=0 or by[n].get('real_validation_access')!=0 or by[n].get('candidate_lock_exists') is not False:raise PermissionError('CPU positive fixture evidence incomplete '+n)
  fresh=json.loads(CPU.read_text());names={'timing_boundaries','partial_persistence','entry_rejections','isolation_inheritance'}
  if fresh.get('mode')!='ROUND047_FOLLOWUP_CPU_SYNTHETIC' or fresh.get('gpu_calls')!=0 or fresh.get('real_model_forward')!=0 or fresh.get('real_validation_access')!=0 or set(fresh.get('passed',[]))!=names or len(fresh.get('tests',[]))!=len(names) or any(x.get('passed') is not True for x in fresh['tests']) or fresh.get('fixed_identities')!={'source_sha256':sha(SOURCE),'contract_sha256':sha(CONTRACT),'models_sha256':sha(MODELS),'previous_cpu_sha256':sha(PREVIOUS_CPU)}:raise PermissionError('continuation CPU evidence incomplete or mismatched')
 def remote(self,commit,paths):
  if not re.fullmatch('[0-9a-f]{40}',commit):raise PermissionError('review commit invalid')
  if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=commit:raise PermissionError('local review commit mismatch')
  ref='refs/heads/'+BRANCH
  if subprocess.check_output(['git','ls-remote','--exit-code','origin',ref],cwd=ROOT,text=True,timeout=30).split()!=[commit,ref]:raise PermissionError('remote review commit mismatch')
  raw=json.loads((BASE/'training_raw_manifest.json').read_text())['files']
  for name,v in raw.items():
   if hashlib.sha256(subprocess.check_output(['git','show',commit+':'+name],cwd=ROOT,timeout=20)).hexdigest()!=v['sha256']:raise PermissionError('remote training evidence mismatch '+name)
  for p in paths:
   if subprocess.check_output(['git','show',commit+':'+str(p.relative_to(ROOT))],cwd=ROOT)!=p.read_bytes():raise PermissionError('remote evidence mismatch '+str(p))
 def review(self,stage,ids):
  if not SOURCE_REVIEW.exists():raise PermissionError('independent source review missing')
  sr=json.loads(SOURCE_REVIEW.read_text())
  if sr.get('status')!='INDEPENDENT_REVIEW_PASSED' or not sr.get('reviewer_statement') or not sr.get('review_date_utc') or sr.get('source_sha256')!=ids['source_sha256'] or sr.get('contract_sha256')!=ids['contract_sha256'] or sr.get('cpu_sha256')!=ids['cpu_sha256']:raise PermissionError('independent source review mismatch')
  files=[SOURCE_REVIEW,SOURCE,CONTRACT,MODELS,CPU,PREVIOUS_SOURCE,PREVIOUS_CPU,BASE/'training_audit.json',BASE/'endpoint_state_audit.json',BASE/'training_raw_manifest.json']
  if stage=='evaluate':
   ep=ROOT/'experiments/EXP-035/runs/EXP-035-ENDPOINT-001';lock=ep/'candidate_evaluation_admission_lock.json';result=ep/'worker_result.json';budget=ep/'budget_finished.json';ledger=self.ledger('endpoint')
   ids.update(check_endpoint_evidence(lock,result,budget,ledger,ENDPOINT_REVIEW,ids['contract_sha256']));files.extend([lock,result,budget,ledger,ENDPOINT_REVIEW,ep/'authorization.json'])
  ids['source_review_sha256']=sha(SOURCE_REVIEW);return files
 def confirm(self,text):
  if not sys.stdin.isatty():return False
  print('Type exactly: '+text,flush=True);return input().strip()==text
 def gpu(self,uuid):
  if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',uuid):raise PermissionError('single GPU UUID required')
  v=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).strip().split(',')
  if len(v)!=3 or '4090' not in v[0] or int(v[1])<16384 or int(v[2])>=20:raise PermissionError('shared GPU unsuitable')
 def child(self,out,rid,stage,env,fd):return subprocess.Popen([sys.executable,'-u',str(ROOT/'experiments/ROUND-047/worker.py'),str(out),rid,stage],cwd=ROOT,env=env,close_fds=True,pass_fds=(fd,),start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
def run(svc,stage,rid,commit,uuid,gpu_cap,cpu_cap):
 if stage not in ('endpoint','evaluate') or not (0<gpu_cap<=1800 and 0<cpu_cap<=5400):raise PermissionError('invalid separately approved budget')
 out=output_path(stage,rid);ledger=svc.ledger(stage)
 if out.exists() or ledger.exists():raise PermissionError('prior attempt/ledger exists; no auto retry')
 t0=resource.getrusage(resource.RUSAGE_SELF);k0=resource.getrusage(resource.RUSAGE_CHILDREN)
 def used():
  t=resource.getrusage(resource.RUSAGE_SELF);k=resource.getrusage(resource.RUSAGE_CHILDREN);return t.ru_utime+t.ru_stime-t0.ru_utime-t0.ru_stime+k.ru_utime+k.ru_stime-k0.ru_utime-k0.ru_stime
 ids=identity();svc.verify_cpu();files=svc.review(stage,ids);svc.remote(commit,files)
 challenge='APPROVE EXP-035 '+stage.upper()+' '+commit+' '+ids['source_sha256']+' '+ids['contract_sha256']+' '+ids['models_sha256']+' '+ids['cpu_sha256']+' '+ids['source_review_sha256']+(' '+ids['endpoint_lock_sha256']+' '+ids['endpoint_review_sha256'] if stage=='evaluate' else '')+' '+uuid+' '+str(gpu_cap)+' '+str(cpu_cap)
 if not svc.confirm(challenge):raise PermissionError('human stage authorization missing')
 if used()>=cpu_cap:raise TimeoutError('CPU budget exhausted before GPU check')
 started=time.monotonic();svc.gpu(uuid)
 if shutil.disk_usage(ROOT/'experiments/EXP-035/runs').free<3*1024**3:raise OSError('insufficient output storage')
 if used()>=cpu_cap or time.monotonic()-started>=gpu_cap:raise TimeoutError('budget exhausted')
 token=os.urandom(32);write(ledger,{'state':'RUNNING','stage':stage,'run_id':rid,'identities':ids,'gpu_cap':gpu_cap,'cpu_cap':cpu_cap,'prior_training_ledger_sha256':sha(TRAIN_LEDGER)});out.mkdir(exist_ok=False);write(out/'authorization.json',{'scope':'EXP-035 '+stage,'authorization':svc.authorization,'review_commit':commit,'identities':ids,'gpu_uuid':uuid,'gpu_cap':gpu_cap,'cpu_cap':cpu_cap,'control_token_sha256':hashlib.sha256(token).hexdigest()})
 temp=Path('/tmp')/('exp035-'+rid.lower());temp.mkdir(mode=0o700,exist_ok=False);env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,TMPDIR=str(temp),CUPY_CACHE_DIR=str(temp/'cupy'),CUPY_CACHE_IN_MEMORY='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');r,w=os.pipe();env['ROUND047_CONTROL_FD']=str(r)
 try:p=svc.child(out,rid,stage,env,r)
 finally:os.close(r)
 try:os.write(w,token)
 finally:os.close(w)
 log=(out/(stage+'.log')).open('x')
 def forward():
  for line in p.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 th=threading.Thread(target=forward,daemon=True);th.start();reason=None
 try:
  import psutil
  while p.poll() is None:
   if time.monotonic()-started>=gpu_cap:reason='gpu_wall';break
   try:
    proc=psutil.Process(p.pid);live=[proc]+proc.children(recursive=True);val=sum(x.cpu_times().user+x.cpu_times().system for x in live if x.is_running())
    if used()+val>=cpu_cap:reason='cpu';break
   except (psutil.Error,ProcessLookupError):pass
   time.sleep(.25)
  if reason:os.killpg(p.pid,signal.SIGTERM)
  try:rc=p.wait(timeout=5)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);rc=p.wait()
 finally:th.join(timeout=2);log.close()
 elapsed=time.monotonic()-started;cpu=used()
 if reason is None and elapsed>gpu_cap:reason='gpu_wall_after_exit'
 if reason is None and cpu>cpu_cap:reason='cpu_after_exit'
 result={'exit_code':rc,'timeout':reason,'gpu_wall_seconds':elapsed,'measured_cpu_seconds':cpu,'limitations':'CPU polling can miss short or reaped descendants'};write(out/'budget_finished.json',result);tmp=ledger.with_suffix('.tmp');write(tmp,{'state':'FINISHED','stage':stage,'run_id':rid,**result});os.replace(tmp,ledger)
 if rc or reason:raise RuntimeError('stage failed; no automatic retry')
 if svc.authorization=='interactive exact challenge' and stage=='endpoint':
  wr=out/'worker_result.json';d=json.loads(wr.read_text());required=set(json.loads(CONTRACT.read_text())['endpoint']['required_checks']);seen=[x['name'] for x in d['records']]
  if d['synthetic'] or set(seen)!=required or any(seen.count(n)!=1 for n in required) or any(x['status']!='PASSED' for x in d['records']):raise RuntimeError('endpoint evidence incomplete')
  write(out/'candidate_evaluation_admission_lock.json',{'kind':'candidate_evaluation_admission','valid_evaluation_admission':False,'formal_evaluation_authorized':False,'independent_review':'PENDING','remote_sync':'PENDING','supervisor_exit_confirmation':'PENDING_EXTERNAL_AUDIT','contract_sha256':ids['contract_sha256'],'models_sha256':ids['models_sha256'],'source_sha256':ids['source_sha256'],'authorization_sha256':sha(out/'authorization.json'),'worker_result_sha256':sha(wr),'budget_sha256':sha(out/'budget_finished.json'),'supervisor_ledger_sha256':sha(ledger),'required_checks':sorted(required)})
 return result
if __name__=='__main__':
 if len(sys.argv)!=7:raise SystemExit('usage: supervisor.py STAGE RUN_ID REVIEW_COMMIT GPU_UUID GPU_SECONDS CPU_SECONDS')
 try:print(json.dumps(run(Real(),sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]),int(sys.argv[6]))))
 except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);raise SystemExit(2)
