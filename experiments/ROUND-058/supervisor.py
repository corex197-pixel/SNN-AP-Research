"""Separate, one-shot diagnostic supervisor; independent review and human consent required."""
import os,sys,json,hashlib,subprocess,resource,signal,time,threading,re,shutil
from pathlib import Path
R=Path(__file__).resolve().parents[2];P=R/'experiments/EXP-036/runs/EXP-036-DIAG-PREP-001';FAIL=R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001';PRIOR=R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-001/objects_live_ledger.json';BRANCH='research/round-053-conv5-structured-screening'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2);f.flush();os.fsync(f.fileno())
def identities():
 c=read(P/'diagnostic_contract.json');audit=read(P/'cpu_static_audit.json');ledger=read(PRIOR)
 if sha(PRIOR)!=c['failed_ledger_sha256'] or ledger['state']!='FINISHED' or ledger['exit_code']!=1 or ledger['run_id']!='EXP-036-OBJECTS-001':raise PermissionError('prior failure ledger mismatch')
 for rel,info in audit['raw_files'].items():
  if sha(R/rel)!=info['sha256']:raise PermissionError('failure evidence mismatch '+rel)
 for v in audit['fixed_files'].values():
  if v['actual_sha256']!=v['expected_sha256']:raise PermissionError('fixed audit mismatch')
 for g in ('B1','C1'):
  p=R/'experiments/EXP-036/models/C1.pth' if g=='C1' else Path(read(R/'experiments/EXP-036/fixed_parent_models.json')['models']['B1']['path'])
  if sha(p)!=c[g+'_sha256']:raise PermissionError('model identity mismatch '+g)
 for x in read(R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-001/source_manifest_v7.json')['sources']+read(P/'source_manifest_v2.json')['sources']:
  if sha(R/x['path'])!=x['sha256']:raise PermissionError('source mismatch '+x['path'])
 return {'contract_sha256':sha(P/'diagnostic_contract.json'),'source_sha256':sha(P/'source_manifest_v2.json'),'cpu_sha256':sha(P/'cpu_tests_v2.json'),'prior_ledger_sha256':sha(PRIOR),'audit_sha256':sha(P/'cpu_static_audit.json')}
def run(rid,commit,uuid,gpu,cpu):
 if not re.fullmatch('EXP-036-DIAG-[0-9]{3}',rid) or not 0<gpu<=60 or not 0<cpu<=300:raise PermissionError('invalid diagnostic identity or budget')
 out=R/'experiments/EXP-036/runs'/rid;live=P/'diagnostic_live_ledger.json';review=P/'independent_review.json'
 if out.exists() or live.exists():raise FileExistsError('prior diagnostic attempt or ledger exists')
 ids=identities();rv=read(review)
 if rv.get('status')!='INDEPENDENT_REVIEW_PASSED' or any(rv.get(k)!=ids[k] for k in ['contract_sha256','source_sha256','cpu_sha256','prior_ledger_sha256']) or not rv.get('reviewer_statement') or not rv.get('review_date_utc'):raise PermissionError('independent diagnostic review mismatch')
 if read(P/'cpu_tests_v2.json').get('all_passed') is not True:raise PermissionError('CPU tests incomplete')
 ref='refs/heads/'+BRANCH
 if not re.fullmatch('[0-9a-f]{40}',commit) or subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip()!=commit or subprocess.check_output(['git','ls-remote','--exit-code','origin',ref],cwd=R,text=True,timeout=30).split()!=[commit,ref]:raise PermissionError('remote commit mismatch')
 for path in [review,P/'diagnostic_contract.json',P/'source_manifest_v2.json',P/'cpu_tests_v2.json',P/'cpu_static_audit.json',PRIOR]:
  if subprocess.check_output(['git','show',commit+':'+str(path.relative_to(R))],cwd=R)!=path.read_bytes():raise PermissionError('remote evidence mismatch')
 if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',uuid):raise PermissionError('invalid GPU UUID')
 challenge='APPROVE EXP-036 DIAG '+commit+' '+' '.join(ids[k] for k in ['contract_sha256','source_sha256','cpu_sha256','prior_ledger_sha256','audit_sha256'])+' '+sha(review)+' '+uuid+' '+str(gpu)+' '+str(cpu)
 if not sys.stdin.isatty():raise PermissionError('interactive human authorization required')
 print('Type exactly: '+challenge,flush=True)
 if input().strip()!=challenge:raise PermissionError('authorization mismatch')
 start=time.monotonic();r0=resource.getrusage(resource.RUSAGE_SELF);c0=resource.getrusage(resource.RUSAGE_CHILDREN)
 def used():
  a=resource.getrusage(resource.RUSAGE_SELF);b=resource.getrusage(resource.RUSAGE_CHILDREN);return a.ru_utime+a.ru_stime-r0.ru_utime-r0.ru_stime+b.ru_utime+b.ru_stime-c0.ru_utime-c0.ru_stime
 v=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).split(',')
 if len(v)!=3 or '4090' not in v[0] or int(v[1])<16384 or int(v[2])>=20 or shutil.disk_usage(R).free<3*1024**3:raise PermissionError('shared GPU or disk unsuitable')
 token=os.urandom(32);write(live,{'state':'RUNNING','run_id':rid,'prior_ledger_sha256':ids['prior_ledger_sha256'],'prior_budget_transfer':False});out.mkdir();write(out/'authorization.json',{'scope':'EXP-036 failed batch diagnosis','authorization':'interactive exact challenge','review_commit':commit,'identities':ids,'gpu_uuid':uuid,'gpu_cap':gpu,'cpu_cap':cpu,'control_token_sha256':hashlib.sha256(token).hexdigest()});tmp=Path('/tmp')/('exp036-'+rid.lower());tmp.mkdir(mode=0o700);env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,TMPDIR=str(tmp),CUPY_CACHE_DIR=str(tmp/'cupy'),CUPY_CACHE_IN_MEMORY='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');rd,wr=os.pipe();env['ROUND058_CONTROL_FD']=str(rd)
 try:p=subprocess.Popen([sys.executable,'-u',str(R/'experiments/ROUND-058/worker.py'),str(out),rid],cwd=R,env=env,pass_fds=(rd,),close_fds=True,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
 finally:os.close(rd)
 try:os.write(wr,token)
 finally:os.close(wr)
 log=(out/'diagnostic.log').open('x')
 def forward():
  for line in p.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 th=threading.Thread(target=forward,daemon=True);th.start();reason=None
 try:
  import psutil
  while p.poll() is None:
   if time.monotonic()-start>=gpu:reason='gpu_wall';break
   try:
    q=psutil.Process(p.pid);procs=[q]+q.children(recursive=True);livecpu=sum(x.cpu_times().user+x.cpu_times().system for x in procs if x.is_running())
    if used()+livecpu>=cpu:reason='cpu';break
   except (psutil.Error,ProcessLookupError):pass
   time.sleep(.25)
  if reason:os.killpg(p.pid,signal.SIGTERM)
  try:rc=p.wait(timeout=5)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);rc=p.wait()
 finally:th.join(timeout=2);log.close()
 elapsed=time.monotonic()-start;measured=used()
 if reason is None and (elapsed>gpu or measured>cpu):reason='budget_after_exit'
 report={'exit_code':rc,'timeout':reason,'gpu_wall_seconds':elapsed,'measured_cpu_seconds':measured,'prior_ledger_sha256':ids['prior_ledger_sha256'],'limitations':'polling may miss short or reaped descendants; preflight setup excluded'};write(out/'budget_finished.json',report);temp=live.with_suffix('.tmp');write(temp,{'state':'FINISHED','run_id':rid,**report});os.replace(temp,live)
 if rc or reason:raise RuntimeError('diagnostic failed; no automatic retry')
 return report
if __name__=='__main__':
 if len(sys.argv)!=6:raise SystemExit('usage: supervisor RUN_ID REVIEW_COMMIT GPU_UUID GPU_SECONDS CPU_SECONDS')
 try:print(json.dumps(run(sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))))
 except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);raise SystemExit(2)
