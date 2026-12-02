"""EXP-036 separate one-shot object/screen supervision; never auto-authorize."""
import os,sys,json,time,hashlib,subprocess,re,resource,shutil,signal,threading,math
from pathlib import Path
R=Path(__file__).resolve().parents[2];BASE=R/'experiments/EXP-036';I=BASE/'runs/EXP-036-INTEGRATION-001';SOURCE=I/'source_manifest_v7.json';CPU=I/'cpu_entry_evidence_v7.json';CONTRACT=I/'object_contract.json';BRANCH='research/round-053-conv5-structured-screening';RUNS=BASE/'runs';ENTRY_REVIEW=I/'entry_review.json';OBJECT_REVIEW=I/'object_review.json';OBJECT=RUNS/'EXP-036-OBJECTS-001'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,v):
 with Path(p).open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def outpath(stage,rid):
 tag={'objects':'OBJECTS','screen':'SCREEN'}.get(stage)
 if not tag or not re.fullmatch('EXP-036-'+tag+'-[0-9]{3}',rid):raise ValueError('invalid stage or run ID')
 p=(RUNS/rid).resolve()
 if p.parent!=RUNS.resolve():raise ValueError('output escape')
 return p
def identity():
 c=read(CONTRACT);manifest=read(SOURCE)
 for path,expected in c['fixed_files'].items():
  if sha(R/path)!=expected:raise PermissionError('fixed file mismatch '+path)
 for x in manifest['sources']:
  p=(R/x['path']).resolve()
  if R not in p.parents or sha(p)!=x['sha256']:raise PermissionError('source mismatch '+x['path'])
 if sha(BASE/'models/C1.pth')!=c['C1_sha256']:raise PermissionError('C1 identity mismatch')
 from fixed_identity import check
 fixed=read(BASE/'fixed_parent_models.json');check(fixed);parents=fixed['models']
 for name,v in parents.items():
  if sha(v['path'])!=v['sha256']:raise PermissionError('parent mismatch '+name)
 return {'source_sha256':sha(SOURCE),'contract_sha256':sha(CONTRACT),'config_sha256':sha(BASE/'config.json'),'data_plan_sha256':sha(BASE/'data_id_plan.json'),'C1_sha256':c['C1_sha256'],'cpu_sha256':sha(CPU)}
def verify_cpu(ids):
 x=read(CPU);required={'missing_human','remote_identity','fixed_tamper','object_missing','synthetic_refused','screen_missing_review','direct_worker','isolation','budget_conflict','output_protection','positive_objects','positive_screen','screen_gate_integers','sample_id_mapping','supervisor_failure','production_imports','adapter_equivalence','historical_manifest_tamper','post_sop_state','fixed_loader_identity','production_data_control_flow'}
 if x.get('mode')!='SYNTHETIC_CPU_ENTRY' or set(x.get('passed',[]))!=required or len(x.get('tests',[]))!=len(required) or any(not v.get('passed') for v in x['tests']) or x.get('gpu_calls')!=0 or x.get('real_model_forward')!=0 or x.get('real_images')!=0 or x.get('identities')!={k:ids[k] for k in ['source_sha256','contract_sha256','config_sha256','data_plan_sha256','C1_sha256']}:raise PermissionError('CPU integration evidence incomplete')
def object_evidence(ids):
 lock=OBJECT/'candidate_screening_lock.json';result=OBJECT/'worker_result.json';budget=OBJECT/'budget_finished.json';ledger=I/'objects_live_ledger.json';auth=OBJECT/'authorization.json';manifest=OBJECT/'candidate_models.json';activity=OBJECT/'C2_activity.json';isolation=OBJECT/'worker_isolation.json'
 for p in [lock,result,budget,ledger,auth,manifest,activity,isolation,OBJECT_REVIEW]:
  if not p.is_file():raise PermissionError('missing object evidence or independent review')
 l=read(lock);w=read(result);b=read(budget);lg=read(ledger);a=read(auth);m=read(manifest);rev=read(OBJECT_REVIEW);required=read(CONTRACT)['object_checks'];names=[v['name'] for v in w['records']]
 if l.get('kind')!='candidate_screening_lock' or l.get('valid_screening_authorization') is not False or l.get('source_sha256')!=ids['source_sha256'] or l.get('contract_sha256')!=ids['contract_sha256'] or l.get('candidate_manifest_sha256')!=sha(manifest) or l.get('activity_sha256')!=sha(activity) or l.get('isolation_sha256')!=sha(isolation) or l.get('worker_result_sha256')!=sha(result) or l.get('budget_sha256')!=sha(budget) or l.get('ledger_sha256')!=sha(ledger) or l.get('authorization_sha256')!=sha(auth):raise PermissionError('object lock mismatch')
 if w.get('backend')!='run' or w.get('synthetic') is not False or w.get('result',{}).get('status')!='OBJECTS_COMPLETED' or set(names)!=set(required) or len(names)!=len(required) or any(v['status']!='PASSED' or not v.get('actual') for v in w['records']):raise PermissionError('object checks missing, failed or synthetic')
 if b.get('exit_code')!=0 or b.get('timeout') is not None or lg.get('state')!='FINISHED' or lg.get('exit_code')!=0 or lg.get('stage')!='objects' or any(lg.get(k)!=b.get(k) for k in ['gpu_wall_seconds','measured_cpu_seconds','timeout']):raise PermissionError('object supervisor unsuccessful')
 if a.get('authorization')!='interactive exact challenge' or a.get('scope')!='EXP-036 objects' or b['gpu_wall_seconds']>a['gpu_cap'] or b['measured_cpu_seconds']>a['cpu_cap']:raise PermissionError('object authorization/budget invalid')
 if Path(m['C2_path']).resolve()!=(OBJECT/'C2.pth').resolve() or sha(m['C2_path'])!=m['C2_sha256'] or m['C1_sha256']!=ids['C1_sha256']:raise PermissionError('candidate identity mismatch')
 for i,row in enumerate(w['records'],1):
  if read(OBJECT/('check-%02d.json'%i))!=row:raise PermissionError('object individual record mismatch')
 by={v['name']:v['actual'] for v in w['records']}
 for g in ['C1','C2']:
  if by['physical_slices_and_parameters'][g].get('passed') is not True or by['physical_slices_and_parameters'][g].get('parameter_count')!=18754372:raise PermissionError('physical object check invalid')
  rows=by['gated_vs_compact_logits'][g+'_batches']
  if len(rows)!=8 or any(v.get('batch_size')!=64 or v.get('finite') is not True or v.get('binary_spikes') is not True or v.get('normalized_time_max',2)>1e-5 or v.get('normalized_mean_max',2)>1e-5 or v.get('activation5_mismatches')!=0 or v.get('activation_fc1_mismatches')!=0 or v.get('same_batch_exact') is not True for v in rows):raise PermissionError('actual object comparison invalid')
  if [int(x) for row in rows for x in row['ids']]!=read(BASE/'data_id_plan.json')['D_cal']:raise PermissionError('object sample IDs invalid')
 refs=by['neuron_refs_reset']
 if any(not refs.get(g+'_refs') or not all(refs[g+'_refs'].values()) or not refs.get(g+'_reset') or not all(refs[g+'_reset'].values()) for g in ['C1','C2']):raise PermissionError('reference or reset evidence invalid')
 ix=by['fc1_64_index_mapping']
 if ix.get('C1_deleted')!=read(BASE/'C1_manifest.json')['deleted_sorted'] or ix.get('C2_deleted')!=m['C2_deleted'] or ix.get('C1_fc1_input_count')!=15360 or ix.get('C2_fc1_input_count')!=15360:raise PermissionError('channel index evidence invalid')
 for name in ['finite_logits_spikes','retained_activation5_and_fc1_spikes','same_batch_repeatability_reset']:
  if by[name]!=by['gated_vs_compact_logits']:raise PermissionError('object check observations differ')
 iso=read(isolation);di=by['data_isolation']
 if iso.get('stage')!='objects' or di.get('main_denials')!=iso.get('main_denials') or di.get('workers')!=iso.get('workers') or len(iso.get('main_denials',[]))!=8 or any(x.get('errno')!=13 for x in iso['main_denials']) or len(iso.get('workers',{}))!=4 or any(len(v.get('denials',[]))!=8 or any(z.get('errno')!=13 for z in v['denials']) for v in iso['workers'].values()):raise PermissionError('actual isolation evidence invalid')
 ac=read(activity);expected_ids=read(BASE/'data_id_plan.json')['D_cal'];counts=ac.get('counts',[]);scores=ac.get('scores',[]);den=ac.get('denominator',0)
 if ac.get('ids')!=expected_ids or ac.get('batch_sizes')!=[64]*8 or len(counts)!=256 or len(scores)!=256 or den<=0 or any(not math.isfinite(x) or not math.isfinite(scores[i]) or x<0 or x>den or abs(scores[i]-x/den)>1e-12 for i,x in enumerate(counts)) or ac.get('score_order')!=sorted(range(256),key=lambda i:(scores[i],i)) or ac.get('selected_order')!=ac['score_order'][:16] or sorted(ac['selected_order'])!=m['C2_deleted']:raise PermissionError('C2 activity evidence invalid')
 protection=by['fixed_model_protection'];fixed=read(BASE/'fixed_parent_models.json')['models']
 if protection.get('fixed_sha256_before_after')!={g:fixed[g]['sha256'] for g in ['B0','B1','B2']} or protection.get('C1_sha256')!=ids['C1_sha256'] or protection.get('C2_sha256')!=m['C2_sha256'] or protection.get('persistent_state_unchanged') is not True:raise PermissionError('object protection evidence invalid')
 for g in ['C1','C2']:
  so=by['SOP_counting'][g]
  if [x['size'] for x in so['batches']]!=[64,20] or not so['layers'] or [int(i) for batch in so['batches'] for i in batch['ids']]!=expected_ids[:84] or any(set(batch['layers'])!=set(so['layers']) or any(not math.isfinite(v['actual']) or not math.isfinite(v['reference']) or abs(v['actual']-v['reference'])>.01+1e-6*abs(v['reference']) for v in batch['layers'].values()) for batch in so['batches']):raise PermissionError('SOP evidence invalid')
 if rev.get('status')!='INDEPENDENT_REVIEW_PASSED' or rev.get('lock_sha256')!=sha(lock) or rev.get('contract_sha256')!=ids['contract_sha256'] or not rev.get('reviewer_statement') or not rev.get('review_date_utc'):raise PermissionError('independent object review mismatch')
 ids.update(object_lock_sha256=sha(lock),object_review_sha256=sha(OBJECT_REVIEW),C2_sha256=m['C2_sha256'],C2_path=m['C2_path'],C2_deleted=m['C2_deleted']);return [lock,result,budget,ledger,auth,manifest,activity,isolation,OBJECT_REVIEW]+[OBJECT/('check-%02d.json'%i) for i in range(1,len(w['records'])+1)],b
class Real:
 authorization='interactive exact challenge'
 def verify(self,ids,stage):
  verify_cpu(ids)
  if not ENTRY_REVIEW.exists():raise PermissionError('independent entry review missing')
  rv=read(ENTRY_REVIEW)
  if rv.get('status')!='INDEPENDENT_REVIEW_PASSED' or any(rv.get(k)!=ids[k] for k in ['source_sha256','contract_sha256','cpu_sha256']) or not rv.get('reviewer_statement') or not rv.get('review_date_utc'):raise PermissionError('entry review mismatch')
  ids['entry_review_sha256']=sha(ENTRY_REVIEW);paths=[ENTRY_REVIEW,SOURCE,CPU,CONTRACT,BASE/'config.json',BASE/'data_id_plan.json',BASE/'C1_manifest.json'];used={'gpu_wall_seconds':0,'measured_cpu_seconds':0}
  if stage=='screen':extra,used=object_evidence(ids);paths+=extra
  return paths,used
 def remote(self,commit,paths):
  if not re.fullmatch('[0-9a-f]{40}',commit) or subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip()!=commit:raise PermissionError('local commit mismatch')
  ref='refs/heads/'+BRANCH
  if subprocess.check_output(['git','ls-remote','--exit-code','origin',ref],cwd=R,text=True,timeout=30).split()!=[commit,ref]:raise PermissionError('remote branch mismatch')
  for p in paths:
   if subprocess.check_output(['git','show',commit+':'+str(Path(p).relative_to(R))],cwd=R)!=Path(p).read_bytes():raise PermissionError('remote evidence mismatch '+str(p))
 def confirm(self,s):
  if not sys.stdin.isatty():return False
  print('Type exactly: '+s,flush=True);return input().strip()==s
 def gpu(self,uuid):
  if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',uuid):raise PermissionError('GPU UUID invalid')
  v=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10).split(',')
  if len(v)!=3 or '4090' not in v[0] or int(v[1])<16384 or int(v[2])>=20:raise PermissionError('shared GPU unsuitable')
 def child(self,out,rid,stage,env,fd):return subprocess.Popen([sys.executable,'-u',str(R/'experiments/ROUND-054/worker.py'),str(out),rid,stage],cwd=R,env=env,pass_fds=(fd,),close_fds=True,start_new_session=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
def run(svc,stage,rid,commit,uuid,gpu_cap,cpu_cap):
 if stage not in ['objects','screen'] or not(0<gpu_cap<=300 and 0<cpu_cap<=900):raise PermissionError('invalid separately authorized budget')
 out=outpath(stage,rid);ledger=I/(stage+'_live_ledger.json')
 if out.exists() or ledger.exists():raise PermissionError('prior output or budget exists')
 begin=resource.getrusage(resource.RUSAGE_SELF);children=resource.getrusage(resource.RUSAGE_CHILDREN)
 def used():
  x=resource.getrusage(resource.RUSAGE_SELF);y=resource.getrusage(resource.RUSAGE_CHILDREN);return x.ru_utime+x.ru_stime-begin.ru_utime-begin.ru_stime+y.ru_utime+y.ru_stime-children.ru_utime-children.ru_stime
 ids=identity();paths,previous=svc.verify(ids,stage)
 if previous['gpu_wall_seconds']+gpu_cap>300 or previous['measured_cpu_seconds']+cpu_cap>900:raise PermissionError('cumulative budget conflict')
 svc.remote(commit,paths);challenge='APPROVE EXP-036 '+stage.upper()+' '+commit+' '+' '.join(ids[k] for k in ['source_sha256','contract_sha256','config_sha256','data_plan_sha256','C1_sha256','cpu_sha256','entry_review_sha256'])+(' '+ids['object_lock_sha256']+' '+ids['object_review_sha256']+' '+ids['C2_sha256'] if stage=='screen' else '')+' '+uuid+' '+str(gpu_cap)+' '+str(cpu_cap)
 if not svc.confirm(challenge):raise PermissionError('human authorization missing')
 if used()>=cpu_cap:raise TimeoutError('CPU budget before GPU check')
 t=time.monotonic();svc.gpu(uuid)
 if shutil.disk_usage(RUNS).free<3*1024**3:raise OSError('insufficient disk')
 token=os.urandom(32);write(ledger,{'state':'RUNNING','stage':stage,'run_id':rid,'previous':previous});out.mkdir(exist_ok=False)
 auth={'scope':'EXP-036 '+stage,'authorization':svc.authorization,'review_commit':commit,'identities':ids,'gpu_uuid':uuid,'gpu_cap':gpu_cap,'cpu_cap':cpu_cap,'control_token_sha256':hashlib.sha256(token).hexdigest()}
 if stage=='screen':auth.update(C2_path=ids['C2_path'],C2_sha256=ids['C2_sha256'],C2_deleted=ids['C2_deleted'])
 write(out/'authorization.json',auth);tmp=Path('/tmp')/('exp036-'+rid.lower());tmp.mkdir(mode=0o700,exist_ok=False);env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=uuid,TMPDIR=str(tmp),CUPY_CACHE_DIR=str(tmp/'cupy'),CUPY_CACHE_IN_MEMORY='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1');rd,wr=os.pipe();env['ROUND054_CONTROL_FD']=str(rd)
 try:p=svc.child(out,rid,stage,env,rd)
 finally:os.close(rd)
 try:os.write(wr,token)
 finally:os.close(wr)
 log=(out/(stage+'.log')).open('x')
 def forward():
  for line in p.stdout:log.write(line);log.flush();print(line,end='',flush=True)
 th=threading.Thread(target=forward,daemon=True);th.start();reason=None
 try:
  import psutil
  while p.poll() is None:
   if time.monotonic()-t>=gpu_cap:reason='gpu_wall';break
   try:
    proc=psutil.Process(p.pid);live=[proc]+proc.children(recursive=True);val=sum(q.cpu_times().user+q.cpu_times().system for q in live if q.is_running())
    if used()+val>=cpu_cap:reason='cpu';break
   except (psutil.Error,ProcessLookupError):pass
   time.sleep(.25)
  if reason:os.killpg(p.pid,signal.SIGTERM)
  try:rc=p.wait(timeout=5)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);rc=p.wait()
 finally:th.join(timeout=2);log.close()
 wall=time.monotonic()-t;cpu=used()
 if reason is None and (wall>gpu_cap or cpu>cpu_cap):reason='budget_after_exit'
 result={'exit_code':rc,'timeout':reason,'gpu_wall_seconds':wall,'measured_cpu_seconds':cpu,'limitations':'CPU polling can miss short or reaped descendants'};write(out/'budget_finished.json',result);temp=ledger.with_suffix('.tmp');write(temp,{'state':'FINISHED','stage':stage,'run_id':rid,**result});os.replace(temp,ledger)
 if rc or reason:raise RuntimeError('stage failed; no automatic retry')
 if stage=='objects' and svc.authorization=='interactive exact challenge':
  w=read(out/'worker_result.json');required=read(CONTRACT)['object_checks'];names=[v['name'] for v in w['records']]
  if w.get('backend')!='run' or w.get('synthetic') is not False or set(names)!=set(required) or len(names)!=len(required) or any(v['status']!='PASSED' for v in w['records']):raise RuntimeError('object evidence incomplete')
  write(out/'candidate_screening_lock.json',{'kind':'candidate_screening_lock','valid_screening_authorization':False,'independent_review':'PENDING','remote_sync':'PENDING','supervisor_exit_confirmation':'PENDING_EXTERNAL_AUDIT','source_sha256':ids['source_sha256'],'contract_sha256':ids['contract_sha256'],'candidate_manifest_sha256':sha(out/'candidate_models.json'),'activity_sha256':sha(out/'C2_activity.json'),'isolation_sha256':sha(out/'worker_isolation.json'),'worker_result_sha256':sha(out/'worker_result.json'),'budget_sha256':sha(out/'budget_finished.json'),'ledger_sha256':sha(ledger),'authorization_sha256':sha(out/'authorization.json')})
 return result
if __name__=='__main__':
 if len(sys.argv)!=7:raise SystemExit('usage: supervisor.py STAGE RUN_ID REVIEW_COMMIT GPU_UUID GPU_SECONDS CPU_SECONDS')
 try:print(json.dumps(run(Real(),sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5]),int(sys.argv[6]))))
 except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);raise SystemExit(2)
