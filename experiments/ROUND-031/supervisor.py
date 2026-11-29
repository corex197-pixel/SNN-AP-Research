"""Persistent total budget and one-shot smoke/training/endpoint supervisor."""
import os,sys,json,time,subprocess,signal,threading,resource,hashlib
from pathlib import Path
import psutil
from io_utils import BASE,dump
ROOT=BASE.parents[1];ledger=BASE/'resource_ledger.json';mode=sys.argv[1] if len(sys.argv)>1 else ''
if mode not in ('smoke','start'):raise SystemExit('use smoke or start')
uuid=os.environ.get('CUDA_VISIBLE_DEVICES','')
if not uuid.startswith('GPU-') or ',' in uuid:raise SystemExit('set CUDA_VISIBLE_DEVICES to exactly one authorized GPU UUID')
fields=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
if len(fields)!=3 or '4090' not in fields[0] or int(fields[1].strip())<10240 or int(fields[2].strip())>=20:raise SystemExit('GPU not suitable for shared usage')
if ledger.exists():state=json.loads(ledger.read_text())
else:
 if mode!='smoke':raise SystemExit('pre-existing smoke ledger required')
 state={'gpu_process_wall_seconds':0.,'measured_cpu_seconds':0.,'cpu_unmeasured_preparation_reserve_seconds':300.,'stages':[],'gpu_budget_seconds':1800,'cpu_budget_seconds':5400};dump('resource_ledger.json',state)
if mode=='smoke' and any(z['stage']=='smoke' for z in state['stages']):raise SystemExit('no repeated smoke')
if mode=='start' and (not any(z['stage']=='smoke' and z['exit_code']==0 for z in state['stages']) or any(z['stage'] in ('training','endpoint') for z in state['stages'])):raise SystemExit('no completed smoke or attempt already exists')
if mode=='start':
 reviewed=os.environ.get('ROUND031_REVIEW_COMMIT','')
 if len(reviewed)!=40:raise SystemExit('reviewed commit required')
 try:baseline=subprocess.check_output(['git','show',reviewed+':experiments/EXP-033/resource_ledger.json'],cwd=ROOT,stderr=subprocess.DEVNULL)
 except subprocess.CalledProcessError:raise SystemExit('remote-reviewed budget ledger missing')
 if baseline!=ledger.read_bytes():raise SystemExit('budget ledger differs from reviewed commit; refusing reset')
def terminate_tree(pid,force=False):
 try:
  pr=psutil.Process(pid);children=pr.children(recursive=True)
  for q in reversed(children):q.kill() if force else q.terminate()
  pr.kill() if force else pr.terminate()
 except psutil.Error:pass
def run(stage,script):
 remain=1800-state['gpu_process_wall_seconds'];cpu=5400-state['cpu_unmeasured_preparation_reserve_seconds']-state['measured_cpu_seconds'];cap=min(remain,300) if stage=='smoke' else remain
 if remain<=0 or cpu<=0:raise RuntimeError('budget exhausted')
 env=os.environ.copy();env['ROUND031_REMAIN_WALL']=str(remain);env['ROUND031_REMAIN_CPU']=str(cpu)
 log=BASE/(stage+'_run.log')
 if log.exists():raise FileExistsError(log)
 state['stages'].append({'stage':stage,'state':'RUNNING','started_unix':time.time(),'gpu_uuid':uuid});dump('resource_ledger.json',state)
 start=time.monotonic();before=resource.getrusage(resource.RUSAGE_CHILDREN);p=subprocess.Popen([str(ROOT/'.local/round014-venv/bin/python'),'-u',str(ROOT/'experiments/ROUND-031'/script)],stdin=None,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,start_new_session=False,text=True,bufsize=1)
 def forward():
  with log.open('x') as f:
   for line in p.stdout:f.write(line);f.flush();print(line,end='',flush=True)
 t=threading.Thread(target=forward,daemon=True);t.start();timedout=False;cpu_live=0.
 while p.poll() is None:
  if time.monotonic()-start>cap:timedout=True;terminate_tree(p.pid);break
  try:
   pr=psutil.Process(p.pid);ps=[pr]+pr.children(recursive=True);cpu_live=sum(q.cpu_times().user+q.cpu_times().system for q in ps if q.is_running())
   if cpu_live>cpu:timedout=True;terminate_tree(p.pid);break
  except (psutil.Error,ProcessLookupError):pass
  time.sleep(1)
 try:rc=p.wait(timeout=5)
 except subprocess.TimeoutExpired:terminate_tree(p.pid,True);rc=p.wait()
 t.join(timeout=3);after=resource.getrusage(resource.RUSAGE_CHILDREN);actual=after.ru_utime-before.ru_utime+after.ru_stime-before.ru_stime;wall=time.monotonic()-start;state['gpu_process_wall_seconds']+=wall;state['measured_cpu_seconds']+=actual;state['stages'][-1]={'stage':stage,'state':'FINISHED','wall_seconds':wall,'measured_cpu_seconds':actual,'exit_code':rc,'timed_out':timedout,'gpu_uuid':uuid,'cpu_limitations':'live process polling can miss already reaped descendants'};dump('resource_ledger.json',state)
 if rc or timedout:raise RuntimeError(stage+' failed or budget expired; no automatic restart')
if mode=='smoke':run('smoke','smoke.py')
else:
 if not sys.stdin.isatty():raise SystemExit('manual interactive authorization required')
 run('training','train.py');run('endpoint','endpoint_admission.py')
