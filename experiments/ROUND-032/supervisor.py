"""One-shot evaluation supervisor, with prior budget and human confirmation preserved."""
import os,sys,json,time,subprocess,threading,resource
from pathlib import Path
import psutil
import io_utils as IO
E=IO.E;ROOT=IO.ROOT
if len(sys.argv)!=2 or sys.argv[1]!='evaluate':raise SystemExit('only evaluate mode exists')
if not sys.stdin.isatty():raise SystemExit('interactive human approval required')
uuid=os.environ.get('CUDA_VISIBLE_DEVICES','');commit=os.environ.get('ROUND032_REVIEW_COMMIT','')
if not uuid.startswith('GPU-') or ',' in uuid or len(commit)!=40:raise SystemExit('single GPU UUID and reviewed commit required')
fields=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=name,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().split(',')
if len(fields)!=3 or '4090' not in fields[0] or int(fields[1].strip())<10240 or int(fields[2].strip())>=20:raise SystemExit('GPU unsuitable for shared use')
p=IO.path('resource_ledger.json');raw=p.read_bytes();trusted=subprocess.check_output(['git','show',commit+':experiments/EXP-034/resource_ledger.json'],cwd=ROOT)
if raw!=trusted:raise SystemExit('resource ledger differs from reviewed commit')
state=json.loads(raw)
if state['stages'] or (E/'evaluation_authorization_record.json').exists() or (E/'evaluation_run.log').exists():raise SystemExit('evaluation already attempted; no automatic retry')
remaining=300-state['gpu_wall_seconds'];cpu=1800-state['measured_cpu_seconds']-state['unmeasured_preparation_cpu_reserve_seconds']
if remaining<=20 or cpu<=60:raise SystemExit('insufficient budget')
state['stages'].append({'stage':'evaluation','state':'RUNNING','started_unix':time.time(),'gpu_uuid':uuid});IO.dump('resource_ledger.json',state)
env=os.environ.copy();env['ROUND032_REMAIN_WALL']=str(remaining);env['ROUND032_REMAIN_CPU']=str(cpu);start=time.monotonic();before=resource.getrusage(resource.RUSAGE_CHILDREN);proc=subprocess.Popen([str(ROOT/'.local/round014-venv/bin/python'),'-u',str(ROOT/'experiments/ROUND-032/entry.py')],stdin=None,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,env=env,text=True,bufsize=1)
def output():
 with IO.path('evaluation_run.log').open('x') as f:
  for line in proc.stdout:f.write(line);f.flush();print(line,end='',flush=True)
t=threading.Thread(target=output,daemon=True);t.start();timedout=False
def kill(force=False):
 try:
  p=psutil.Process(proc.pid)
  for c in reversed(p.children(recursive=True)):c.kill() if force else c.terminate()
  p.kill() if force else p.terminate()
 except psutil.Error:pass
while proc.poll() is None:
 if time.monotonic()-start>remaining:timedout=True;kill();break
 try:
  p=psutil.Process(proc.pid);values=[p]+p.children(recursive=True);used=sum(q.cpu_times().user+q.cpu_times().system for q in values if q.is_running())
  if used>cpu:timedout=True;kill();break
 except psutil.Error:pass
 time.sleep(1)
try:rc=proc.wait(timeout=5)
except subprocess.TimeoutExpired:kill(True);rc=proc.wait()
t.join(timeout=3);after=resource.getrusage(resource.RUSAGE_CHILDREN);wall=time.monotonic()-start;used=after.ru_utime-before.ru_utime+after.ru_stime-before.ru_stime;state['gpu_wall_seconds']+=wall;state['measured_cpu_seconds']+=used;state['stages'][-1]={'stage':'evaluation','state':'FINISHED','exit_code':rc,'timed_out':timedout,'gpu_uuid':uuid,'wall_seconds':wall,'measured_cpu_seconds':used,'cpu_limitations':'polling may miss children already reaped; preparation includes unmeasured reserve'};IO.dump('resource_ledger.json',state)
if rc or timedout:raise SystemExit('evaluation failed or budget exceeded; no retry')
