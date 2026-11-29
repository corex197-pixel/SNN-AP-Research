"""Stage-A command supervisor: process-group wall cap and measured child CPU usage."""
import os,sys,time,json,resource,subprocess,signal
from pathlib import Path
import output
root=Path(__file__).resolve().parents[2];os.chdir(root)
stage=sys.argv[1]; caps={'cpu':600,'gpu':285,'verify':600}; scripts={'cpu':'cpu_preflight.py','gpu':'gpu_preflight.py','verify':'independent_verify.py'}
if stage not in caps:raise SystemExit('invalid stage')
e=root/'experiments/EXP-032'; log=output.path(stage+'_supervisor.log'); report=output.path(stage+'_supervisor_resource.json')
if log.exists() or report.exists():raise SystemExit('refusing to overwrite existing run evidence')
env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=os.environ.get('ROUND030_GPU_UUID','') if stage=='gpu' else ''
if stage=='gpu' and not env['CUDA_VISIBLE_DEVICES'].startswith('GPU-'):raise SystemExit('GPU UUID required')
before=resource.getrusage(resource.RUSAGE_CHILDREN);start=time.monotonic();timedout=False
with log.open('x') as out:
 p=subprocess.Popen([str(root/'.local/round014-venv/bin/python'),str(root/'experiments/ROUND-030'/scripts[stage])],stdout=out,stderr=subprocess.STDOUT,env=env,start_new_session=True)
 try:rc=p.wait(timeout=caps[stage])
 except subprocess.TimeoutExpired:
  timedout=True;os.killpg(p.pid,signal.SIGTERM)
  try:rc=p.wait(timeout=3)
  except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);rc=p.wait()
after=resource.getrusage(resource.RUSAGE_CHILDREN);result={'stage':stage,'exit_code':rc,'timed_out':timedout,'wall_seconds':time.monotonic()-start,'child_cpu_seconds':after.ru_utime-before.ru_utime+after.ru_stime-before.ru_stime,'gpu_uuid':env['CUDA_VISIBLE_DEVICES'] if stage=='gpu' else None,'process_tree_accounting':'waited child and reaped descendants; work preceding this supervisor not included'};report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True);sys.exit(0 if rc==0 and not timedout else 1)
