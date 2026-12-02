"""Screen-only authorized child; inherits train-only confined worker and fixed screen math."""
import os,sys,json,hashlib,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2]
def load(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
if __name__=='__main__':
 if len(sys.argv)!=4 or sys.argv[3]!='screen':raise SystemExit('screen-only worker')
 out,rid,stage=sys.argv[1:]
 try:
  fd=int(os.environ.pop('ROUND063_CONTROL_FD'));token=os.read(fd,33);os.close(fd);a=json.loads((Path(out)/'authorization.json').read_text())
  if len(token)!=32 or hashlib.sha256(token).hexdigest()!=a['control_token_sha256'] or a['authorization']!='interactive exact challenge' or a['scope']!='EXP-036 screen':raise PermissionError('invalid supervisor channel')
 except (KeyError,ValueError,OSError) as e:raise SystemExit('supervisor authorization required') from e
 w=load('round063_inherited_worker',R/'experiments/ROUND-060/worker.py');backend=load('round063_screen_backend',R/'experiments/ROUND-063/screen_backend.py')
 try:w.run_confined(out,rid,'screen',backend.run)
 except BaseException as e:
  import traceback
  p=Path(out)/'failure.json'
  if not p.exists():w.production.write(p,{'status':'FAILED','error':repr(e),'traceback':traceback.format_exc()})
  raise
