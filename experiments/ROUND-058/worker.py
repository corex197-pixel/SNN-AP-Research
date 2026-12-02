"""Separate human-authorized child; reuse production train-only Landlock worker."""
import sys,os,json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R/'experiments/ROUND-054'));sys.path.insert(0,str(R/'experiments/ROUND-058'))
if __name__=='__main__':
 if len(sys.argv)!=3:raise SystemExit('usage: worker OUTPUT RUN_ID')
 try:
  fd=int(os.environ.pop('ROUND058_CONTROL_FD'));token=os.read(fd,33);os.close(fd);a=json.loads((Path(sys.argv[1])/'authorization.json').read_text())
  if len(token)!=32 or hashlib.sha256(token).hexdigest()!=a['control_token_sha256'] or a['authorization']!='interactive exact challenge' or a['scope']!='EXP-036 failed batch diagnosis':raise PermissionError('invalid control channel')
 except (KeyError,ValueError,OSError,PermissionError) as e:raise SystemExit('supervisor authorization required') from e
 import importlib.util
 spec=importlib.util.spec_from_file_location('round054_production_worker',R/'experiments/ROUND-054/worker.py');production=importlib.util.module_from_spec(spec);spec.loader.exec_module(production)
 spec2=importlib.util.spec_from_file_location('round058_diagnostic',R/'experiments/ROUND-058/diagnostic.py');diag=importlib.util.module_from_spec(spec2);spec2.loader.exec_module(diag);diagnose=diag.run
 try:production.run(sys.argv[1],sys.argv[2],'objects',diagnose)
 except BaseException as e:
  import traceback
  p=Path(sys.argv[1])/'failure.json'
  if not p.exists():production.write(p,{'status':'FAILED','error':repr(e),'traceback':traceback.format_exc()})
  raise
