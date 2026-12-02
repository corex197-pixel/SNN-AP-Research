"""Prospective child wrapper. Fixed C2 files are granted individually, never as a directory."""
import os,sys,json,hashlib,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(R/'experiments'/x) for x in ['ROUND-054','ROUND-053','ROUND-047','ROUND-043','ROUND-040','ROUND-037','ROUND-036','ROUND-035','ROUND-014']]+[str(R/'vendor/UniSparse')]
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
production=module('round060_reused_production_worker',R/'experiments/ROUND-054/worker.py')
workload=module('round060_object_calculation',R/'experiments/ROUND-060/object_workload.py')
C2DIR=R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001'
AUDIT=R/'experiments/EXP-036/runs/EXP-036-DIAG-PREP-001/cpu_static_audit.json'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
validate_activity=module('round060_historical_activity',R/'experiments/ROUND-060/historical_activity.py').validate_activity
def protected_c2_files():
 audit=json.loads(AUDIT.read_text());files=[C2DIR/'C2.pth',C2DIR/'C2_activity.json',C2DIR/'candidate_models.json']
 for p in files:
  item=audit['raw_files'][str(p.relative_to(R))]
  if sha(p)!=item['sha256']:raise PermissionError('fixed historical C2 file identity mismatch '+p.name)
 activity=json.loads((C2DIR/'C2_activity.json').read_text());candidates=json.loads((C2DIR/'candidate_models.json').read_text());plan=json.loads((R/'experiments/EXP-036/data_id_plan.json').read_text());validate_activity(activity,candidates,plan['D_cal'])
 return files
def install_narrow_read_permissions():
 files=protected_c2_files();previous=production.restrict
 def restricted(stage,base_files,dirs):
  if stage not in ('endpoint','evaluate'):raise PermissionError('unknown confinement stage')
  if any(Path(d).resolve() in [C2DIR.resolve(),R.resolve()] for d in dirs):raise PermissionError('history directory grant rejected')
  return previous(stage,list(base_files)+files,dirs)
 production.restrict=restricted
 return files
def run_confined(out,rid,stage,backend,synthetic_data=None,synthetic_sha=None):
 if stage not in ('objects','screen'):raise PermissionError('invalid stage')
 install_narrow_read_permissions()
 old_write=production.write
 def mapped(path,value):
  if isinstance(value,dict) and value.get('name')=='data_isolation':value['name']='data_isolation_4_workers'
  return old_write(path,value)
 production.write=mapped
 try:return production.run(out,rid,stage,backend,synthetic_data=synthetic_data,synthetic_sha=synthetic_sha)
 finally:production.write=old_write

def verify_control(out,stage):
 try:
  fd=int(os.environ.pop('ROUND060_CONTROL_FD'));token=os.read(fd,33);os.close(fd);a=json.loads((Path(out)/'authorization.json').read_text())
  if len(token)!=32 or hashlib.sha256(token).hexdigest()!=a['control_token_sha256'] or a['authorization']!='interactive exact challenge' or a['scope']!='EXP-036 '+stage:raise PermissionError('invalid supervisor control channel')
 except (KeyError,ValueError,OSError) as e:raise PermissionError('supervisor control channel required') from e
 return True
if __name__=='__main__':
 if len(sys.argv)!=4 or sys.argv[3]!='objects':raise SystemExit('object-only worker; screen refused')
 out,rid,stage=sys.argv[1:]
 try:
  verify_control(out,stage);protected_c2_files()
  # Copy only immutable metadata, never a model checkpoint or the historical ledger.
  for name in ('C2_activity.json','candidate_models.json'):
   dest=Path(out)/name
   with (C2DIR/name).open('rb') as src,dest.open('xb') as target:target.write(src.read())
  run_confined(out,rid,stage,workload.run)
 except BaseException as e:
  import traceback
  path=Path(out)/'failure.json'
  if not path.exists():production.write(path,{'status':'FAILED','error':repr(e),'traceback':traceback.format_exc()})
  raise
