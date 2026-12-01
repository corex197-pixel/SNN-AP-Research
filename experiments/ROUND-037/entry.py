"""Stage admission dispatcher; production workload implementations remain incomplete."""
import os,sys,json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];RUN=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-002';BRANCH='research/round-037-structured-baseline-final-integration'
STAGES=('preflight','train','endpoint','evaluate')
REQUIRED={'preflight':{'cpu_identity','cpu_isolation','entry_synthetic'},'train':{'A1_object','B1_object','amp','recovery','entry_synthetic'},'endpoint':{'A2_training','B2_training','B3_training','entry_synthetic'},'evaluate':{'A2_endpoint','B2_endpoint','B3_endpoint','entry_synthetic'}}
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(8388608),b''):h.update(chunk)
 return h.hexdigest()
def inspect(stage,s):
 if stage not in STAGES:raise ValueError('unknown stage')
 errors=[];lock=s['lock'];expected=REQUIRED[stage]
 if lock.get('stage')!=stage or set(lock.get('required',[]))!=expected:errors.append('required_contract')
 records=lock.get('checks',{});
 if set(records)!=expected or any(not isinstance(records.get(k),dict) or records[k].get('status')!='PASSED' or records[k].get('exit_code')!=0 or not records[k].get('evidence_sha256') for k in expected):errors.append('object_evidence')
 for key in ['fixed_models','config','source','remote','budget','isolation']:
  if s.get(key) is not True:errors.append(key)
 if stage=='evaluate' and s.get('endpoints') is not True:errors.append('endpoints')
 return errors
def run_entry(stage,ctx):
 snap=ctx.snapshot(stage);errors=inspect(stage,snap)
 if errors:raise PermissionError('DENIED:'+','.join(errors))
 if not ctx.human_authorization(stage,snap):raise PermissionError('DENIED:human_authorization')
 ctx.establish_isolation(stage)
 return ctx.execute(stage)
class RealContext:
 """Rejects on missing fixed files or remote identity before any dataset is opened."""
 def snapshot(self,stage):
  lockpath=RUN/('future_'+stage+'_lock.json');manifest=RUN/'future_source_manifest.json';config=ROOT/'experiments/EXP-035/config.json';commit=os.environ.get('ROUND037_REVIEW_COMMIT','')
  if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit):raise PermissionError('reviewed commit required')
  if not lockpath.is_file() or not manifest.is_file():raise PermissionError('future stage lock or source manifest missing')
  lock=json.loads(lockpath.read_text());m=json.loads(manifest.read_text());ref='refs/heads/'+BRANCH
  remote=subprocess.check_output(['git','ls-remote','--exit-code','origin',ref],cwd=ROOT,text=True,timeout=30).split()
  if remote!=[commit,ref] or subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=commit:raise PermissionError('remote commit mismatch')
  for p in (lockpath,manifest,config):
   rel=str(p.relative_to(ROOT));remote_bytes=subprocess.check_output(['git','show',commit+':'+rel],cwd=ROOT,timeout=20)
   if remote_bytes!=p.read_bytes():raise PermissionError('reviewed file mismatch '+rel)
  source_ok=all(digest(ROOT/e['path'])==e['sha256'] for e in m['sources'])
  evidence_ok=True
  for record in lock.get('checks',{}).values():
   p=(ROOT/record.get('path','')).resolve()
   if ROOT not in p.parents or not p.is_file() or digest(p)!=record.get('evidence_sha256'):evidence_ok=False
  from model_loader import FILES
  fixed=all(digest(ROOT/p)==h for p,h in FILES.values())
  return {'lock':lock,'fixed_models':fixed and evidence_ok,'config':digest(config)==lock.get('config_sha256'),'source':source_ok and digest(manifest)==lock.get('source_manifest_sha256'),'remote':True,'budget':False,'isolation':False,'endpoints':False,'commit':commit}
 def human_authorization(self,stage,snap):
  if not sys.stdin.isatty():return False
  challenge='APPROVE EXP-035 '+stage+' '+snap['commit'];print('Type exactly:',challenge,flush=True);return input().strip()==challenge
 def establish_isolation(self,stage):
  if stage not in STAGES:raise PermissionError('bad stage')
  raise RuntimeError('real stage-specific isolation and runtime whitelist not integrated')
 def execute(self,stage):raise RuntimeError('real stage workloads not yet integrated')
if __name__=='__main__':
 if len(sys.argv)!=2 or sys.argv[1] not in STAGES:raise SystemExit('usage: entry.py preflight|train|endpoint|evaluate')
 try:run_entry(sys.argv[1],RealContext())
 except Exception as e:print(type(e).__name__+': '+str(e),file=sys.stderr);raise SystemExit(2)
