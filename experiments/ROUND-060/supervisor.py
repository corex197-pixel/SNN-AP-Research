"""ROUND060 supervisor identity adapter. Execution intentionally fail-closed while incomplete."""
import json,hashlib,sys,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2];I=R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-002';BASE=R/'experiments/EXP-036';HISTORY=BASE/'runs/EXP-036-OBJECTS-001';PARENT=BASE/'runs/EXP-036-DIAG-PREP-001';SOURCE=I/'source_manifest_continuation.json';CONTRACT=I/'object_contract.json';EXPECTED_CONTRACT='412b2399e3dd748e4e4f90ccdbf04b61fdd2dc74faf4e8be061968520eb5603b';OLD_CONTRACT='1694f9ee22594feaf5fb6b5d41df313fb530cdee3d35ee8ddf915ffd6411a73d'
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def identities():
 c=read(CONTRACT)
 if sha(CONTRACT)!=EXPECTED_CONTRACT or c.get('old_contract_sha256')!=OLD_CONTRACT or sha(BASE/'runs/EXP-036-INTEGRATION-001/object_contract.json')!=OLD_CONTRACT:raise PermissionError('contract identity mismatch')
 for item in read(SOURCE)['sources']:
  path=(R/item['path']).resolve()
  if R not in path.parents or sha(path)!=item['sha256']:raise PermissionError('source identity mismatch '+item['path'])
 for g,path in [('C1',BASE/'models/C1.pth'),('C2',HISTORY/'C2.pth'),('B1',Path(read(BASE/'fixed_parent_models.json')['models']['B1']['path']))]:
  if sha(path)!=c[g+'_sha256']:raise PermissionError('fixed model mismatch '+g)
 audit=read(PARENT/'cpu_static_audit.json')
 for rel,item in audit['raw_files'].items():
  if sha(R/rel)!=item['sha256']:raise PermissionError('historical failure evidence mismatch '+rel)
 return {'contract_sha256':sha(CONTRACT),'source_sha256':sha(SOURCE),'C1_sha256':c['C1_sha256'],'C2_sha256':c['C2_sha256'],'B1_sha256':c['B1_sha256'],'prior_failed_ledger_sha256':sha(BASE/'runs/EXP-036-INTEGRATION-001/objects_live_ledger.json')}
def run(*args,**kwargs):
 raise RuntimeError('ROUND060_INCOMPLETE: object supervisor, candidate lock and independent screen evidence chain are not integrated')
if __name__=='__main__':
 print('ROUND060_INCOMPLETE: object supervisor, candidate lock and independent screen evidence chain are not integrated',file=sys.stderr);raise SystemExit(2)
