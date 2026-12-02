"""Bind the history manifest used to load B2 to fixed EXP-036 parents."""
import json,hashlib,sys
from pathlib import Path
R=Path(__file__).resolve().parents[2]
def check(fixed,manifest_path=None):
 path=Path(manifest_path) if manifest_path else R/fixed['parent_manifest_path']
 actual=hashlib.sha256(path.read_bytes()).hexdigest()
 if actual!=fixed['parent_manifest_sha256']:raise PermissionError('historical fixed model manifest mismatch')
 historic=json.loads(path.read_text())
 for name in ('B0','B1','B2'):
  if historic.get(name)!=fixed['models'][name]:raise PermissionError('historical parent identity mismatch '+name)
 sys.path.insert(0,str(R/'experiments/ROUND-037'))
 from model_loader import FILES
 for name in ('B0','B1'):
  path0,hash0=FILES[name]; v=fixed['models'][name]
  if (R/path0).resolve()!=Path(v['path']).resolve() or hash0!=v['sha256']:raise PermissionError('loader parent identity mismatch '+name)
 return historic
