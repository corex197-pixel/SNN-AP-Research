"""Read-only validation of archived diagnosis and historical ledgers."""
import json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
 return h.hexdigest()
def verify(contract):
 for pkey,hkey in [('parent_contract','parent_contract_sha256'),('failed_preflight_ledger','failed_preflight_ledger_sha256'),('diagnostic_ledger','diagnostic_ledger_sha256'),('diagnostic_raw_manifest','diagnostic_raw_manifest_sha256')]:
  path=(ROOT/contract[pkey]).resolve()
  if ROOT not in path.parents or sha(path)!=contract[hkey]:raise PermissionError('history identity '+pkey)
 manifest=json.loads((ROOT/contract['diagnostic_raw_manifest']).read_text())
 for name,e in manifest['files'].items():
  path=(ROOT/name).resolve()
  if ROOT not in path.parents or sha(path)!=e['sha256']:raise PermissionError('diagnostic evidence identity '+name)
 run=ROOT/'experiments/EXP-035/runs/EXP-035-BATCH-DIAG-001';d0=json.loads((run/'D0.json').read_text());status=json.loads((run/'status.json').read_text());ledger=json.loads((ROOT/contract['diagnostic_ledger']).read_text());fail=json.loads((ROOT/contract['failed_preflight_ledger']).read_text())
 if status.get('execution_status')!='COMPLETED' or ledger.get('exit_code')!=0 or ledger.get('timeout') is not None or fail.get('exit_code')!=1:raise PermissionError('historical result status')
 if d0['threshold_1e-5'] is not False or d0['mean_comparison']['normalized']<=contract['historical_tail_normalized_error_tolerance']:raise PermissionError('historical failure not disclosed')
 return {'source':'EXP-035-BATCH-DIAG-001','diagnostic_manifest_sha256':contract['diagnostic_raw_manifest_sha256'],'original_numeric_gate':'FAILED','normalized_error':d0['mean_comparison']['normalized'],'historical_tolerance':contract['historical_tail_normalized_error_tolerance'],'contract_identity_verified':True}
