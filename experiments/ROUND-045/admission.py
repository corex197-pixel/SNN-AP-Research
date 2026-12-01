"""Fail-closed fixed evidence / source / independent-review verification."""
import json,hashlib,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-006';RUN=ROOT/'experiments/EXP-035/runs/EXP-035-PREFLIGHT-002';CONFIG=ROOT/'experiments/EXP-035/config.json';MANIFEST=BASE/'training_source_manifest_v9.json';CPU=BASE/'training_entry_cpu_tests_v9.json';REVIEW=BASE/'independent_training_review.json';BRANCH='research/round-045-formal-training-entry';CANDIDATE='9170eb99829aeed0f43aad9d1563144c3cb104d426cc051d4ea14e324ff5e522';ARCHIVE_COMMIT='71f1c8dbe329b9544785865c43016b5be3176851'
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def verify_identity():
 lock=RUN/'candidate_training_admission_lock.json';audit=BASE/'audit_results.json';manifest=BASE/'raw_file_manifest.json'
 if sha(lock)!=CANDIDATE:raise PermissionError('candidate identity mismatch')
 x=json.loads(lock.read_text());a=json.loads(audit.read_text());m=json.loads(manifest.read_text())
 if a['errors'] or x['valid_training_admission'] is not False or x['formal_training_authorized'] is not False or x['independent_review']!='PENDING' or x['remote_sync']!='PENDING':raise PermissionError('historical preflight evidence invalid')
 for path,v in m['files'].items():
  p=(ROOT/path).resolve()
  if ROOT not in p.parents or sha(p)!=v['sha256']:raise PermissionError('preflight evidence mismatch '+path)
 for v in m['temporary_checkpoints']:
  if sha(Path(v['path']))!=v['sha256']:raise PermissionError('preflight recovery checkpoint mismatch')
 for v in json.loads(MANIFEST.read_text())['sources']:
  p=(ROOT/v['path']).resolve()
  if ROOT not in p.parents or sha(p)!=v['sha256']:raise PermissionError('training source mismatch '+v['path'])
 sys_path=str(ROOT/'experiments/ROUND-037');import sys
 if sys_path not in sys.path:sys.path.insert(0,sys_path)
 from model_loader import FILES
 for group,(path,digest) in FILES.items():
  if sha(ROOT/path)!=digest:raise PermissionError('fixed model mismatch '+group)
 if sha(ROOT/'experiments/EXP-035/data/train.npz')!=x['training_data_sha256'] or sha(CONFIG)!=x['identities']['config_sha256']:raise PermissionError('fixed data/config mismatch')
 return {'source_sha256':sha(MANIFEST),'config_sha256':sha(CONFIG),'candidate_sha256':sha(lock),'audit_sha256':sha(audit),'archive_manifest_sha256':sha(manifest)}
def verify_review(commit,ident):
 if not re.fullmatch('[0-9a-f]{40}',commit):raise PermissionError('review commit invalid')
 if not REVIEW.is_file():raise PermissionError('independent training review is missing')
 d=json.loads(REVIEW.read_text());expected={'status':'INDEPENDENT_REVIEW_PASSED','scope':'EXP-035 A2 B2 B3 training entry','training_source_sha256':ident['source_sha256'],'config_sha256':ident['config_sha256'],'candidate_sha256':ident['candidate_sha256'],'audit_sha256':ident['audit_sha256'],'archive_manifest_sha256':ident['archive_manifest_sha256']}
 if any(d.get(k)!=v for k,v in expected.items()) or not d.get('reviewer_statement') or not d.get('review_date_utc'):raise PermissionError('independent review identity or content mismatch')
 if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=commit:raise PermissionError('local review commit mismatch')
 ref='refs/heads/'+BRANCH
 if subprocess.check_output(['git','ls-remote','--exit-code','origin',ref],cwd=ROOT,text=True,timeout=30).split()!=[commit,ref]:raise PermissionError('remote review commit mismatch')
 archive=ARCHIVE_COMMIT
 if subprocess.run(['git','merge-base','--is-ancestor',archive,commit],cwd=ROOT,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode:raise PermissionError('audited preflight archive is not an ancestor of the reviewed commit')
 raw=json.loads((BASE/'raw_file_manifest.json').read_text())['files']
 for name,v in raw.items():
  content=subprocess.check_output(['git','show',commit+':'+name],cwd=ROOT,timeout=20)
  if hashlib.sha256(content).hexdigest()!=v['sha256']:raise PermissionError('archived remote evidence mismatch '+name)
 for p in [REVIEW,MANIFEST,CPU,CONFIG,RUN/'candidate_training_admission_lock.json',BASE/'audit_results.json',BASE/'raw_file_manifest.json']:
  if subprocess.check_output(['git','show',commit+':'+str(p.relative_to(ROOT))],cwd=ROOT)!=p.read_bytes():raise PermissionError('reviewed remote content mismatch '+str(p))
 return {'review_sha256':sha(REVIEW),'review_statement':d['reviewer_statement']}
