"""Actual training gate. No formal action absent terminal-based human confirmation."""
import os,sys,json,hashlib,subprocess
from pathlib import Path
from io_utils import BASE,dump
ROOT=BASE.parents[1];BRANCH='research/round-031-pdtkd-formal-training'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def authorize():
 if not sys.stdin.isatty():raise PermissionError('formal training requires an interactive human approval')
 manifest=json.loads((BASE/'source_identity_manifest.json').read_text());commit=os.environ.get('ROUND031_REVIEW_COMMIT','');cfg=sha(BASE/'config.json');identity=sha(BASE/'source_identity_manifest.json');smoke=json.loads((BASE/'actual_training_entry_tests.json').read_text())
 if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit):raise PermissionError('reviewed full commit SHA required')
 if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=commit:raise PermissionError('local HEAD differs from reviewed commit')
 if smoke.get('status')!='PASSED':raise PermissionError('five-group integration test not passed')
 if (BASE/'training_authorization_record.json').exists() or (BASE/'training_status.json').exists():raise PermissionError('no automatic retry or resume allowed')
 if os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-') is False:raise PermissionError('single GPU UUID required')
 wall=float(os.environ.get('ROUND031_REMAIN_WALL','0'));cpu=float(os.environ.get('ROUND031_REMAIN_CPU','0'))
 if not (0<wall<=1800 and 0<cpu<=5400):raise PermissionError('budget invalid')
 ref='refs/heads/'+BRANCH;remote=subprocess.check_output(['git','ls-remote','--exit-code','origin',ref],text=True,timeout=30).split()
 if len(remote)!=2 or remote[0]!=commit or remote[1]!=ref:raise PermissionError('remote reviewed commit mismatch')
 for item in manifest['sources']:
  p=ROOT/item['path']
  if not p.is_file() or sha(p)!=item['sha256']:raise PermissionError('source mismatch '+item['path'])
 for name in ['experiments/EXP-033/source_identity_manifest.json','experiments/EXP-033/config.json','experiments/EXP-033/protocol_inheritance_audit.json','experiments/EXP-033/actual_training_entry_tests.json']:
  remote_data=subprocess.check_output(['git','show',commit+':'+name]);local=(ROOT/name).read_bytes()
  if remote_data!=local:raise PermissionError('remote object differs '+name)
 for name,expected in [('experiments/EXP-026/models/B0.pth','cd6e151efe68ee77ef57ce474d0e83737321f271d4bace1ef8809013a66ae60d'),('experiments/EXP-026/models/75-R1.pth','95073e1c9b3731a792fc72d596b3fa1c96b86989b328241b00bb663020c80958'),('experiments/EXP-032/candidate_training_admission_lock.json','c6d0c0cf04e96c48690db82d63f76f6d2fb8edef45c01f9abd5c546c65580a01'),('research/ROUND-030-ADMISSION-CONTRACT.json','ece2e18d7a553a35d7bf60576e8954bed3e0c2897b5c245ceb7042b3f0bd0290'),('experiments/EXP-032/source_identity_manifest.json','fda79e44e4bf2ce1b3ecb26d305af003045037240660d6146c811976e99ed8dd'),('experiments/EXP-032/evidence_index.json','797d11e62941f3baed509167e0358ccb06250b23ba190ee819e34cc0b072d566'),('experiments/EXP-032/independent_contract_verification.json','562bc1edaf802c2bad6c9d650f74782e53607fcb612eb445d80dc2e957312424'),('experiments/EXP-004/splits/indices.json','69dccfe992236766aea575a0a66495802ca889ca329d61f51e8de3c1ab7f3165')]:
  if sha(ROOT/name)!=expected:raise PermissionError('fixed identity mismatch '+name)
 challenge='APPROVE EXP-033 '+commit+' '+identity+' '+cfg
 print('Reviewed commit:',commit,'\nSource manifest SHA256:',identity,'\nConfig SHA256:',cfg,'\nGPU UUID:',os.environ['CUDA_VISIBLE_DEVICES'],'\nRemaining GPU seconds:',wall,'CPU seconds:',cpu,flush=True)
 print('Type exactly '+challenge+' to authorize training and endpoint only:',flush=True)
 if input().strip()!=challenge:raise PermissionError('human confirmation mismatch')
 dump('training_authorization_record.json',{'source':'interactive terminal human approval','scope':'EXP-033 five-group training and endpoint; no validation','reviewed_commit':commit,'source_manifest_sha256':identity,'config_sha256':cfg,'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES'],'remaining_gpu_seconds':wall,'remaining_cpu_seconds':cpu,'approved_challenge':challenge})
