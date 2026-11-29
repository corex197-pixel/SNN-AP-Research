"""CPU-only integration checks using real output path and remote Git identity."""
import os,sys,json,tempfile,subprocess,copy,resource,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);sys.path.insert(0,str(ROOT/'experiments/ROUND-029'))
import torch,output,remote_identity,optimizer_recovery
assert os.environ.get('CUDA_VISIBLE_DEVICES')=='';torch.set_num_threads(1);start=time.monotonic();before=resource.getrusage(resource.RUSAGE_SELF);tests=[]
def result(name,passed):tests.append({'name':name,'passed':bool(passed)});assert passed,name
for path in ['../EXP-029/out','../EXP-030/out','../EXP-031/out']:
 ok=False
 try:output.path(path)
 except ValueError:ok=True
 result('reject_'+path,ok)
link=output.path('path_test_symlink');link.symlink_to(ROOT/'experiments/EXP-029',target_is_directory=True)
try:
 ok=False
 try:output.path('path_test_symlink/forbidden.json')
 except ValueError:ok=True
 result('reject_historical_symlink',ok)
finally:link.unlink()
p=output.path('path_guard_test.txt');p.write_text('exp032 only\n');result('legitimate_output',p.read_text()=='exp032 only\n')
for kind in ['training','evaluation']:
 r=subprocess.run([sys.executable,'experiments/ROUND-030/formal_entry.py',kind],env={**os.environ,'CUDA_VISIBLE_DEVICES':''},capture_output=True,text=True);result('real_cli_refuses_'+kind,r.returncode!=0 and 'PermissionError' in r.stderr)
head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip();paths=['research/ROUND-030-ADMISSION-CONTRACT.json','experiments/EXP-032/source_identity_manifest.json'];remote=remote_identity.verify(head,paths);result('actual_remote_identity',remote['actual_remote_query'])
try:remote_identity.verify(head,['experiments/EXP-032/candidate_training_admission_lock.json']);missing=False
except Exception:missing=True
result('missing_lock_denies',missing)
output.path('remote_identity_verification.json').write_text(json.dumps({'preflight_real_remote':remote,'missing_candidate_lock_denied':missing,'final_four_artifact_check':'PENDING result commit; no candidate lock before GPU and independent validation'},indent=2)+'\n')
end=resource.getrusage(resource.RUSAGE_SELF);output.path('formal_entry_guard_tests.json').write_text(json.dumps({'tests':tests,'actual_remote_query':True,'default_authorization':'DENY','cpu_self_seconds_after_import':end.ru_utime-before.ru_utime+end.ru_stime-before.ru_stime,'wall_seconds':time.monotonic()-start},indent=2)+'\n');print('CPU_INTEGRATION_PASSED',len(tests),flush=True)
