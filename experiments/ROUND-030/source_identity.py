"""Inventory all project scientific source and actual isolated compatibility patch."""
import subprocess,hashlib,json
from pathlib import Path
import output
ROOT=Path(__file__).resolve().parents[2];E=ROOT/'experiments/EXP-032';head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
patterns=['experiments/ROUND-029/optimizer_recovery.py','experiments/ROUND-029/output_guard.py','experiments/ROUND-030','experiments/ROUND-027/common.py','experiments/ROUND-027/recovery_audit.py','experiments/ROUND-027/synthetic_readout.py','experiments/ROUND-019/core.py','experiments/ROUND-022/core.py','experiments/ROUND-014/controlled_data.py','experiments/ROUND-018/math_core.py','vendor/UniSparse','experiments/EXP-016/compatibility_patch.diff']
tracked=subprocess.check_output(['git','ls-files','--']+patterns,cwd=ROOT,text=True).splitlines();paths=[p for p in tracked if p.endswith(('.py','.diff'))];out=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
for name in sorted(paths):
 p=ROOT/name;blob=subprocess.check_output(['git','hash-object',str(p)],cwd=ROOT,text=True).strip();committed=subprocess.check_output(['git','rev-parse',head+':'+name],cwd=ROOT,text=True).strip();assert blob==committed,name;out.append({'path':name,'sha256':sha(p),'git_blob':blob,'tracked':True})
patch=ROOT/'.local/round014-venv/lib/python3.11/site-packages/spikingjelly/activation_based/auto_cuda/base.py';assert patch.is_file();out.append({'path':str(patch),'sha256':sha(patch),'git_blob':subprocess.check_output(['git','hash-object',str(patch)],cwd=ROOT,text=True).strip(),'tracked':False,'note':'isolated environment compatibility patch; not a committed repository file'})
(output.path('source_identity_manifest.json')).write_text(json.dumps({'code_commit':head,'sources':out,'policy':'tracked blobs pinned to code commit; external isolated compatibility patch hash pinned','formal_training_authorized':False},indent=2)+'\n');print('code_commit',head,'source_files',len(out))
