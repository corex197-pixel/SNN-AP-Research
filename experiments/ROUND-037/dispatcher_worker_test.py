"""Synthetic admission -> actual entry -> real Landlock -> actual train DataLoader."""
import os,sys,json,copy,importlib.util
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['TMPDIR']='/tmp/exp035-round037-worker'
from entry import run_entry,REQUIRED
from data_policy import isolate_training
spec=importlib.util.spec_from_file_location('round037_worker_probe',Path(__file__).with_name('worker_probe.py'));worker_probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker_probe)
class Fixture:
 def __init__(self):
  self.policy=None;self.s={'lock':{'stage':'train','required':sorted(REQUIRED['train']),'checks':{k:{'status':'PASSED','exit_code':0,'evidence_sha256':'synthetic-only'} for k in REQUIRED['train']}},'fixed_models':True,'config':True,'source':True,'remote':True,'budget':True,'isolation':True,'endpoints':True}
 def snapshot(self,stage):return copy.deepcopy(self.s)
 def human_authorization(self,stage,s):return True
 def establish_isolation(self,stage):self.policy=isolate_training()
 def execute(self,stage):return worker_probe.main(existing_policy=self.policy)
if __name__=='__main__':
 x=run_entry('train',Fixture());x['scope']='actual dispatcher and policy, synthetic evidence/human context, real train DataLoader; production context remains incomplete';print(json.dumps(x),flush=True)
