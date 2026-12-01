"""Synthetic tensor checkpoint tests; no model forward or optimizer updates."""
import os,sys,json,tempfile,time
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import torch
import checkpoint
start=time.process_time();rid='EXP-035-INTEGRATION-002';p=checkpoint.output_path(rid,'cpu-fixture-checkpoint.pt');r=checkpoint.atomic_save(rid,'cpu-fixture-checkpoint.pt',{'synthetic':True,'value':torch.tensor([1,2,3])});ok=torch.equal(torch.load(p,map_location='cpu',weights_only=True)['value'],torch.tensor([1,2,3]));assert ok
try:checkpoint.atomic_save(rid,'cpu-fixture-checkpoint.pt',{});raise AssertionError('overwrite accepted')
except FileExistsError:pass
try:checkpoint.output_path(rid,'../../EXP-033/evil.pt');raise AssertionError('escape accepted')
except ValueError:pass
p.unlink();out={'synthetic':True,'disk_reload_exact':ok,'exclusive_create':True,'path_traversal_rejected':True,'restore_model_optimizer_scaler_rng':'PENDING_actual_object_test','cpu_seconds_after_imports':time.process_time()-start};q=Path(__file__).resolve().parents[1]/'EXP-035/runs'/rid/'checkpoint_cpu_test.json';q.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
