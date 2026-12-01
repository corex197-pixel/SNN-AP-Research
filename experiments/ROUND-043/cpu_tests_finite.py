"""CPU-only synthetic tests; production integration remains pending."""
import json,time,sys
from pathlib import Path
import torch
from finite_guard import require_finite
start=time.process_time();finite=require_finite({'parent_time':torch.ones(4,2,10),'compact_time':torch.zeros(4,2,10),'parent_spikes':torch.ones(4,2,3),'compact_spikes':torch.zeros(4,2,3)})
rejected=[]
for value in [float('nan'),float('inf'),-float('inf')]:
 try:require_finite({'parent_time':torch.tensor([value])})
 except FloatingPointError:rejected.append(str(value))
assert len(rejected)==3
result={'mode':'SYNTHETIC_ONLY','finite_tensors':finite,'nonfinite_rejected':rejected,'real_structure_integration':'PENDING','gpu_calls':0,'real_model_forwards':0,'optimizer_updates':0,'cpu_seconds_after_import':time.process_time()-start};p=Path(__file__).resolve().parents[1]/'EXP-035/runs/EXP-035-INTEGRATION-005/cpu_finite_tests.json';p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
