"""Authorized CPU construction of C1; writes no historical files."""
import os,sys,json,hashlib,resource,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments/ROUND-053'),str(R/'experiments/ROUND-037'),str(R/'vendor/UniSparse')]
import torch
from model_loader import load,sha
from compact import effective_l1,order_from_scores,compact,verify
from spikingjelly.activation_based import functional
out=R/'experiments/EXP-036';t=time.monotonic();s=resource.getrusage(resource.RUSAGE_SELF);torch.set_num_threads(2)
parent,identity=load('B1');before={k:v.detach().clone() for k,v in parent.state_dict().items()};scores=effective_l1(parent);deleted=sorted(order_from_scores(scores));candidate,keep,inputs=compact(parent,deleted);audit=verify(parent,candidate,keep,inputs)
if not audit['passed'] or any(not torch.equal(v,parent.state_dict()[k]) for k,v in before.items()):raise RuntimeError('slice or source protection failure')
path=out/'models/C1.pth'
if path.exists():raise FileExistsError(path)
torch.save({'group':'C1','parent_sha256':identity['sha256'],'deleted':deleted,'retained':keep.tolist(),'fc1_input_indices':inputs.tolist(),'state_dict':candidate.state_dict()},path)
end=resource.getrusage(resource.RUSAGE_SELF);sel={'group':'C1','parent':identity,'score_formula':'sum abs effective weight across input and spatial dimensions','scores':scores.tolist(),'selection_order':order_from_scores(scores),'deleted_sorted':deleted,'retained_sorted':keep.tolist(),'fc1_inputs_sha256':hashlib.sha256(json.dumps(inputs.tolist(),separators=(',',':')).encode()).hexdigest(),'candidate_path':str(path.relative_to(R)),'candidate_sha256':sha(path),'candidate_bytes':path.stat().st_size,'parameter_count':audit['parameter_count'],'parent_sha256_after':sha(R/identity['path']) if not Path(identity['path']).is_absolute() else sha(identity['path']),'actual_GPU_checks':'PENDING'}
audit.update({'parent_state_unchanged':True,'cpu_seconds':end.ru_utime+end.ru_stime-s.ru_utime-s.ru_stime,'wall_seconds':time.monotonic()-t,'gpu_calls':0,'real_forward':0})
for name,obj in [('C1_manifest.json',sel),('C1_cpu_slice_audit.json',audit)]:
 with (out/name).open('x') as f:json.dump(obj,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps({'sha256':sel['candidate_sha256'],'parameter_count':audit['parameter_count'],'deleted':deleted,'audit':audit}))
