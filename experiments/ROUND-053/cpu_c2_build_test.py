"""Synthetic C2 score path exercises actual slicing on B1, without forward."""
import sys,json,time,resource
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments/ROUND-053'),str(R/'experiments/ROUND-037'),str(R/'vendor/UniSparse')]
import torch
from compact import ActivityCounts,order_from_scores,compact,verify
from model_loader import load
start=resource.getrusage(resource.RUSAGE_SELF);t=time.monotonic();torch.set_num_threads(2);parent,identity=load('B1');s=ActivityCounts();x=torch.zeros((4,1,256,1,1));x[:,:,16:]=1;s.add(x);deleted=order_from_scores(s.scores());assert deleted==list(range(16));m,keep,indices=compact(parent,deleted);audit=verify(parent,m,keep,indices);assert audit['passed'] and audit['parameter_count']==18754372
end=resource.getrusage(resource.RUSAGE_SELF);out={'synthetic_activity_only':True,'deleted':deleted,'slice_audit':audit,'not_a_real_C2_candidate':True,'real_model_forward':0,'cpu_seconds':end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime,'wall_seconds':time.monotonic()-t}
p=R/'experiments/EXP-036/cpu_c2_build_test.json'
with p.open('x') as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out))
