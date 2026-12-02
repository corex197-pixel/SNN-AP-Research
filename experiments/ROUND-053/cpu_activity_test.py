"""Synthetic activity hook test, no real model or data forward."""
import sys,json,time,resource
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments/ROUND-053'),str(R/'vendor/UniSparse')]
import torch
from activity import collect_activity
class Fake(torch.nn.Module):
 def __init__(self):super().__init__();self.activation5=torch.nn.Identity();self.register_buffer('marker',torch.tensor(17))
 def forward(self,x):return self.activation5(x)
torch.set_num_threads(2);start=resource.getrusage(resource.RUSAGE_SELF);t=time.monotonic();m=Fake().eval();x=torch.zeros(4,2,256,1,1);x[:,:,3]=1;y=torch.zeros(4,1,256,1,1);y[:,:,3]=1;y[:,:,5]=1
rows=[(x,None,[4,5]),(y,None,[7])];v=collect_activity(m,rows,[4,5,7],'cpu',lambda:None);assert v['scores'][3]==1 and v['scores'][5]==1/3 and v['denominator']==12 and v['batch_sizes']==[2,1]
try:collect_activity(m,rows,[5,4,7],'cpu',lambda:None);raise AssertionError('wrong IDs accepted')
except ValueError as e:assert 'ID order' in str(e)
a=resource.getrusage(resource.RUSAGE_SELF);d={'actual_hook_with_synthetic_model':True,'weighted_activity':True,'bad_id_rejected':True,'synthetic_batch_sizes':[2,1],'denominator':v['denominator'],'real_model_forward':0,'gpu_calls':0,'cpu_seconds':a.ru_utime+a.ru_stime-start.ru_utime-start.ru_stime,'wall_seconds':time.monotonic()-t};p=R/'experiments/EXP-036/cpu_activity_test.json'
with p.open('x') as f:json.dump(d,f,indent=2);f.write('\n')
print(json.dumps(d))
