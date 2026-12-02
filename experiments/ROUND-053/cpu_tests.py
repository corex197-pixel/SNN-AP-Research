"""Stage A synthetic and identity tests; no real-model forward."""
import sys,json,time,resource,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments/ROUND-053'),str(R/'vendor/UniSparse')]
import torch
from compact import ActivityCounts,order_from_scores,keep_indices,input_indices
out=R/'experiments/EXP-036';t=time.monotonic();start=resource.getrusage(resource.RUSAGE_SELF);torch.set_num_threads(2);checks={}
x=torch.zeros((4,2,256,2,2));x[:,:,3]=1;x[:,0,5]=1;y=torch.zeros((4,1,256,2,2));y[:,:,3]=1;y[:,:,5]=1
s=ActivityCounts();s.add(x);s.add(y);combined=torch.cat([x,y],dim=1).double().mean((0,1,3,4));checks['weighted_unequal_batches']=bool(torch.equal(s.scores(),combined)) and s.batches==[2,1] and s.denominator==48
checks['stable_tie_by_original_id']=order_from_scores(torch.zeros(256))==list(range(16))
try:s.add(torch.full((4,1,256,1,1),float('nan')));checks['reject_nonfinite']=False
except ValueError:checks['reject_nonfinite']=True
try:s.add(torch.full((4,1,256,1,1),0.5));checks['reject_nonbinary']=False
except ValueError:checks['reject_nonbinary']=True
d=list(range(0,32,2));k=keep_indices(d);ix=input_indices(k);checks['flatten_mapping_exact']=len(ix)==15360 and ix.tolist()==[64*c+j for c in range(256) if c not in d for j in range(64)]
try:keep_indices([0]*16);checks['reject_duplicate_deletion']=False
except ValueError:checks['reject_duplicate_deletion']=True
ck=torch.load(out/'models/C1.pth',map_location='cpu',weights_only=False);man=json.loads((out/'C1_manifest.json').read_text());checks['actual_C1_disk_roundtrip']=ck['group']=='C1' and ck['deleted']==man['deleted_sorted'] and len(ck['retained'])==240 and tuple(ck['state_dict']['conv5.weight'].shape)==(240,256,3,3) and tuple(ck['state_dict']['fc1.weight'].shape)==(1024,15360,1,1) and hashlib.sha256((out/'models/C1.pth').read_bytes()).hexdigest()==man['candidate_sha256']
plan=json.loads((out/'data_id_plan.json').read_text());checks['fixed_ids_disjoint_sorted']=len(plan['D_cal'])==512 and len(plan['D_screen'])==4096 and not set(plan['D_cal'])&set(plan['D_screen']) and plan['D_cal']==sorted(plan['D_cal']) and plan['D_screen']==sorted(plan['D_screen']) and max(plan['D_cal'])<min(plan['D_screen'])
a=resource.getrusage(resource.RUSAGE_SELF);res={'synthetic_only_for_activity':True,'checks':checks,'all_passed':all(checks.values()),'gpu_calls':0,'real_model_forward':0,'image_data_read':False,'cpu_seconds':a.ru_utime+a.ru_stime-start.ru_utime-start.ru_stime,'wall_seconds':time.monotonic()-t}
with (out/'cpu_tests.json').open('x') as f:json.dump(res,f,indent=2);f.write('\n')
print(json.dumps(res));sys.exit(0 if res['all_passed'] else 1)
