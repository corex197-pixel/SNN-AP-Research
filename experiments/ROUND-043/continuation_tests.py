import sys,json,time,resource
from pathlib import Path
import numpy as np,torch
from aggregate import aggregate
from sop_reference import count
from cpu_reference import conv_count_enumerated
start=time.process_time();rows=[]
def check(name,fn):
 try:rows.append({'name':name,'ok':True,'details':fn()})
 except Exception as ex:rows.append({'name':name,'ok':False,'error':repr(ex)})
def sop():
 rng=np.random.default_rng(41);seen=[]
 for stride,padding,dilation,groups in [(1,0,1,1),(2,1,1,1),(1,2,2,1),(1,1,1,2)]:
  x=(rng.random((2,3,4,5,5))>.5).astype('float32');w=(rng.random((4,4//groups,3,3))>.5).astype('float32');r=count(torch.from_numpy(x),torch.from_numpy(w),stride,padding,dilation,groups);expected=conv_count_enumerated(x.reshape(6,4,5,5),w,stride,padding,dilation,groups);assert r['total']==expected;seen.append({'geometry':[stride,padding,dilation,groups],'count':r['total']})
  bad=torch.from_numpy(x.copy());bad[0,0,0,0,0]=.5
  try:count(bad,torch.from_numpy(w),stride,padding,dilation,groups);raise AssertionError('accepted fractional spike')
  except ValueError:pass
 return seen
def batches():
 rows=[{'sample_id':i,'ce':i+1,'correct':int(i<3)} for i in range(5)];a=aggregate(rows,list(range(5)),[3,2],{'x':30},[3,2]);assert a['accuracy']==.6 and a['SOP_sample_weighted']==6
 try:aggregate(rows,list(range(5)),[2,3],{'x':30},[3,2]);raise AssertionError('batch order accepted')
 except ValueError:pass
 return a
check('integer_sop_fanout',sop);check('exact_batch_sequence',batches)
p=Path(__file__).resolve().parents[1]/'EXP-035/runs/EXP-035-INTEGRATION-005/continuation-001/primitive_tests.json';out={'tests':rows,'cpu_seconds_after_import':time.process_time()-start,'gpu_calls':0,'real_model_forward':0,'optimizer_updates':0};p.open('x').write(json.dumps(out,indent=2)+'\n');print(json.dumps(out));sys.exit(0 if all(x['ok'] for x in rows) else 1)
