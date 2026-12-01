"""Three-group train stage integration candidate; not enabled by production entry."""
import json,time,os,random
from pathlib import Path
import torch,numpy as np
from models.submodules.layers import SparseConv2d,SparseBN
from model_loader import load,sha,FILES,ROOT
from isolated_data import TrainDataset
from training import fit_group
from checkpoint import atomic_save,output_path
from runtime import model_runtime,utc_now,shared_gpu_snapshot

def run(run_id,guard,config_sha,code_sha,train):
 # Caller must establish stage-specific admission, TTY approval and Landlock first.
 if torch.cuda.device_count()!=1:raise RuntimeError('exactly one authorized GPU required')
 before={g:sha(ROOT/FILES[g][0]) for g in FILES};reports={};calls={'manual':0};old_conv=SparseConv2d.penalize;old_bn=SparseBN.penalize
 def forbidden(*a,**k):calls['manual']+=1;raise RuntimeError('manual sparse update prohibited')
 SparseConv2d.penalize=forbidden;SparseBN.penalize=forbidden
 try:
  for group,parent in [('A2','A1'),('B2','B1'),('B3','B1')]:
   guard();torch.manual_seed(12450);np.random.seed(12450);random.seed(12450);m,ident=load(parent);m.cuda();actual_runtime=model_runtime(m);records=[]
   def save(c):
    assert calls['manual']==0;c['model']=c.pop('state_dict');c.update(parent_sha256=ident['sha256'],config_sha256=config_sha,code_sha=code_sha);r=atomic_save(run_id,group+'/epoch-%03d-recovery.pth'%c['epoch'],c);records.append(r)
   group_start={'utc':utc_now(),'device_load':shared_gpu_snapshot()};result=fit_group(m,train,group,save,guard);group_end={'utc':utc_now(),'device_load':shared_gpu_snapshot()};guard()
   if calls['manual']!=0 or len(result['epochs'])!=5 or len(records)!=5:raise RuntimeError('incomplete group or forbidden update')
   inference=atomic_save(run_id,group+'/epoch-005-inference.pth',{'group':group,'epoch':5,'model':{n:v.detach().cpu() for n,v in m.state_dict().items()},'parent_sha256':ident['sha256'],'config_sha256':config_sha,'code_sha':code_sha})
   reports[group]={'result':result,'recovery':records,'inference':inference,'parent':ident,'model_runtime':actual_runtime,'group_start':group_start,'group_end':group_end};del m;torch.cuda.empty_cache()
  after={g:sha(ROOT/FILES[g][0]) for g in FILES}
  if before!=after:raise RuntimeError('fixed parent changed')
  p=output_path(run_id,'training_manifest.json');p.parent.mkdir(parents=True,exist_ok=True)
  with p.open('x') as f:json.dump({'groups':reports,'manual_calls':calls['manual'],'parent_sha_before':before,'parent_sha_after':after},f,indent=2)
  return reports
 finally:SparseConv2d.penalize=old_conv;SparseBN.penalize=old_bn
