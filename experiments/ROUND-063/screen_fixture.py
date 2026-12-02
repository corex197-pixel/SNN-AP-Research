"""Actual screen group loop with CPU-only synthetic model/data and mocked evaluation."""
import os,sys,json,tempfile,importlib.util
from pathlib import Path
from unittest.mock import patch
import torch
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments'/x) for x in ['ROUND-054','ROUND-053','ROUND-047','ROUND-043','ROUND-040','ROUND-037','ROUND-036','ROUND-035','ROUND-014']]+[str(R/'vendor/UniSparse')];spec=importlib.util.spec_from_file_location('r063_screen_fixture_backend',R/'experiments/ROUND-063/screen_backend.py');backend=importlib.util.module_from_spec(spec);spec.loader.exec_module(backend);w=backend.screen
ids=list(range(4096));plan={'D_screen':ids};objects={g:{'path':g} for g in ['B0','B1','B2']};objects.update(C1_path='C1',C2_path='C2',C1_sha256='C1',C2_sha256='C2',C1_deleted=list(range(16)),C2_deleted=list(range(16)),fixed_models={})
class Model:
 def __init__(self,g):self.g=g
 def cuda(self):return self
 def eval(self):return self
 def parameters(self):return iter([torch.zeros(1,dtype=torch.float32)])
 def state_dict(self):return {}
 def named_modules(self):return []
class Dataset:
 ds=type('DS',(),{'ids':list(range(45000))})()
 def __len__(self):return 45000
def fake_eval(model,loader,expected,guard):
 if MODE=='failure' and model.g=='C2':raise RuntimeError('synthetic injected failure')
 rows=[{'sample_id':i,'label':i%10,'prediction':i%10,'correct':1,'ce':.1} for i in expected]
 if MODE=='labels' and model.g=='C1':rows[0]['label']=9 if rows[0]['label']!=9 else 8
 if MODE=='order' and model.g=='C1':rows[0]['sample_id'],rows[1]['sample_id']=rows[1]['sample_id'],rows[0]['sample_id']
 return rows,{'samples':4096,'correct_count':4096,'accuracy':1.,'CE':.1,'FR_global':.1,'layer_FR':{},'layer_sops':{},'parameter_count':18754372,'effective_nonzero':1,'weight_total':2,'effective_nonzero_scope':'synthetic','SOP_sample_weighted':99. if model.g in ('C1','C2') else 100.,'SOP_author':99. if model.g in ('C1','C2') else 100.}
def patches():
 return patch.multiple(w,positions=lambda *args:list(range(4096)),DataLoader=lambda *a,**k:None,load=lambda g:(Model(g),{'synthetic':True}),load_group=lambda g,*a:(Model(g),{'synthetic':True}),load_c1=lambda *a:(Model('C1'),{}),load_c2=lambda *a:Model('C2'),sha=lambda x:str(x),evaluate=fake_eval)
results={}
for MODE in ['positive','failure','labels','order']:
 with tempfile.TemporaryDirectory(prefix='round063-screen-synthetic-') as tmp, patches(), patch.object(torch.cuda,'reset_peak_memory_stats',lambda:None),patch.object(torch.cuda,'max_memory_allocated',lambda:0),patch.object(torch.cuda,'max_memory_reserved',lambda:0),patch.object(torch.cuda,'empty_cache',lambda:None):
  try:result=backend.run(Dataset(),plan,Path(tmp),objects,lambda:None);assert MODE=='positive'
  except (RuntimeError,ValueError):
   if MODE=='positive':raise
  root=Path(tmp);complete=[g for g in ['B0','B1','B2','C1','C2'] if (root/('group-'+g)/'COMPLETE.json').exists()];has_gates=(root/'screen_gates.json').exists();has_summary=(root/'screen_summary.json').exists()
  if MODE=='positive':assert complete==['B0','B1','B2','C1','C2'] and has_gates and has_summary and (root/'screen_comparisons.json').exists()
  else:assert not has_gates and not has_summary and complete==(['B0','B1','B2','C1'] if MODE=='failure' else ['B0','B1','B2'])
  results[MODE]={'completed_groups':complete,'gates_created':has_gates,'synthetic_only':True}
print(json.dumps(results))
