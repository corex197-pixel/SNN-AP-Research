"""Invoke the actual object workload with synthetic model and controlled CPU substitutes."""
import json,tempfile,torch,importlib.util
from pathlib import Path
from unittest.mock import patch
R=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('round061_worker_fixture',R/'experiments/ROUND-060/worker.py');worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker);m=worker.workload
plan=json.loads((R/'experiments/EXP-036/data_id_plan.json').read_text());hist=json.loads((R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001/candidate_models.json').read_text());c1=json.loads((R/'experiments/EXP-036/C1_manifest.json').read_text());D1=c1['deleted_sorted'];D2=hist['C2_deleted'];FULL_IDS=json.loads((R/'experiments/EXP-004/splits/indices.json').read_text())['train']
class Handle:
 def __init__(self,items,f):self.items=items;self.f=f
 def remove(self):self.items.remove(self.f)
class Layer:
 def __init__(self,weight=None):
  self.hooks=[];self.weight=weight;self.threshold=torch.tensor(0.);self.bias=None;self.kernel_size=(1,1);self.stride=(1,1);self.padding=(0,0);self.dilation=(1,1);self.groups=1;self.padding_mode='zeros'
 def register_forward_hook(self,f):self.hooks.append(f);return Handle(self.hooks,f)
 def fire(self,inp,out):
  for f in list(self.hooks):f(self,(inp,),out)
class Neuron:
 def __init__(self):self.activation=type('Activation',(),dict(tau=2.,decay_input=True,v_threshold=1.,v_reset=0.,step_mode='m',backend='synthetic'))()
class Model:
 def __init__(self,deleted=None):
  self.deleted=deleted;self.training=False;self.T=4;keep=torch.tensor([i for i in range(256) if deleted is None or i not in set(deleted)]);inds=(keep[:,None]*64+torch.arange(64)).reshape(-1);self.conv4=Layer();w5=torch.ones(256,1,1,1);w1=torch.ones(1,16384,1,1);self.conv5=Layer(w5.index_select(0,keep));self.fc1=Layer(w1.index_select(1,inds));self.neuron=Neuron()
 def cuda(self):return self
 def eval(self):return self
 def parameters(self):return iter([self.conv5.weight,self.fc1.weight])
 def named_modules(self):return iter([('activation5',self.neuron)])
 def get_submodule(self,n):return {'activation5':self.neuron,'conv5':self.conv5,'fc1':self.fc1}[n]
parent=Model();a=Model(D1);b=Model(D2);audit={'passed':True,'mismatches':[],'tensors_checked':68,'parameter_count':18754372,'refs':{'synthetic':True}}
def fake_output(model,x,deleted=None):
 n=len(x);up=torch.zeros(4,n,1,1,1);model.conv4.fire(up,up)
 if model.deleted is not None:
  v=torch.ones(4,n,1,1,1);q=torch.nn.functional.conv2d(v.flatten(0,1),model.conv5.weight).view(4,n,240,1,1);model.conv5.fire(v,q)
  z=torch.ones(4,n,15360,1,1);o=torch.nn.functional.conv2d(z.flatten(0,1),model.fc1.weight).view(4,n,1,1,1);model.fc1.fire(z,o)
 return torch.zeros(4,n,10),torch.zeros(4,n,256 if model.deleted is None else 240,1,1),torch.zeros(4,n,2,1,1)
class Data:
 def __init__(self):self.ds=type('DS',(),{'ids':FULL_IDS})()
 def __len__(self):return len(self.ds.ids)
class Loader:
 def __init__(self,subset,batch_size,**kwargs):self.indices=subset.indices;self.batch_size=batch_size
 def __iter__(self):
  ids=FULL_IDS
  for i in range(0,len(self.indices),self.batch_size):
   v=[ids[q] for q in self.indices[i:i+self.batch_size]];yield torch.zeros(len(v),1),torch.zeros(len(v)),torch.tensor(v)
def fake_sop(model,batches,guard,out):return {'batches':[{'size':len(ids),'ids':ids.tolist(),'layers':{'synthetic':{'actual':0.,'reference':0.}}} for _,_,ids in batches],'layers':['synthetic']}
def fake_sha(p):return m.C2_SHA if Path(p)==m.C2 else 'synthetic-sha'
orig_to=torch.Tensor.to
def tensor_to(self,*args,**kwargs):
 if args and args[0]=='cuda':return self
 return orig_to(self,*args,**kwargs)
with tempfile.TemporaryDirectory(prefix='r061-object-fixture-') as tmp, patch.object(torch.Tensor,'cuda',lambda self,*a,**k:self),patch.object(torch.Tensor,'to',tensor_to),patch.multiple(m,load=lambda g:(parent,{}),load_c1=lambda *args:(a,audit),load_c2=lambda *args:b,verify=lambda *a:audit,output=fake_output,state=lambda model:{'synthetic':torch.tensor(0.)},verify_post_sop=lambda *a:True,reset_proof=lambda *a:{'synthetic':True},sop=fake_sop,sha=fake_sha,DataLoader=Loader,SparseNeuron=Neuron):

 records=[];models={'B0':{'path':'synthetic-B0'},'B1':{'path':'synthetic-B1'},'B2':{'path':'synthetic-B2'},'C1_path':'synthetic-C1','C1_sha256':'synthetic-sha','C1_deleted':D1};result=m.run(Data(),plan,Path(tmp),models,lambda:None,lambda name,actual:records.append({'name':name,'actual':actual}));contract=json.loads((R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-002/object_contract.json').read_text());assert set(x['name'] for x in records)==set(contract['required_checks'])-{'data_isolation_4_workers'} and result['status']=='OBJECT_CALCULATION_COMPLETED_PENDING_SUPERVISION';assert json.loads((Path(tmp)/'C1-batch-01-operators.json').read_text())['operators']['conv5'][0]['equal'];print(json.dumps({'synthetic_model_only':True,'actual_object_workload_called':True,'object_checks_emitted':len(records),'full_512_each':True,'no_gpu':True,'no_real_model_forward':True}))
