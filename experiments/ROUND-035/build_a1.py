"""Build U0 50% effective-L1 compact checkpoint on CPU; no model forward."""
import os,sys,json,hashlib,time,importlib.util,resource
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import torch,numpy as np
ROOT=Path(__file__).resolve().parents[2];E=ROOT/'experiments/EXP-035';sys.path[:0]=[str(ROOT/'vendor/UniSparse'),str(ROOT/'experiments/ROUND-014')]
from models.cifarnet import cifarnet
spec=importlib.util.spec_from_file_location('exp035compact',ROOT/'experiments/ROUND-022/core.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
T=time.monotonic();CPU=time.process_time();torch.set_num_threads(2)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(n,x):(E/n).write_text(json.dumps(x,indent=2)+'\n')
a=json.loads((ROOT/'experiments/EXP-018/checkpoint_manifest.json').read_text());b=json.loads((ROOT/'experiments/EXP-027/fixed_model_manifest.json').read_text())['models'];items={g:next(x for x in a if x['group']==g and x['path'].endswith('epoch-300.pth')) for g in ['U0','U2']};items['B1']=b['50-R1'];expected={'U0':'be8d16ba6580ee069fae964686c6989fd737fcbdb369da238c12e68deb6a013f','U2':'19b1312cbaae49ad95a7d001270c4357d7ea23b2584d19698b0084b3da4b094f','B1':'21ad97345e5e738417dd4d0d43439e4cf437c8d171fc4a7acdeec5f827200c3c'}
for g,x in items.items():assert x['sha256']==expected[g] and sha(Path(x['path']))==expected[g]
dump('fixed_parent_manifest.json',{g:{'path':x['path'],'sha256':sha(Path(x['path'])),'matched_history':True} for g,x in items.items()})
ck=torch.load(items['U0']['path'],map_location='cpu',weights_only=False);assert ck['group']=='U0' and ck['epoch']==300
model=cifarnet(T=4,base_channels=256,num_classes=10);model.load_state_dict(ck['model']);model.eval()
with torch.no_grad():l1=model.fc1.sparse_weight().detach().abs().sum((1,2,3)).double().numpy()
assert np.isfinite(l1).all() and l1.shape==(2048,);order=np.lexsort((np.arange(2048),l1));deleted=sorted(order[:1024].tolist());compact,keep=core.compact(model,deleted);kept=keep.tolist();assert len(kept)==1024 and sorted(deleted+kept)==list(range(2048))
old=model.state_dict();new=compact.state_dict();checks={}
for k in old:
 if k=='fc1.weight' or k=='fc1.bias':ref=old[k].index_select(0,keep)
 elif k=='fc2.weight':ref=old[k].index_select(1,keep)
 else:ref=old[k]
 checks[k]=bool(torch.equal(ref,new[k]));assert checks[k],k
params=sum(p.numel() for p in compact.parameters());assert params==19839844 and compact.fc1.in_channels==16384 and compact.fc1.out_channels==1024 and compact.fc2.in_channels==1024 and compact.fc2.out_channels==100
out=E/'models';out.mkdir(exist_ok=False);p=out/'A1.pth'
with p.open('xb') as f:torch.save({'group':'A1','parent_sha256':expected['U0'],'deleted':deleted,'retained':kept,'state_dict':new},f)
audit={'candidate':'A1','path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'parent_sha256':expected['U0'],'deleted':deleted,'retained':kept,'score_order':'effective L1 ascending; original neuron id tie ascending','ids_hash_sha256':hashlib.sha256(json.dumps(deleted,separators=(',',':')).encode()).hexdigest(),'gpu_object_admission':'PENDING'};dump('A1_selection_manifest.json',audit)
dump('candidate_structure_audit.json',{'A1':{'parameter_count':params,'fc1_in':16384,'fc1_out':1024,'fc2_in':1024,'fc2_out':100,'state_tensors_checked':len(checks),'all_state_equal_to_expected_slices':all(checks.values()),'activation_next_convs_verified':compact.activation5.next_convs==[compact.fc1] and compact.activation_fc1.next_convs==[compact.fc2],'real_forward_or_gpu_admission':'PENDING'},'B1':{'historical_manifest_verified':True,'object_forward_admission':'PENDING'},'cpu_seconds_after_imports':time.process_time()-CPU,'wall_seconds_after_imports':time.monotonic()-T})
print('A1_CPU_BUILT',audit['sha256'],params,flush=True)
