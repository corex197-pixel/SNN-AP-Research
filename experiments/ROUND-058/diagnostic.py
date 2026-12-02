"""Frozen EXP-036 failed batch: called only inside separately authorized worker."""
import json,hashlib,torch,numpy as np,platform,importlib.metadata
from pathlib import Path
from torch.utils.data import DataLoader,Subset
from spikingjelly.activation_based import functional
from data_map import positions
from model_loader import load
from candidate_loader import load_c1
from models.submodules.layers import SparseNeuron
CONTRACT=json.loads((Path(__file__).resolve().parents[2]/'experiments/EXP-036/runs/EXP-036-DIAG-PREP-001/diagnostic_contract.json').read_text())

def write(p,x):
 with Path(p).open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def compare(a,b):
 a=a.detach().cpu();b=b.detach().cpu()
 if a.shape!=b.shape:return {'status':'SHAPE_MISMATCH','left_shape':list(a.shape),'right_shape':list(b.shape)}
 finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all())
 if not finite:return {'status':'NONFINITE','left_finite':bool(torch.isfinite(a).all()),'right_finite':bool(torch.isfinite(b).all())}
 diff=(a-b).abs();maximum=float(diff.max());return {'status':'FINITE','shape':list(a.shape),'max_abs':maximum,'normalized':maximum/max(1.,float(a.abs().max())),'nonzero_count':int((diff!=0).sum())}
def lif_reference(x):
 v=torch.zeros_like(x[0]);h=[];sp=[]
 for t in range(x.shape[0]):
  z=.5*v+.5*x[t];s=(z>=1);v=z*(~s);h.append(z);sp.append(s)
 return torch.stack(h),torch.stack(sp)
def capture(m,x,deleted,capture_layers):
 names=['conv4','conv5','bn5','activation5','maxpool5','fc1','activation_fc1'];results={};hooks=[]
 def hook(n):
  def f(mod,args,out):
   if capture_layers:
    results[n+'_output']=out.detach().cpu().clone()
    if n in ['conv5','activation5','activation_fc1']:results[n+'_input']=args[0].detach().cpu().clone()
   if n=='activation5' and deleted is not None:
    value=out.clone();value[:,:,deleted]=0;return value
  return f
 for n in names:
  if capture_layers or (n=='activation5' and deleted is not None):hooks.append(m.get_submodule(n).register_forward_hook(hook(n)))
 functional.reset_net(m)
 try:
  with torch.no_grad():z=m(x)
  return z.detach().cpu(),results
 finally:
  for h in hooks:h.remove()
  functional.reset_net(m)
def run(dataset,plan,out,models,guard,emit):
 out=Path(out);ids=CONTRACT['sample_ids'];dl=DataLoader(Subset(dataset,positions(dataset.ds.ids,ids)),batch_size=64,shuffle=False,num_workers=4);x,y,got=next(iter(dl));assert got.tolist()==ids and x.shape[0]==64 and x.dtype==torch.float32
 digest=hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest();write(out/'input_identity.json',{'ids':got.tolist(),'labels':y.tolist(),'input_sha256':digest,'batch_size':64})
 parent,_=load('B1');candidate,_=load_c1(models['C1_path'],models['C1_sha256']);parent=parent.cuda().eval();candidate=candidate.cuda().eval();x=x.cuda();keep=[i for i in range(256) if i not in models['C1_deleted']];states={g:{k:v.detach().cpu().clone() for k,v in m.state_dict().items()} for g,m in [('B1',parent),('C1',candidate)]};runtime={'python':platform.python_version(),'torch':torch.__version__,'torch_cuda':torch.version.cuda,'cudnn_version':torch.backends.cudnn.version(),'spikingjelly_version':importlib.metadata.version('spikingjelly'),'autocast':torch.is_autocast_enabled(),'cudnn_tf32':torch.backends.cudnn.allow_tf32,'matmul_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_benchmark':torch.backends.cudnn.benchmark,'models':{g:{'parameter_dtypes':sorted({str(p.dtype) for p in m.parameters()}),'neuron_backends':{n:{'backend':str(getattr(z.activation,'backend','UNKNOWN')),'tau':getattr(z.activation,'tau',None),'decay_input':getattr(z.activation,'decay_input',None),'v_threshold':getattr(z.activation,'v_threshold',None),'v_reset':getattr(z.activation,'v_reset',None)} for n,z in m.named_modules() if isinstance(z,SparseNeuron)}} for g,m in [('B1',parent),('C1',candidate)]}};write(out/'environment.json',runtime)
 guard();za,_=capture(parent,x,models['C1_deleted'],False);zb,_=capture(candidate,x,None,False);d={'time':compare(za,zb),'mean':compare(za.mean(0),zb.mean(0))};np.savez_compressed(out/'original_logits.npz',B1=za.numpy(),C1=zb.numpy());write(out/'original_comparison.json',d)
 if d['time']['status']!='FINITE' or d['mean']['status']!='FINITE':write(out/'status.json',{'status':'NONFINITE','layer_diagnostic':'NOT_RUN'});return {'status':'NONFINITE'}
 guard();pa,A=capture(parent,x,models['C1_deleted'],True);pb,B=capture(candidate,x,None,True);exact=torch.equal(pa,za) and torch.equal(pb,zb);pulse_mismatches=int((A['activation5_output'][:,:,keep]!=B['activation5_output']).sum())
 if d['time']['normalized']<=1e-5 and d['mean']['normalized']<=1e-5 and pulse_mismatches==0:write(out/'status.json',{'status':'ORIGINAL_DIFFERENCE_NOT_REPRODUCED','instrumentation_output_exact':exact});return {'status':'ORIGINAL_DIFFERENCE_NOT_REPRODUCED'}
 keys=['conv4_output','conv5_input','conv5_output','bn5_output','activation5_input','activation5_output','maxpool5_output','fc1_output','activation_fc1_input','activation_fc1_output'];rows=[];npz={}
 for name in keys:
  a=A[name];b=B[name]
  if name in ['conv5_output','bn5_output','activation5_input','activation5_output','maxpool5_output']:a=a[:,:,keep]
  obs=compare(a,b);obs['module']=name;rows.append(obs)
  if name in ['activation5_input','activation5_output','activation_fc1_input','activation_fc1_output']:
   npz['B1_'+name]=a.numpy();npz['C1_'+name]=b.numpy()
   if name.endswith('output'):
    mismatch=(a!=b).nonzero();coords=[]
    for ix in mismatch.tolist():
     q={'coordinate':ix,'sample_id':ids[ix[1]] if len(ix)>1 else None,'time':ix[0]}
     if name=='activation5_output' and len(ix)>2:q['original_channel_id']=keep[ix[2]]
     coords.append(q)
    obs['spike_mismatch_coordinates']=coords
  write(out/('layer-%02d.json'%len(rows)),obs)
 np.savez_compressed(out/'reference_inputs_and_spikes.npz',**npz)
 if any(row['status']!='FINITE' for row in rows):write(out/'status.json',{'status':'NONFINITE_LAYER','instrumentation_output_exact':exact});return {'status':'NONFINITE_LAYER'}
 refs={}
 for g in ['B1','C1']:
  inp=torch.from_numpy(npz[g+'_activation5_input']);actual=torch.from_numpy(npz[g+'_activation5_output']);h,s=lif_reference(inp);mask=torch.from_numpy(npz['B1_activation5_output'])!=torch.from_numpy(npz['C1_activation5_output']);where=mask.nonzero();refs[g]=[{'coordinate':ix,'sample_id':ids[ix[1]],'original_channel_id':keep[ix[2]],'actual_spikes':actual[:,ix[1],ix[2],ix[3],ix[4]].tolist(),'reference_h':h[:,ix[1],ix[2],ix[3],ix[4]].tolist(),'reference_spikes':s[:,ix[1],ix[2],ix[3],ix[4]].int().tolist(),'input_series':inp[:,ix[1],ix[2],ix[3],ix[4]].tolist()} for ix in where.tolist()]
 write(out/'lif_reference.json',{'kind':'OFFLINE_REFERENCE_NOT_CUDA_MEMBRANE','recurrence':'H=.5*V+.5*I; S=H>=1; V=H*(1-S)','spiking_coordinates':refs});write(out/'layer_summary.json',{'instrumentation_output_exact':exact,'layers':rows,'first_difference':next((x['module'] for x in rows if x.get('nonzero_count',0)>0),None)})
 for g,m in [('B1',parent),('C1',candidate)]:
  if any(not torch.equal(v,m.state_dict()[k].detach().cpu()) for k,v in states[g].items()):raise ValueError('model persistent state changed '+g)
 write(out/'status.json',{'status':'DIAGNOSIS_COMPLETED','instrumentation_output_exact':exact,'root_cause':'NOT_ESTABLISHED'});return {'status':'DIAGNOSIS_COMPLETED'}
