"""Read saved diagnostics and recompute numerical evidence on CPU; no dataset access."""
import json,hashlib,time,resource
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];p=R/'experiments/EXP-036/runs/EXP-036-DIAG-001';out=R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-002';start=resource.getrusage(resource.RUSAGE_SELF);wall=time.monotonic()
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(name):return json.loads((p/name).read_text())
def error(a,b):
 d=np.abs(a-b);maxi=float(d.max());return {'max_abs':maxi,'normalized':maxi/max(1.,float(np.abs(a).max())),'nonzero_count':int(np.count_nonzero(d))}
ids=read('input_identity.json')['ids'];orig=read('original_comparison.json');layer=read('layer_summary.json');ref=read('lif_reference.json');old=json.loads((R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001/C1-batch-01.json').read_text());assert ids==old['ids'] and len(ids)==64 and layer['instrumentation_output_exact'] is True
with np.load(p/'original_logits.npz',allow_pickle=False) as f:
 arrays={k:{'shape':list(f[k].shape),'dtype':str(f[k].dtype)} for k in f.files};a,b=f['B1'],f['C1'];timeerr=error(a,b);meanerr=error(a.mean(axis=0),b.mean(axis=0));changed=np.argwhere(np.any(a!=b,axis=2));changes=[{'time':int(t),'sample_id':int(ids[i])} for t,i in changed]
 assert timeerr=={k:orig['time'][k] for k in ('max_abs','normalized','nonzero_count')} and meanerr=={k:orig['mean'][k] for k in ('max_abs','normalized','nonzero_count')};assert timeerr['max_abs']==old['time_logits_max_abs'] and meanerr['max_abs']==old['mean_logits_max_abs']
rows=layer['layers'];assert len(rows)==10 and [read('layer-%02d.json'%(i+1)) for i in range(10)]==rows
out_npz={};records=[]
with np.load(p/'reference_inputs_and_spikes.npz',allow_pickle=False) as f:
 for name in f.files:
  x=f[name];out_npz[name]={'shape':list(x.shape),'dtype':str(x.dtype)};del x
 coords=next(x for x in rows if x['module']=='activation5_output')['spike_mismatch_coordinates'];assert len(coords)==3
 for group in ['B1','C1']:
  inp=f[group+'_activation5_input'];spikes=f[group+'_activation5_output']
  for item,saved in zip(coords,ref['spiking_coordinates'][group]):
   t,n,c,h,w=item['coordinate'];series=inp[:,n,c,h,w];actual=spikes[:,n,c,h,w];v=np.float32(0);hs=[];ss=[]
   for x in series:
    z=np.float32(np.float32(.5)*v+np.float32(.5)*x);s=z>=np.float32(1);v=np.float32(z*np.float32(not s));hs.append(float(z));ss.append(int(s))
   assert item['sample_id']==ids[n] and item['original_channel_id']==saved['original_channel_id'] and hs==saved['reference_h'] and ss==saved['reference_spikes'] and ss==actual.tolist();records.append({'group':group,'sample_id':ids[n],'time':t,'channel':item['original_channel_id'],'reference_h':hs,'actual_spikes':actual.tolist(),'reference_matches_actual':True})
  del inp,spikes
for i in ('runtime_settings.json','worker_isolation.json','authorization.json','worker_result.json','status.json','budget_finished.json'):assert (p/i).is_file()
files={str(x.relative_to(R)):{'sha256':sha(x),'size':x.stat().st_size} for x in p.iterdir() if x.is_file()};ledger=R/'experiments/EXP-036/runs/EXP-036-DIAG-PREP-001/diagnostic_live_ledger.json';files[str(ledger.relative_to(R))]={'sha256':sha(ledger),'size':ledger.stat().st_size}
e=resource.getrusage(resource.RUSAGE_SELF);result={'mode':'CPU_SAVED_ARTIFACTS_ONLY','files':files,'arrays':{'original_logits.npz':arrays,'reference_inputs_and_spikes.npz':out_npz},'time_error':timeerr,'mean_error':meanerr,'logit_difference_sample_times':changes,'layer_records_identical':True,'lif_recalculations':records,'input_ids_match_failed_batch':True,'cpu_seconds':e.ru_utime+e.ru_stime-start.ru_utime-start.ru_stime,'wall_seconds':time.monotonic()-wall,'limitations':'CPU read of saved logits and selected LIF inputs; full convolution tensors were not saved; offline reference membrane is not actual CUDA membrane; CPU does not include imports'}
with (out/'diagnostic_cpu_audit.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('files','lif_recalculations','arrays')},indent=2))
