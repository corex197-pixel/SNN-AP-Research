"""Additional static comparison of already recorded spikes and runtime JSON."""
import json,time,resource,hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2];d=R/'experiments/EXP-036/runs/EXP-036-DIAG-001';o=R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-002';start=resource.getrusage(resource.RUSAGE_SELF);x=lambda name:json.loads((d/name).read_text());ids=x('input_identity.json')['ids'];rows=x('layer_summary.json')['layers'];out={}
with np.load(d/'reference_inputs_and_spikes.npz',allow_pickle=False) as z:
 for n in ['activation5_output','activation_fc1_output']:
  a=z['B1_'+n];b=z['C1_'+n];idx=np.argwhere(a!=b);saved=next(v for v in rows if v['module']==n);assert len(idx)==saved['nonzero_count'];assert [v.tolist() for v in idx]==[v['coordinate'] for v in saved['spike_mismatch_coordinates']];out[n]={'mismatch_count':len(idx),'sample_ids':[ids[int(i[1])] for i in idx],'times':[int(i[0]) for i in idx]};del a,b
iso=x('worker_isolation.json');assert len(iso['main_denials'])==8 and all(v['errno']==13 for v in iso['main_denials']) and len(iso['workers'])==4 and all(len(w['denials'])==8 and all(v['errno']==13 for v in w['denials']) for w in iso['workers'].values());worker=x('worker_result.json');assert worker['result']['status']=='DIAGNOSIS_COMPLETED' and worker['synthetic'] is False
b=x('budget_finished.json');l=json.loads((R/'experiments/EXP-036/runs/EXP-036-DIAG-PREP-001/diagnostic_live_ledger.json').read_text());assert b['exit_code']==0 and b['timeout'] is None and all(b[k]==l[k] for k in ('exit_code','timeout','gpu_wall_seconds','measured_cpu_seconds'));env=x('environment.json');runtime=x('runtime_settings.json');assert not any(env[k] for k in ['autocast','cudnn_tf32','matmul_tf32','cudnn_benchmark']) and runtime['manual_sparse_update_attempts']==0
end=resource.getrusage(resource.RUSAGE_SELF);v={'mismatches':out,'environment':env,'runtime':runtime,'isolation_denials_main':8,'isolation_workers':4,'worker_completed':True,'supervisor_ledger_consistent':True,'post_forward_state_protection':'completed path checked by program; no independent pre/post weight hashes saved','cpu_seconds':end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime,'limitations':'saved spike arrays and logs only; full convolution tensors absent'}
with (o/'diagnostic_extra_audit.json').open('x') as f:json.dump(v,f,indent=2);f.write('\n')
print(json.dumps({'mismatches':out,'cpu_seconds':v['cpu_seconds']}))
