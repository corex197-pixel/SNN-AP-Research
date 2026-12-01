"""Read-only real train split identity and five-epoch sampling checks."""
import os,json,time,hashlib
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import numpy as np,torch
from sampling import epoch_order
R=Path(__file__).resolve().parents[2];start=time.process_time();split=json.loads((R/'experiments/EXP-004/splits/indices.json').read_text())
with np.load(R/'experiments/EXP-035/data/train.npz',allow_pickle=False) as z:ids=z['ids'].tolist()
assert ids==split['train'] and len(ids)==45000
rows=[]
for epoch in range(1,6):
 a=epoch_order(ids,epoch);b=epoch_order(ids,epoch);assert a==b and a['batches']==175 and len(a['used'])==44800 and len(a['dropped'])==200 and not set(a['used'])&set(a['dropped']);rows.append({'epoch':epoch,'used_ids_sha256':a['order_sha256'],'dropped_ids_sha256':hashlib.sha256(json.dumps(a['dropped'],separators=(',',':')).encode()).hexdigest(),'sampler_seed':a['sampler_seed'],'worker_seed':a['worker_seed'],'batches':a['batches']})
out={'train_ids_match_original_split_in_order':True,'rows':rows,'cpu_seconds_after_imports':time.process_time()-start,'protected_data_read':False};p=R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-002/sampler_cpu_test.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
