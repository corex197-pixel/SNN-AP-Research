"""Exercise fixed statistical calculations on labelled synthetic examples only."""
import json,time
from pathlib import Path
from statistics import paired,PAIRS
from sampling import epoch_order
start=time.process_time();ids=list(range(45000));a=epoch_order(ids,1);b=epoch_order(ids,1);assert a==b and len(a['used'])==44800 and len(a['dropped'])==200 and a['batches']==175 and not set(a['used'])&set(a['dropped'])
rows=[{'sample_id':i,'label':i%2,'prediction':i%2,'correct':1,'ce':.5} for i in range(8)];groups={n:[dict(r) for r in rows] for n in ['A0','A1','A2','B0','B1','B2','B3']};groups['B2'][0].update(prediction=1,correct=0,ce=1.5);res=paired(groups);assert len(res)==9 and res['B2-B3']['accuracy_delta_pp']==-12.5 and res['B2-B3']['reference_right_candidate_wrong']==1
bad={k:[dict(r) for r in v] for k,v in groups.items()};bad['B2'][0]['label']=9
try:paired(bad);raise AssertionError('label mismatch accepted')
except ValueError:pass
x={'synthetic_only':True,'sampling':{'pass':True,'train_batches':175,'used':44800,'dropped':200,'sampler_seed':a['sampler_seed'],'worker_seed':a['worker_seed'],'sample_ids_not_real':True},'paired_bootstrap':{'pass':True,'pairs':len(res),'negative_mismatched_label_rejected':True,'seed':20261128,'replicates':2000},'cpu_seconds_after_imports':time.process_time()-start};out=Path(__file__).resolve().parents[1]/'EXP-035/runs/EXP-035-INTEGRATION-001/synthetic_math_audit.json';out.write_text(json.dumps(x,indent=2)+'\n');print(json.dumps(x))
