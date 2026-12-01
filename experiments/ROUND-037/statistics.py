"""Fixed paired statistics; only synthetic inputs used in ROUND-036."""
import numpy as np
PAIRS=[('A1','A0'),('A2','A1'),('A2','A0'),('B1','B0'),('B2','B1'),('B2','B0'),('B3','B1'),('B2','B3'),('B2','A2')]
def paired(groups,replicates=2000,seed=20261128):
 rng=np.random.default_rng(seed);out={}
 for a,b in PAIRS:
  x={r['sample_id']:r for r in groups[a]};y={r['sample_id']:r for r in groups[b]};ids=sorted(x)
  if len(x)!=len(groups[a]) or len(y)!=len(groups[b]) or ids!=sorted(y) or any(x[i]['label']!=y[i]['label'] for i in ids):raise ValueError('unpaired IDs, duplicates or labels')
  d=np.array([int(x[i]['correct'])-int(y[i]['correct']) for i in ids]);c=np.array([float(x[i]['ce'])-float(y[i]['ce']) for i in ids]);ix=rng.integers(0,len(ids),size=(replicates,len(ids)))
  out[a+'-'+b]={'accuracy_delta_pp':float(100*d.mean()),'accuracy_ci95_pp':(100*np.quantile(d[ix].mean(1),[.025,.975])).tolist(),'CE_delta':float(c.mean()),'CE_ci95':np.quantile(c[ix].mean(1),[.025,.975]).tolist(),'reference_wrong_candidate_right':int((d==1).sum()),'reference_right_candidate_wrong':int((d==-1).sum()),'prediction_disagree':sum(x[i]['prediction']!=y[i]['prediction'] for i in ids),'SOP_ci':'NA'}
 return out
