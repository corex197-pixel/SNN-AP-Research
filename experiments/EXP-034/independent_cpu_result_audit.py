import os,json,csv,hashlib,time,resource
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import numpy as np
from pathlib import Path
E=Path('/home/hym/keyan1/experiments/EXP-034'); t=time.monotonic(); c=time.process_time()
load=lambda n:json.loads((E/n).read_text())
rows=list(csv.DictReader((E/'validation_per_sample.csv').open())); summaries={r['group']:r for r in csv.DictReader((E/'validation_summary.csv').open())}; names=['B0','P0','K0','K1','K2','K3','M6']; models=load('fixed_model_manifest.json'); temporal=load('temporal_logits_manifest.json'); checks={}; by={}
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
checks['models']={g:sha(models[g]['path'])==models[g]['sha256'] and (g in ['B0','P0'] or sha(models[g]['recovery_path'])==models[g]['recovery_sha256']) for g in names}
checks['original_lock_unchanged']=sha('/home/hym/keyan1/experiments/EXP-033/candidate_evaluation_admission_lock.json')=='d6a765d91f47d780fa8357c538fc169adff8bbbf3faf40414b16d8b6589da821'
for g in names:
 rs=[r for r in rows if r['group']==g]; ids=np.array([int(r['sample_id']) for r in rs]); labels=np.array([int(r['label']) for r in rs]); pred=np.array([int(r['prediction']) for r in rs]); correct=np.array([int(r['correct']) for r in rs]); ce=np.array([float(r['ce']) for r in rs]); by[g]=(ids,labels,pred,correct,ce); z=np.load(temporal[g]['path']); logits=z['logits']; mean=logits.mean(axis=0); shifted=mean-mean.max(axis=1,keepdims=True); ce2=np.log(np.exp(shifted).sum(axis=1))-shifted[np.arange(len(labels)),labels]; s=summaries[g]; checks[g]={'count':len(rs),'unique_ids':len(set(ids)),'ids_match_first':bool(np.array_equal(ids,by['B0'][0])),'labels_match_first':bool(np.array_equal(labels,by['B0'][1])),'correctness_consistent':bool(np.array_equal(correct,(labels==pred).astype(int))),'accuracy_abs_error':abs(correct.mean()-float(s['accuracy'])),'CE_abs_error':abs(ce.mean()-float(s['CE'])),'last_batch_size':int(s['last_batch_size']),'logit_shape':list(logits.shape),'logit_dtype':str(logits.dtype),'logit_hash_match':sha(temporal[g]['path'])==temporal[g]['sha256'],'logit_ids_labels_match':bool(np.array_equal(ids,z['ids']) and np.array_equal(labels,z['labels'])),'logit_prediction_mismatches':int(np.sum(pred!=mean.argmax(axis=1))),'max_logit_recomputed_ce_abs_error':float(np.max(np.abs(ce-ce2)))}
rng=np.random.default_rng(20261128); saved=load('paired_bootstrap.json')['comparisons']; results={}; pairs=[('K1','K0'),('K2','K1')]+[('M6',g) for g in ['K0','K1','K2','K3','B0']]+[(g,'P0') for g in ['K0','K1','K2','K3','M6']]
for a,b in pairs:
 A=by[a];B=by[b]; ixsort=np.argsort(A[0]);ixsortb=np.argsort(B[0]); da=A[3][ixsort]-B[3][ixsortb];dc=A[4][ixsort]-B[4][ixsortb];ix=rng.integers(0,len(da),(2000,len(da))); s=saved[a+'-'+b];results[a+'-'+b]={'acc_ci_max_abs_error':float(np.max(np.abs(100*np.quantile(da[ix].mean(1),[.025,.975])-s['accuracy_ci95_pp']))),'ce_ci_max_abs_error':float(np.max(np.abs(np.quantile(dc[ix].mean(1),[.025,.975])-s['CE_ci95']))),'right_wrong_match':int((da==1).sum())==s['reference_wrong_candidate_right'] and int((da==-1).sum())==s['reference_right_candidate_wrong'],'prediction_disagree_match':int(np.sum(A[2][ixsort]!=B[2][ixsortb]))==s['prediction_disagree']};del ix
checks['bootstrap']=results
checks['cpu_seconds']=time.process_time()-c;checks['wall_seconds']=time.monotonic()-t
(E/'independent_cpu_result_audit.json').write_text(json.dumps(checks,indent=2)+'\n')
print(json.dumps(checks,indent=2))
