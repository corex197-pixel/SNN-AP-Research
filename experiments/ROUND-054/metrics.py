"""Fixed 4096-sample screening aggregation, no model invocation."""
from aggregate import aggregate

def summary(rows,ids,batches,layers):
 if len(ids)!=4096 or len(set(ids))!=4096:raise ValueError('screen requires fixed 4096 unique IDs')
 return aggregate(rows,ids,batches,layers,[64]*64)

def gates(summary_by_group,deleted1,deleted2,admission):
 if list(summary_by_group)!=['B0','B1','B2','C1','C2']:raise ValueError('screen groups incomplete')
 if not admission:raise ValueError('real independent object admission required')
 b=summary_by_group['B1'];out={}
 for g in ['C1','C2']:
  c=summary_by_group[g];delta=c['correct_count']-b['correct_count'];red=1-c['SOP_sample_weighted']/b['SOP_sample_weighted']
  out[g]={'parameter_match':c['parameter_count']==18754372,'SOP_reduction_vs_B1':red,'SOP_gate':red>=.01,'correct_count_delta':delta,'accuracy_gate':delta>=-20,'admission':True}
  out[g]['passed']=out[g]['parameter_match'] and out[g]['SOP_gate'] and out[g]['accuracy_gate']
 winners=[g for g in ['C1','C2'] if out[g]['passed']];winners.sort(key=lambda g:(-summary_by_group[g]['correct_count'],summary_by_group[g]['SOP_sample_weighted'],0 if g=='C1' else 1))
 a,b=set(deleted1),set(deleted2)
 return {'candidates':out,'preferred':winners[0] if winners else None,'intersection':sorted(a&b),'jaccard':len(a&b)/len(a|b),'selection_scope':'exploratory train-source screening; no automatic training'}
