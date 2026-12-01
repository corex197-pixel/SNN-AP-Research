"""Shared aggregation for prospective preflight and future evaluation."""
import math

def aggregate(rows, expected_ids, batch_sizes, layer_totals, expected_batches):
 ids=[int(r['sample_id']) for r in rows]; expected=list(expected_ids)
 if ids!=expected or len(ids)!=len(set(ids)) or not ids:raise ValueError('sample missing, duplicate or order mismatch')
 if list(batch_sizes)!=list(expected_batches) or sum(batch_sizes)!=len(ids):raise ValueError('batch sequence mismatch')
 if any(r['correct'] not in (0,1) or not math.isfinite(float(r['ce'])) for r in rows):raise ValueError('invalid row')
 if any(not math.isfinite(float(v)) or v<0 for v in layer_totals.values()):raise ValueError('invalid layer SOP')
 total=sum(float(v) for v in layer_totals.values());n=len(rows)
 return {'accuracy':sum(r['correct'] for r in rows)/n,'CE':sum(float(r['ce']) for r in rows)/n,'SOP_sample_weighted':total/n,'SOP_author':total/len(batch_sizes)/64,'samples':n}
