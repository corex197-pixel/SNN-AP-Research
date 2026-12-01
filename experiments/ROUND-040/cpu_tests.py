"""Synthetic arrays only; no model, validation data, forward or GPU."""
import json,time,numpy as np
from pathlib import Path
from metrics import compare,logits_summary
start=time.process_time();a=np.array([[2.,-1.],[.1,.2],[4.,0.]],dtype=np.float32);b=a.copy();b[0,0]+=1e-4;v=compare(a,b);assert abs(v['max_abs']-float(abs(a[0,0]-b[0,0])))<1e-12 and abs(v['normalized']-v['max_abs']/4.)<1e-12
bad=a.copy();bad[0,0]=np.nan;bad[1,1]=np.inf;n=compare(bad,a);assert n['left']['nan']==1 and n['left']['posinf']==1 and n['normalized'] is None
rows=logits_summary(a,[0,1,1]);assert rows[0]['correct'] and rows[1]['correct'] and not rows[2]['correct'] and rows[0]['true_class_margin']==3.
try:compare(a,b[:2]);raise AssertionError('shape mismatch accepted')
except ValueError:pass
r={'synthetic_only':True,'original_denominator':True,'nonfinite_status_not_zero':True,'prediction_and_margin':True,'shape_mismatch_rejected':True,'real_model_calls':0,'gpu_calls':0,'cpu_seconds_after_imports':time.process_time()-start};p=Path(__file__).resolve().parents[1]/'EXP-035/runs/EXP-035-DIAG-PREP-001/cpu_math_tests.json';p.write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
