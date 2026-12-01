"""CPU-safe diagnostics: never conceal NaN/Inf or change original tail denominator."""
import numpy as np

def finite_status(a):
 a=np.asarray(a);return {'shape':list(a.shape),'dtype':str(a.dtype),'nan':int(np.isnan(a).sum()),'posinf':int(np.isposinf(a).sum()),'neginf':int(np.isneginf(a).sum()),'finite':bool(np.isfinite(a).all())}
def compare(a,b):
 a=np.asarray(a);b=np.asarray(b)
 if a.shape!=b.shape:raise ValueError('shape mismatch')
 fa=finite_status(a);fb=finite_status(b);out={'left':fa,'right':fb,'max_abs':None,'normalized':None,'per_sample_max_abs':None,'exact':bool(np.array_equal(a,b,equal_nan=True))}
 if fa['finite'] and fb['finite']:
  e=np.abs(a-b);mx=float(e.max()) if e.size else 0.;den=max(1.,float(np.abs(a).max()) if a.size else 0.);out.update(max_abs=mx,normalized=mx/den,per_sample_max_abs=e.reshape(e.shape[0],-1).max(axis=1).tolist() if e.ndim else [mx])
 return out

def logits_summary(z,labels):
 z=np.asarray(z);labels=np.asarray(labels);out=[]
 for i,row in enumerate(z):
  status=finite_status(row);d={'finite_status':status,'label':int(labels[i]),'prediction':None,'correct':None,'true_class_margin':None}
  if status['finite']:
   pred=int(np.argmax(row));others=np.delete(row,labels[i]);d.update(prediction=pred,correct=bool(pred==labels[i]),true_class_margin=float(row[labels[i]]-np.max(others)))
  out.append(d)
 return out
