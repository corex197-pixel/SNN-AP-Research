"""Exact RNG state handling shared by GPU preflight and CPU-only synthetic tests."""
import copy,random
import numpy as np,torch

def capture_rng(include_cuda=True):
 state={'py':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state().clone()}
 if include_cuda:state['cuda']=[x.clone() for x in torch.cuda.get_rng_state_all()]
 return state

def restore_rng(state):
 random.setstate(state['py']);np.random.set_state(state['numpy']);torch.set_rng_state(state['torch'])
 if 'cuda' in state:torch.cuda.set_rng_state_all(state['cuda'])

def exact(a,b):
 if torch.is_tensor(a):return torch.is_tensor(b) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.detach().cpu(),b.detach().cpu())
 if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and a.dtype==b.dtype and np.array_equal(a,b)
 if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return isinstance(b,type(a)) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
 return a==b

def state_differences(initial,current,group):
 non_target=[n for n,v in initial.items() if n not in ('fc2.weight','fc2.bias') and not torch.equal(v,current[n])]
 thresholds=[n for n,v in initial.items() if n.endswith('.threshold') and not torch.equal(v,current[n])]
 return {'non_target_differences':non_target if group!='B3' else [],'threshold_differences':thresholds}

def require_frozen(initial,current,group,stage):
 d=state_differences(initial,current,group)
 if d['non_target_differences'] or d['threshold_differences']:raise AssertionError(group+' '+stage+' state protection: '+str(d))
 return d

def overflow_result(nonfinite,unchanged,before,after,backoff):
 passed=bool(nonfinite and unchanged and before>0 and after==before*backoff)
 return {'nonfinite_gradient':bool(nonfinite),'parameter_unchanged':bool(unchanged),'scale_before':before,'scale_after':after,'backoff_factor':backoff,'attempted_steps':1,'successful_steps':0 if passed else None,'skipped_steps':1 if passed else None,'passed':passed}
