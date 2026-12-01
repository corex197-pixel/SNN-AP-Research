"""Fail-closed per-tensor finite check before structure-equivalence maxima."""
import torch

def require_finite(tensors):
    if not isinstance(tensors,dict) or not tensors:raise ValueError('missing tensor evidence')
    result={}
    for name,tensor in tensors.items():
        if not torch.is_tensor(tensor) or not tensor.numel():raise ValueError('missing tensor '+name)
        finite=torch.isfinite(tensor)
        result[name]={'shape':list(tensor.shape),'dtype':str(tensor.dtype),'finite':bool(finite.all().item()),'nonfinite_count':int((~finite).sum().item())}
    if not all(x['finite'] for x in result.values()):raise FloatingPointError('nonfinite tensor before maximum: '+repr(result))
    return result
