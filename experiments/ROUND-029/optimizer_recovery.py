"""CPU-tested helpers for future recovery; no training entry or CUDA execution."""
import torch

def storage_key(t):
    return (str(t.device), t.untyped_storage().data_ptr())

def tensor_states(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for v in value.values(): yield from tensor_states(v)
    elif isinstance(value, (tuple, list)):
        for v in value: yield from tensor_states(v)

def assert_disjoint(a, b):
    left={storage_key(t) for t in tensor_states(a) if t.numel()}
    right={storage_key(t) for t in tensor_states(b) if t.numel()}
    if left & right: raise RuntimeError('restored storage aliases original storage')

def restore_from_trusted_disk(path, model, optimizer, scheduler, scaler, original_model, original_optimizer):
    # Only pass a project-generated checkpoint whose source has already been verified.
    state=torch.load(path, map_location='cpu', weights_only=False)
    model.load_state_dict(state['model']);optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler']);scaler.load_state_dict(state['scaler'])
    assert_disjoint(original_model.state_dict(),model.state_dict())
    assert_disjoint(original_optimizer.state_dict(),optimizer.state_dict())
    return state
