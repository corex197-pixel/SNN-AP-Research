"""Reusable C2 activity collector; entry authorization and isolation are external gates."""
import torch
from spikingjelly.activation_based import functional
from compact import ActivityCounts,order_from_scores,compact,verify

def collect_activity(model,loader,expected_ids,device,guard):
 """Capture activation5 for fixed ID order; never read any file directly."""
 if model.training:raise ValueError('eval mode required')
 before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};counter=ActivityCounts();seen=[];captured=[]
 def capture(module,args,out):
  if not torch.is_tensor(out):raise ValueError('activation5 must emit a tensor')
  captured.append(out.detach())
 hook=model.activation5.register_forward_hook(capture)
 try:
  with torch.no_grad():
   for x,_,ids in loader:
    guard();captured.clear();functional.reset_net(model)
    try:
     model(x.to(device))
     if len(captured)!=1:raise ValueError('activation5 hook coverage mismatch')
     counter.add(captured[0]);seen.extend([int(i) for i in ids])
    finally:functional.reset_net(model)
 finally:hook.remove();functional.reset_net(model)
 if seen!=list(expected_ids):raise ValueError('activity ID order mismatch')
 after=model.state_dict()
 if any(not torch.equal(v,after[k].detach().cpu()) for k,v in before.items()):raise ValueError('persistent state mutated')
 return {'scores':counter.scores().tolist(),'counts':counter.counts.tolist(),'denominator':counter.denominator,'batch_sizes':counter.batches,'ids':seen}

def build_c2_from_scores(parent,scores):
 deleted=sorted(order_from_scores(scores));model,keep,inputs=compact(parent,deleted);audit=verify(parent,model,keep,inputs)
 if not audit['passed']:raise ValueError('C2 structure mismatch')
 return model,{'deleted':deleted,'retained':keep.tolist(),'fc1_input_indices':inputs.tolist(),'slice_audit':audit}
