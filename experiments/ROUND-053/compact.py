"""Conv5 physical slicing; no training or automatic model forward."""
import copy,torch
from models.submodules.layers import SparseConv2d,SparseBN,SparseNeuron
from spikingjelly.activation_based import functional

def keep_indices(deleted):
 d=[int(x) for x in deleted]
 if len(d)!=16 or len(set(d))!=16 or any(x<0 or x>=256 for x in d):raise ValueError('expected sixteen unique conv5 channel IDs')
 return torch.tensor([i for i in range(256) if i not in set(d)],dtype=torch.long)

def input_indices(keep):return (keep[:,None]*64+torch.arange(64)[None,:]).reshape(-1)

def order_from_scores(scores):
 t=torch.as_tensor(scores,dtype=torch.float64).flatten()
 if t.numel()!=256 or not bool(torch.isfinite(t).all()):raise ValueError('expected 256 finite channel scores')
 return sorted(range(256),key=lambda i:(float(t[i]),i))[:16]

def effective_l1(model):
 with torch.no_grad():return model.conv5.sparse_weight().detach().abs().sum((1,2,3)).cpu().to(torch.float64)

class ActivityCounts:
 def __init__(self):self.counts=torch.zeros(256,dtype=torch.float64);self.denominator=0;self.batches=[]
 def add(self,spikes):
  x=torch.as_tensor(spikes).detach().cpu()
  if x.ndim!=5 or x.shape[0]!=4 or x.shape[2]!=256 or not bool(torch.isfinite(x).all()) or not bool(((x==0)|(x==1)).all()):raise ValueError('expected finite binary [4,N,256,H,W]')
  self.counts+=x.to(torch.float64).sum((0,1,3,4));self.denominator+=x.shape[0]*x.shape[1]*x.shape[3]*x.shape[4];self.batches.append(x.shape[1])
 def scores(self):
  if not self.denominator:raise ValueError('no activity observed')
  return self.counts/self.denominator

def compact(model,deleted):
 keep=keep_indices(deleted);inputs=input_indices(keep);m=copy.deepcopy(model);old=m.conv5;bn=m.bn5;oldfc=m.fc1
 if (old.in_channels,old.out_channels,old.groups,old.kernel_size,oldfc.in_channels,oldfc.out_channels)!=(256,256,1,(3,3),16384,1024):raise ValueError('parent shape mismatch')
 conv=SparseConv2d(256,240,old.kernel_size,old.stride,old.padding,old.dilation,old.groups,bias=old.bias is not None)
 norm=SparseBN(240);norm.eps=bn.eps;norm.momentum=bn.momentum
 fc=SparseConv2d(15360,1024,1,oldfc.stride,oldfc.padding,oldfc.dilation,oldfc.groups,bias=oldfc.bias is not None)
 with torch.no_grad():
  conv.weight.copy_(old.weight.index_select(0,keep));conv.threshold.copy_(old.threshold);conv.penalty.copy_(old.penalty)
  if old.bias is not None:conv.bias.copy_(old.bias.index_select(0,keep))
  for name in ['weight','bias','running_mean','running_var','penalty_gamma','penalty_beta']:getattr(norm,name).copy_(getattr(bn,name).index_select(0,keep))
  norm.num_batches_tracked.copy_(bn.num_batches_tracked)
  fc.weight.copy_(oldfc.weight.index_select(1,inputs));fc.threshold.copy_(oldfc.threshold);fc.penalty.copy_(oldfc.penalty)
  if oldfc.bias is not None:fc.bias.copy_(oldfc.bias)
 m.conv5=conv;m.bn5=norm;m.fc1=fc;m.conv4.activation.next_convs=[m.conv5];m.activation5.prev_bns=[m.bn5];m.activation5.next_convs=[m.fc1]
 for z in m.modules():
  if isinstance(z,SparseBN):z.pre_norm_input=None
 functional.reset_net(m);m.eval()
 if sum(p.numel() for p in m.parameters())!=18754372:raise ValueError('parameter count mismatch')
 return m,keep,inputs

def verify(parent,candidate,keep,inputs):
 src=parent.state_dict();dst=candidate.state_dict();fail=[]
 if set(src)!=set(dst):fail.append('state keys mismatch')
 for name in src.keys() & dst.keys():
  x=src[name]
  if name=='conv5.weight':x=x.index_select(0,keep)
  elif name in ['bn5.weight','bn5.bias','bn5.running_mean','bn5.running_var','bn5.penalty_gamma','bn5.penalty_beta']:x=x.index_select(0,keep)
  elif name=='fc1.weight':x=x.index_select(1,inputs)
  if not torch.equal(x,dst[name]):fail.append(name)
 refs={'conv4_next':len(candidate.conv4.activation.next_convs)==1 and candidate.conv4.activation.next_convs[0] is candidate.conv5,'activation5_prev':len(candidate.activation5.prev_bns)==1 and candidate.activation5.prev_bns[0] is candidate.bn5,'activation5_next':len(candidate.activation5.next_convs)==1 and candidate.activation5.next_convs[0] is candidate.fc1,'activation5_flatten':candidate.activation5.flatten==parent.activation5.flatten}
 if not all(refs.values()):fail.append('references')
 return {'passed':not fail,'mismatches':fail,'tensors_checked':len(src),'parameter_count':sum(x.numel() for x in candidate.parameters()),'keep_count':len(keep),'fc1_input_count':len(inputs),'refs':refs}
