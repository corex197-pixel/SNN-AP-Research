"""ROUND060 prospective numeric disclosure and independent same-shape operator reference."""
import torch
from torch.nn import functional as F

def effective(weight,threshold):
 return torch.sign(weight)*torch.clamp(torch.abs(weight)-threshold,min=0)

def reference_conv(x,parent_weight,threshold,bias,stride,padding,dilation,groups,output_indices=None,input_indices=None):
 weight=effective(parent_weight,threshold)
 if output_indices is not None:
  weight=weight.index_select(0,output_indices)
  if bias is not None:bias=bias.index_select(0,output_indices)
 if input_indices is not None:weight=weight.index_select(1,input_indices)
 shape=x.shape[:2];y=F.conv2d(x.flatten(0,1),weight,bias,stride,padding,dilation,groups)
 return y.view(*shape,*y.shape[1:])

def compare(a,b):
 if a.shape!=b.shape:raise ValueError('shape mismatch')
 if not torch.isfinite(a).all() or not torch.isfinite(b).all():raise ValueError('nonfinite output')
 x=float((a-b).abs().max());return {'max_abs':x,'normalized':x/max(1.,float(a.abs().max()))}

def disclose(parent_logits,candidate_logits,parent_a5,candidate_a5,parent_fc,candidate_fc):
 time=compare(parent_logits,candidate_logits);mean=compare(parent_logits.mean(0),candidate_logits.mean(0))
 if parent_a5.shape!=candidate_a5.shape or parent_fc.shape!=candidate_fc.shape:raise ValueError('spike shapes mismatch')
 for v in (parent_a5,candidate_a5,parent_fc,candidate_fc):
  if not bool(torch.isfinite(v).all() and ((v==0)|(v==1)).all()):raise ValueError('nonfinite or nonbinary spikes')
 sample_time=(parent_logits-candidate_logits).abs().transpose(0,1).flatten(1).amax(dim=1);sample_mean=(parent_logits.mean(0)-candidate_logits.mean(0)).abs().flatten(1).amax(dim=1)
 n5=int((parent_a5!=candidate_a5).sum());nf=int((parent_fc!=candidate_fc).sum());return {'sample_time_max_sum':float(sample_time.sum()),'sample_mean_max_sum':float(sample_mean.sum()),'time_logits':time,'mean_logits':mean,'activation5_mismatches':n5,'activation5_elements':parent_a5.numel(),'activation5_ratio':n5/parent_a5.numel(),'activation_fc1_mismatches':nf,'activation_fc1_elements':parent_fc.numel(),'activation_fc1_ratio':nf/parent_fc.numel(),'prediction_changes':int((parent_logits.mean(0).argmax(1)!=candidate_logits.mean(0).argmax(1)).sum()),'original_standard_passed':time['normalized']<=1e-5 and mean['normalized']<=1e-5 and n5==0 and nf==0,'original_contract_status':'FAILED_UNCHANGED','classification':'CROSS_STRUCTURE_DIAGNOSTIC_NOT_STRUCTURAL_VERDICT'}

def reject_incomplete_evidence(evidence,contract_sha,c1_sha,c2_sha,required):
 if evidence.get('contract_sha256')!=contract_sha or evidence.get('kind')!='ROUND060_CANDIDATE_OBJECT_ADMISSION' or evidence.get('C1_sha256')!=c1_sha or evidence.get('C2_sha256')!=c2_sha or evidence.get('status')!='PENDING_INDEPENDENT_REVIEW':raise PermissionError('new contract and candidate identities required')
 checks=evidence.get('checks',{})
 if set(checks)!=set(required) or any(checks[k]!='PASSED' for k in required):raise PermissionError('incomplete object checks')
 if evidence.get('supervisor_exit')!=0 or evidence.get('timeout') is not None or evidence.get('independent_review')!='PASSED' or evidence.get('remote_sync')!='VERIFIED':raise PermissionError('supervisor or independent review incomplete')
 return True
