"""Geometric fanout reference using integer accumulation; no Python loop over activities."""
import numpy as np,torch

def pair(v):return (int(v),int(v)) if isinstance(v,int) else tuple(int(x) for x in v)
def fanout(mask,input_shape,stride,padding,dilation,groups):
 mask=np.asarray(mask)
 if mask.ndim!=4 or not np.isfinite(mask).all() or not np.logical_or(mask==0,mask==1).all():raise ValueError('non-binary/nonfinite mask')
 c,h,w=input_shape;oc,ci,kh,kw=mask.shape;groups=int(groups)
 if groups<=0 or c!=ci*groups or oc%groups:raise ValueError('groups')
 sh,sw=pair(stride);ph,pw=pair(padding);dh,dw=pair(dilation);oh=(h+2*ph-dh*(kh-1)-1)//sh+1;ow=(w+2*pw-dw*(kw-1)-1)//sw+1
 if oh<=0 or ow<=0:raise ValueError('geometry')
 counts=np.zeros((c,h,w),dtype=np.int64)
 for g in range(groups):
  m=mask[g*(oc//groups):(g+1)*(oc//groups)].astype(np.int64).sum(axis=0)
  for ky in range(kh):
   ys=np.arange(oh)*sh-ph+ky*dh;ys=ys[(ys>=0)&(ys<h)]
   for kx in range(kw):
    xs=np.arange(ow)*sw-pw+kx*dw;xs=xs[(xs>=0)&(xs<w)]
    counts[g*ci:(g+1)*ci,ys[:,None],xs[None,:]]+=m[:,ky,kx,None,None]
 return counts

def count(activity,mask,stride,padding,dilation,groups):
 if activity.ndim!=5:raise ValueError('expected T,N,C,H,W')
 if not bool(torch.isfinite(activity).all()) or not bool(((activity==0)|(activity==1)).all()):raise ValueError('activity is not finite binary spikes')
 if not bool(torch.isfinite(mask).all()) or not bool(((mask==0)|(mask==1)).all()):raise ValueError('mask is not finite binary')
 t,n,c,h,w=activity.shape;f=fanout(mask.detach().cpu().numpy(),(c,h,w),stride,padding,dilation,groups);f=torch.as_tensor(f,device=activity.device,dtype=torch.int64)
 # Reduce time before multiplication to bound peak memory and retain integer arithmetic.
 sums=activity.sum(dim=0,dtype=torch.int64);per_sample=(sums*f).sum(dim=(1,2,3),dtype=torch.int64)
 return {'total':int(per_sample.sum().item()),'per_sample':per_sample.cpu().tolist(),'count_units':'input spike x effective spatial connection','binary_inputs':True,'binary_mask':True}
