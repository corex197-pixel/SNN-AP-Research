"""Independent synthetic count and sample-weighted aggregation; no GPU or model execution."""
import math
import numpy as np

def weighted(rows,expected_ids,batch_sizes,layer_totals):
    ids=[r['sample_id'] for r in rows]
    if ids!=list(expected_ids) or len(ids)!=len(set(ids)) or sum(batch_sizes)!=len(ids) or not ids: raise ValueError('missing, duplicate or reordered IDs')
    if any(not math.isfinite(float(r['ce'])) or r['correct'] not in (0,1) for r in rows):raise ValueError('nonfinite or invalid row')
    if any(not math.isfinite(float(v)) or v<0 for v in layer_totals.values()):raise ValueError('invalid SOP')
    n=len(ids);total=sum(layer_totals.values())
    return {'accuracy':sum(r['correct'] for r in rows)/n,'CE':sum(float(r['ce']) for r in rows)/n,'SOP_sample_weighted':total/n,'SOP_author':total/len(batch_sizes)/64,'samples':n}

def conv_count_enumerated(x,mask,stride,padding,dilation,groups):
    x=np.asarray(x);mask=np.asarray(mask)
    if x.ndim!=4 or mask.ndim!=4 or not np.isfinite(x).all() or not np.isfinite(mask).all():raise ValueError('nonfinite or shape')
    n,ic,ih,iw=x.shape;oc,ig,kh,kw=mask.shape
    def pair(v):return (v,v) if isinstance(v,int) else tuple(v)
    sh,sw=pair(stride);ph,pw=pair(padding);dh,dw=pair(dilation)
    if groups<=0 or ic!=ig*groups or oc%groups:raise ValueError('invalid groups')
    oh=(ih+2*ph-dh*(kh-1)-1)//sh+1;ow=(iw+2*pw-dw*(kw-1)-1)//sw+1
    if oh<=0 or ow<=0:raise ValueError('invalid geometry')
    total=0.0
    for ni in range(n):
      for o in range(oc):
       group=o//(oc//groups)
       for oy in range(oh):
        for ox in range(ow):
         for i in range(ig):
          for y in range(kh):
           for z in range(kw):
            yy=oy*sh-ph+y*dh;xx=ox*sw-pw+z*dw
            if 0<=yy<ih and 0<=xx<iw:total+=float(x[ni,group*ig+i,yy,xx])*float(mask[o,i,y,z])
    return total
