"""Restore a physically compact candidate without invoking its forward."""
from pathlib import Path
import torch
from compact import compact,verify
from model_loader import load,sha

def load_c1(path,expected_sha):
 if sha(path)!=expected_sha:raise ValueError('candidate checkpoint hash mismatch')
 ck=torch.load(path,map_location='cpu',weights_only=False);parent,identity=load('B1')
 if ck['group']!='C1' or ck['parent_sha256']!=identity['sha256']:raise ValueError('candidate parent identity mismatch')
 model,keep,inputs=compact(parent,ck['deleted'])
 if keep.tolist()!=ck['retained'] or inputs.tolist()!=ck['fc1_input_indices']:raise ValueError('candidate index identity mismatch')
 model.load_state_dict(ck['state_dict']);audit=verify(parent,model,keep,inputs)
 if not audit['passed']:raise ValueError('restored candidate differs from exact parent slices')
 return model,audit
