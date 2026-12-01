"""EXP-035 fixed model loading without invoking model forwards."""
import os,sys,json,hashlib,importlib.util
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'vendor/UniSparse'),str(ROOT/'experiments/ROUND-022')]
import torch
from models.cifarnet import cifarnet
spec=importlib.util.spec_from_file_location('exp035_compact',ROOT/'experiments/ROUND-022/core.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
FILES={'A0':('experiments/EXP-018/runs/EXP-018-CONTINUE-001/U0/epoch-300.pth','be8d16ba6580ee069fae964686c6989fd737fcbdb369da238c12e68deb6a013f'),'B0':('experiments/EXP-018/runs/EXP-018-CONTINUE-001/U2/epoch-300.pth','19b1312cbaae49ad95a7d001270c4357d7ea23b2584d19698b0084b3da4b094f'),'A1':('experiments/EXP-035/models/A1.pth','5105f95524fa50e5a58b1d0b6ffbf64306ecda688ab4fed5a2a063e4642d8f92'),'B1':('experiments/EXP-026/models/50-R1.pth','21ad97345e5e738417dd4d0d43439e4cf437c8d171fc4a7acdeec5f827200c3c')}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def load(name):
 if name not in FILES:raise ValueError('unsupported model identity')
 path,expected=FILES[name];p=ROOT/path
 if sha(p)!=expected:raise ValueError('fixed checkpoint identity mismatch')
 ck=torch.load(p,map_location='cpu',weights_only=False);m=cifarnet(T=4,base_channels=256,num_classes=10)
 if name in ('A0','B0'):
  if ck.get('group')!=('U0' if name=='A0' else 'U2') or ck.get('epoch')!=300:raise ValueError('parent epoch or group mismatch')
  m.load_state_dict(ck['model']);target=36720484
 else:
  selected=json.loads((ROOT/('experiments/EXP-035/A1_selection_manifest.json' if name=='A1' else 'experiments/EXP-026/selected_neurons.json')).read_text())
  if name=='B1':selected=selected['ratios']['50']['R1']
  parent=FILES['A0' if name=='A1' else 'B0'][1]
  if ck.get('parent_sha256')!=parent or ck.get('group')!=('A1' if name=='A1' else '50-R1'):raise ValueError('parent provenance mismatch')
  m,keep=core.compact(m,selected['deleted'])
  if keep.tolist()!=selected['retained'] or ck['retained']!=selected['retained']:raise ValueError('retained identity mismatch')
  m.load_state_dict(ck['state_dict']);target=19839844
 count=sum(p.numel() for p in m.parameters())
 if count!=target or (name in ('A1','B1') and (m.fc1.in_channels,m.fc1.out_channels,m.fc2.in_channels,m.fc2.out_channels)!=(16384,1024,1024,100)):raise ValueError('structure identity mismatch')
 m.eval();return m,{'group':name,'path':str(p),'sha256':expected,'parameters':count,'epoch':300 if name in ('A0','B0') else None}


def load_endpoint(group,manifest):
 if group not in ('A2','B2','B3') or set(manifest)!=set(('A2','B2','B3')):raise ValueError('missing fixed endpoints')
 base='A1' if group=='A2' else 'B1';item=manifest[group];path=Path(item['path'])
 if digest_endpoint(path)!=item['sha256']:raise ValueError('endpoint hash mismatch')
 ck=torch.load(path,map_location='cpu',weights_only=False)
 if ck.get('group')!=group or ck.get('epoch')!=5 or ck.get('parent_sha256')!=FILES[base][1]:raise ValueError('endpoint identity mismatch')
 m,metadata=load(base);m.load_state_dict(ck['model']);m.eval()
 return m,{'group':group,'path':str(path),'sha256':item['sha256'],'parent_sha256':FILES[base][1],'parameters':sum(p.numel() for p in m.parameters()),'epoch':5}
def digest_endpoint(path):return sha(path)
