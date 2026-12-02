"""CPU-only child testing actual Landlock read scope using existing fixed metadata."""
import os,json,sys,importlib.util,tempfile
from pathlib import Path
R=Path(__file__).resolve().parents[2];spec=importlib.util.spec_from_file_location('round060_landlock_worker',R/'experiments/ROUND-060/worker.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
files=w.install_narrow_read_permissions()
with tempfile.TemporaryDirectory(prefix='round060-landlock-') as tmp:
 result=w.production.restrict('endpoint',[],[Path(tmp)])
 read=[]
 for p in files:
  with p.open('rb') as f:f.read(1)
  read.append(p.name)
 blocked=[]
 for p in [w.C2DIR/'C1-batch-00.json',*w.production.protected('endpoint')]:
  try:
   fd=os.open(p,os.O_RDONLY);os.close(fd);raise AssertionError('unexpected readable path')
  except PermissionError as e:blocked.append({'path':str(p),'errno':e.errno})
 print(json.dumps({'mode':'SYNTHETIC_CPU_LANDLOCK_READ_ONLY','allowed_names':read,'denied':blocked,'abi':result['abi'],'scope':result['scope'],'no_real_images_read':True,'no_model_forward':True,'no_gpu':True}))
