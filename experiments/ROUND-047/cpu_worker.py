"""CPU test only: real stage worker with isolated synthetic dataset and inert backend."""
import os,sys,json
from pathlib import Path
import worker
calls={'loader_constructions':0,'backend_calls':0};original_loader=worker.DataLoader
def counted_loader(*args,**kwargs):calls['loader_constructions']+=1;return original_loader(*args,**kwargs)
worker.DataLoader=counted_loader
def fake(dataset,out,emit):
 calls['backend_calls']+=1;emit('synthetic_boundary',{'real_model_calls':0,'real_validation_access':0});return {'synthetic':True}
if __name__=='__main__':
 fd=int(os.environ.pop('ROUND047_CONTROL_FD'));assert len(os.read(fd,33))==32;os.close(fd)
 try:worker.run(sys.argv[1],sys.argv[2],sys.argv[3],fake,synthetic_data=os.environ['ROUND047_FAKE_DATA'],synthetic_sha=os.environ['ROUND047_FAKE_SHA'])
 finally:
  with (Path(sys.argv[1])/'cpu_fixture_counters.json').open('x') as f:json.dump(calls,f)
