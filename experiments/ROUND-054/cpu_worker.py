"""CPU-only isolated real worker test with synthetic dataset and inert workload."""
import os,sys,json
from pathlib import Path
import worker
calls={'backend_calls':0}
def fake_objects(dataset,plan,out,models,guard,emit):calls['backend_calls']+=1;emit('synthetic_only',{'real_model_calls':0});return {'status':'SYNTHETIC_ONLY'}
def fake_screen(dataset,plan,out,models,guard):calls['backend_calls']+=1;return {'status':'SYNTHETIC_ONLY'}
if __name__=='__main__':
 fd=int(os.environ.pop('ROUND054_CONTROL_FD'));assert len(os.read(fd,33))==32;os.close(fd)
 try:worker.run(sys.argv[1],sys.argv[2],sys.argv[3],fake_objects if sys.argv[3]=='objects' else fake_screen,synthetic_data=os.environ['ROUND054_FAKE_DATA'],synthetic_sha=os.environ['ROUND054_FAKE_SHA'])
 finally:
  with (Path(sys.argv[1])/'synthetic_counts.json').open('x') as f:json.dump(calls,f)
