"""Synthetic CPU fixture: actual confined worker, inert object backend, never a real lock."""
import os,sys,json,hashlib,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2];spec=importlib.util.spec_from_file_location('round061_cpu_worker_adapter',R/'experiments/ROUND-060/worker.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
out,rid,stage=sys.argv[1:];fd=int(os.environ.pop('ROUND054_CONTROL_FD'));token=os.read(fd,33);os.close(fd);a=json.loads((Path(out)/'authorization.json').read_text());assert a['authorization']=='SYNTHETIC_TEST_ONLY' and hashlib.sha256(token).hexdigest()==a['control_token_sha256']
checks=json.loads((R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-002/object_contract.json').read_text())['required_checks']
def backend(dataset,plan,out,refs,guard,emit):
 for name in checks:
  if name!='data_isolation_4_workers':emit(name,{'fixture':'SYNTHETIC_ONLY','real_model_calls':0})
 return {'status':'SYNTHETIC_ONLY'}
w.run_confined(out,rid,stage,backend,synthetic_data=os.environ['ROUND061_FAKE_DATA'],synthetic_sha=w.sha(os.environ['ROUND061_FAKE_DATA']))
