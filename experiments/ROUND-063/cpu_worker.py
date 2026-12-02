"""Synthetic restricted screen worker used only by CPU supervisor tests."""
import os,sys,json,hashlib,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2];spec=importlib.util.spec_from_file_location('r063_cpu_worker',R/'experiments/ROUND-060/worker.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w);out,rid,stage=sys.argv[1:];fd=int(os.environ.pop('ROUND054_CONTROL_FD'));token=os.read(fd,33);os.close(fd);a=json.loads((Path(out)/'authorization.json').read_text());assert a['authorization']=='SYNTHETIC_TEST_ONLY' and a['scope']=='EXP-036 screen' and hashlib.sha256(token).hexdigest()==a['control_token_sha256']
def backend(dataset,plan,out,objects,guard):return {'status':'SYNTHETIC_ONLY','real_model_calls':0}
w.run_confined(out,rid,stage,backend,synthetic_data=os.environ['ROUND063_FAKE_DATA'],synthetic_sha=w.sha(os.environ['ROUND063_FAKE_DATA']))
