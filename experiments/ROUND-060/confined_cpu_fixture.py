"""Run actual confined worker control flow on synthetic bytes and inert backend only."""
import json,sys,os,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2];spec=importlib.util.spec_from_file_location('round060_fixture_worker',R/'experiments/ROUND-060/worker.py');w=importlib.util.module_from_spec(spec);spec.loader.exec_module(w)
def backend(dataset,plan,out,refs,guard,emit):
 emit('synthetic_only',{'synthetic':True,'real_model_calls':0});return {'status':'SYNTHETIC_ONLY'}
out,rid,data=sys.argv[1:];w.run_confined(out,rid,'objects',backend,synthetic_data=data,synthetic_sha=w.sha(data))
