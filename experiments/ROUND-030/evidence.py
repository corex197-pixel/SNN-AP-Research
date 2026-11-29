"""Append-only unique evidence files; evidence never supplies contract expectations."""
import json,hashlib,os,output
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];E=ROOT/'experiments/EXP-032'
def dump(cid,groups,count,ids,shapes,metrics,source_sha,extra=None):
 p=output.path('evidence/'+cid+'.json');p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():raise FileExistsError('evidence cannot be overwritten: '+cid)
 x={'contract_id':cid,'target_groups':groups,'actual_sample_count':count,'actual_input_ids_sha256':ids,'tensor_shapes':shapes,'metrics':metrics,'source_manifest_sha256':source_sha,'actual_exit_code':0,'details':extra or {}};p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n');return x
