import sys,json,resource,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments/ROUND-053'),str(R/'experiments/ROUND-037'),str(R/'vendor/UniSparse')]
import torch
from candidate_loader import load_c1
b=R/'experiments/EXP-036';start=resource.getrusage(resource.RUSAGE_SELF);t=time.monotonic();torch.set_num_threads(2);m=json.loads((b/'C1_manifest.json').read_text());model,audit=load_c1(b/'models/C1.pth',m['candidate_sha256']);end=resource.getrusage(resource.RUSAGE_SELF);out={'load_passed':True,'candidate_sha256':m['candidate_sha256'],'slice_audit':audit,'real_model_forward':0,'gpu_calls':0,'cpu_seconds':end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime,'wall_seconds':time.monotonic()-t}
with (b/'cpu_c1_loader_test.json').open('x') as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out))
