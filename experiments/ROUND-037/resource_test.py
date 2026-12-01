"""Synthetic local ledger test. Does not start any GPU stage."""
import json,tempfile
from pathlib import Path
from resource_guard import Budget
with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
 p=Path(tmp)/'ledger.json';p.write_text(json.dumps({'cpu_used':5,'cpu_cap':100,'gpu_wall_used':7,'gpu_wall_cap':100,'active_stage':None}));b=Budget(p);b.begin('synthetic');b.finish('test_only');data=json.loads(p.read_text());assert data['cpu_used']>=5 and data['gpu_wall_used']>=7 and data['history'][0]['name']=='synthetic'
 data['active_stage']={'name':'interrupted'};p.write_text(json.dumps(data))
 try:Budget(p);raise AssertionError('interrupted state accepted')
 except RuntimeError:pass
print('synthetic budget: prior retained, interrupted state rejects')
