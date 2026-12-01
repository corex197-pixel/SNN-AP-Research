"""CPU-only actual monitor layer selection and historical-evidence rejection tests."""
import sys,json,time,copy
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'experiments/ROUND-043'),str(ROOT/'vendor/UniSparse'),str(ROOT/'experiments/ROUND-014')]
from spikingjelly.activation_based import layer
from models.submodules.layers import SparseConv2d
from utils.utils import SOPMonitor
from evidence import verify
start=time.process_time();r={}
def record(k,f):
 try:r[k]={'passed':True,'actual':f()}
 except Exception as e:r[k]={'passed':False,'error':repr(e)}
def test_skip():
 net=torch.nn.Module();net.skip=['skip'];net.skip_conv=SparseConv2d(2,2,1);net.sparse=SparseConv2d(2,2,1);net.normal=layer.Conv2d(2,2,1,step_mode='m');m=SOPMonitor(net);names=m.monitored_layers;m.remove_hooks();assert names==['sparse','normal'];return {'selected':names,'skip_omitted':True,'model_forward_calls':0}
def test_evidence():
 c=json.loads((ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/preflight_contract.json').read_text());good=verify(c);bad=copy.deepcopy(c);bad['diagnostic_ledger_sha256']='0'*64
 try:verify(bad);raise AssertionError('tampered ledger accepted')
 except PermissionError:pass
 return {'bound':good,'tampered_ledger_rejected':True}
record('actual_monitor_skip_selection_without_forward',test_skip);record('historical_diagnostic_binding',test_evidence)
p=ROOT/'experiments/EXP-035/runs/EXP-035-INTEGRATION-005/cpu_extra_tests.json';out={'mode':'CPU_SYNTHETIC_ONLY','tests':r,'cpu_seconds_after_import':time.process_time()-start,'gpu_calls':0,'real_model_forward':0,'optimizer_updates':0};p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));sys.exit(0 if all(v['passed'] for v in r.values()) else 1)
