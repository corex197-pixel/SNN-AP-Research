"""Targeted synthetic CPU checks; never run real model/data/GPU."""
import os,sys,json,resource,time,subprocess,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments/ROUND-054'),str(R/'experiments/ROUND-058'),str(R/'experiments/ROUND-053'),str(R/'experiments/ROUND-043'),str(R/'experiments/ROUND-037'),str(R/'experiments/ROUND-014'),str(R/'vendor/UniSparse')]
import torch
spec=importlib.util.spec_from_file_location('round058_diag_test',R/'experiments/ROUND-058/diagnostic.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)
torch.set_num_threads(1);start=resource.getrusage(resource.RUSAGE_SELF);t=time.monotonic();checks=[]
def run(n,f):
 try:checks.append({'name':n,'passed':True,'actual':f()})
 except Exception as e:checks.append({'name':n,'passed':False,'error':repr(e)})
def lif():
 x=torch.tensor([[2.0],[0.0],[1.0],[1.5]]);h,s=d.lif_reference(x);assert h[:,0].tolist()==[1.,0.,.5,1.] and s[:,0].tolist()==[True,False,False,True];return {'expected_reference_sequence':True,'synthetic':True}
def metrics():
 a=torch.tensor([0.,1.]);b=torch.tensor([0.,1.1]);q=d.compare(a,b);assert q['nonzero_count']==1 and abs(q['max_abs']-.1)<1e-6;assert d.compare(torch.tensor([float('nan')]),a[:1])['status']=='NONFINITE';assert d.compare(a,b[:1])['status']=='SHAPE_MISMATCH';return {'finite_nonfinite_shape':True}
def worker_denied():
 env=os.environ.copy();env.pop('ROUND058_CONTROL_FD',None);p=subprocess.run([sys.executable,str(R/'experiments/ROUND-058/worker.py'),'/tmp/not-a-run','EXP-036-DIAG-999'],env=env,capture_output=True,text=True,timeout=20);assert p.returncode!=0 and 'supervisor authorization required' in p.stderr;return {'direct_worker_rejected':True,'exit_code':p.returncode}
def frozen():
 row=json.loads((R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001/C1-batch-01.json').read_text());assert d.CONTRACT['sample_ids']==row['ids'] and len(row['ids'])==64 and d.CONTRACT['original_tolerance']==1e-5 and d.CONTRACT['pulse_mismatches_required']==0;return {'failed_sample_identity':True,'threshold_unchanged':True}
for n,f in [('reference_lif',lif),('finite_and_shape',metrics),('direct_worker_denied',worker_denied),('fixed_failed_batch',frozen)]:run(n,f)
end=resource.getrusage(resource.RUSAGE_SELF);v={'mode':'SYNTHETIC_CPU_ONLY','checks':checks,'all_passed':all(x['passed'] for x in checks),'real_model_forward':0,'real_image_reads':0,'gpu_calls':0,'cpu_seconds_self':end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime,'wall_seconds':time.monotonic()-t,'limitations':'does not execute real production worker, Landlock chain, supervisor remote authorization, GPU workload or model forwards; child process CPU excluded'};p=R/'experiments/EXP-036/runs/EXP-036-DIAG-PREP-001/cpu_tests_v2.json'
with p.open('x') as f:json.dump(v,f,indent=2);f.write('\n')
print(json.dumps(v));sys.exit(0 if v['all_passed'] else 1)
