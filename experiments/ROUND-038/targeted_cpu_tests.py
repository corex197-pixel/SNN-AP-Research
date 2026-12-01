"""Synthetic CPU checks: no real model forward, optimizer step or GPU."""
import os,json,random,tempfile,time,copy,warnings
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,torch
from recovery_utils import capture_rng,restore_rng,exact,require_frozen,overflow_result
from finalizer import validate
R=Path(__file__).resolve().parents[2];O=R/'experiments/EXP-035/runs/EXP-035-INTEGRATION-004';start=time.process_time();tests={}
random.seed(71);np.random.seed(72);torch.manual_seed(73);saved_rng=capture_rng(include_cuda=False)
with tempfile.TemporaryDirectory(prefix='exp035-rng-',dir='/tmp') as temp:
 path=Path(temp)/'state.pt';torch.save({'rng':saved_rng},path);random.random();np.random.rand();torch.rand(1);loaded=torch.load(path,map_location='cpu',weights_only=False)['rng'];assert exact(saved_rng,loaded);restore_rng(saved_rng);expected=(random.random(),np.random.rand(),torch.rand(3));restore_rng(loaded);actual=(random.random(),np.random.rand(),torch.rand(3));assert exact(expected,actual)
 # Real CPU scheduler objects, without optimizer.step or model forwards.
 q=torch.nn.Parameter(torch.tensor([1.]));op=torch.optim.SGD([q],lr=.01,momentum=.9);sch=torch.optim.lr_scheduler.CosineAnnealingLR(op,5)
 with warnings.catch_warnings():warnings.simplefilter('ignore');sch.step()
 assert sch.last_epoch==1 and op.param_groups[0]['lr']<.01;path2=Path(temp)/'scheduler.pt';torch.save({'optimizer':op.state_dict(),'scheduler':sch.state_dict()},path2);disk=torch.load(path2,map_location='cpu',weights_only=False);r=torch.nn.Parameter(torch.tensor([1.]));op2=torch.optim.SGD([r],lr=.01,momentum=.9);sch2=torch.optim.lr_scheduler.CosineAnnealingLR(op2,5);op2.load_state_dict(disk['optimizer']);sch2.load_state_dict(disk['scheduler']);assert exact(sch.state_dict(),sch2.state_dict()) and sch2.last_epoch==1
 with warnings.catch_warnings():warnings.simplefilter('ignore');sch.step();sch2.step()
 assert exact(sch.state_dict(),sch2.state_dict()) and op.param_groups[0]['lr']==op2.param_groups[0]['lr'] and torch.equal(q,r)
tests['disk_rng']={'passed':True,'scope':'Python NumPy CPU Torch disk states and next draws; CUDA pending','disk_state_exact':True,'next_draw_exact':True};tests['scheduler']={'passed':True,'saved_epoch':1,'continued_epoch':2,'optimizer_step_calls':0,'parameters_unchanged':True}
pass_overflow=overflow_result(True,True,65536.,32768.,.5);fail_overflow=overflow_result(True,True,65536.,64000.,.5);assert pass_overflow['passed'] and not fail_overflow['passed'];tests['amp_overflow']={'passed':True,'scope':'synthetic result logic only; actual GradScaler GPU test pending','valid':pass_overflow,'bad_scale_rejected':True}
state={'fc2.weight':torch.tensor([1.]),'backbone':torch.tensor([2.]),'fc1.threshold':torch.tensor([.2])};new={k:v.clone() for k,v in state.items()};new['fc2.weight']+=1;assert not require_frozen(state,new,'A2','synthetic')['non_target_differences'];bad={k:v.clone() for k,v in new.items()};bad['backbone']+=1
try:require_frozen(state,bad,'A2','synthetic');raise AssertionError('frozen mutation accepted')
except AssertionError as e:assert 'state protection' in str(e)
bad={k:v.clone() for k,v in new.items()};bad['fc1.threshold']+=1
try:require_frozen(state,bad,'B3','synthetic');raise AssertionError('threshold mutation accepted')
except AssertionError as e:assert 'state protection' in str(e)
tests['freeze']={'passed':True,'fc2_allowed':True,'non_target_mutation_rejected':True,'B3_threshold_mutation_rejected':True}
contract={'checks':['one','two']};auth={'authorization':'interactive exact challenge','gpu_cap':10,'cpu_cap':20};records=[{'name':n,'status':'PASSED','exit_code':0,'actual':{'synthetic':True}} for n in contract['checks']];p={'source':'real_GPU_object_preflight','formal_training_authorized':False,'valid_training_admission':False,'preflight_authorization':auth,'actual_checks':records,'required_checks':contract['checks']};b={'stage':'FINISHED','exit_code':0,'timeout':None,'gpu_wall_seconds':2,'measured_cpu_seconds':3};r={'backend':'run','records':records};assert validate(p,r,b,auth,contract)
for change in ['failed_exit','timeout','overrun','missing_check']:
 pp=copy.deepcopy(p);bb=copy.deepcopy(b)
 if change=='failed_exit':bb['exit_code']=1
 if change=='timeout':bb['timeout']='gpu_wall'
 if change=='overrun':bb['gpu_wall_seconds']=11
 if change=='missing_check':pp['actual_checks'].pop()
 try:validate(pp,r,bb,auth,contract);raise AssertionError(change+' accepted')
 except ValueError:pass
tests['candidate']={'passed':True,'synthetic_success_path':True,'failed_exit_timeout_overrun_missing_check_rejected':True,'real_training_authorization_created':False}
result={'mode':'targeted_synthetic_CPU_only','tests':tests,'cpu_seconds_after_imports':time.process_time()-start,'model_forward_calls':0,'optimizer_step_calls':0,'gpu_calls':0};(O/'targeted_cpu_tests.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
