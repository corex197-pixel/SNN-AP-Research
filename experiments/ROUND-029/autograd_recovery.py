"""Additional CPU real-forward/autograd recovery equivalence, no formal model/data."""
import os,sys,tempfile,copy,json,time,resource
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);sys.path.insert(0,str(ROOT/'experiments/ROUND-029'))
import torch
import optimizer_recovery as helper
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
torch.set_num_threads(1);start=time.monotonic();c=resource.getrusage(resource.RUSAGE_SELF)
def setup():
 m=torch.nn.Linear(2,1,bias=True,dtype=torch.float64);m.weight.data.copy_(torch.tensor([[.3,-.2]],dtype=torch.float64));m.bias.data.copy_(torch.tensor([.1],dtype=torch.float64));o=torch.optim.SGD(m.parameters(),lr=.01,momentum=.9,weight_decay=0);s=torch.optim.lr_scheduler.CosineAnnealingLR(o,5);sc=torch.amp.GradScaler('cpu');return m,o,s,sc
def exact(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
 if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
 return type(a)==type(b) and a==b
x=torch.tensor([[1.,2.],[-.5,1.]],dtype=torch.float64);y=torch.tensor([[.3],[-.4]],dtype=torch.float64);m,o,s,sc=setup();o.zero_grad();((m(x)-y)**2).mean().backward();o.step();o.zero_grad();r,ro,rs,rc=setup()
with tempfile.TemporaryDirectory(prefix='exp031-autograd-') as temp:
 path=Path(temp)/'trusted.pth';torch.save({'model':m.state_dict(),'optimizer':o.state_dict(),'scheduler':s.state_dict(),'scaler':sc.state_dict()},path);helper.restore_from_trusted_disk(path,r,ro,rs,rc,m,o);initial_equal=exact(m.state_dict(),r.state_dict()) and exact(o.state_dict(),ro.state_dict());ro.zero_grad();o.zero_grad();pred_a=m(x);pred_b=r(x);loss_a=((pred_a-y)**2).mean();loss_b=((pred_b-y)**2).mean();loss_a.backward();loss_b.backward();gradient_exact=all(torch.equal(a.grad,b.grad) for a,b in zip(m.parameters(),r.parameters()));protected_m=copy.deepcopy(r.state_dict());protected_o=copy.deepcopy(ro.state_dict());o.step();protected=exact(protected_m,r.state_dict()) and exact(protected_o,ro.state_dict());ro.step();final_equal=exact(m.state_dict(),r.state_dict()) and exact(o.state_dict(),ro.state_dict()) and exact(s.state_dict(),rs.state_dict()) and exact(sc.state_dict(),rc.state_dict());result={'synthetic_input':x.tolist(),'synthetic_target':y.tolist(),'initial_model_optimizer_equal':initial_equal,'input_shared_by_value':True,'predictions_equal':torch.equal(pred_a,pred_b),'autograd_gradients_equal':gradient_exact,'restored_model_optimizer_unchanged_by_original_update':protected,'final_model_optimizer_scheduler_scaler_exact':final_equal,'loss_A':float(loss_a),'loss_B':float(loss_b),'cpu_self_seconds_after_import':resource.getrusage(resource.RUSAGE_SELF).ru_utime-c.ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime-c.ru_stime,'wall_seconds_after_import':time.monotonic()-start};Path('experiments/EXP-031/autograd_recovery.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result));assert all(result[k] for k in ['initial_model_optimizer_equal','predictions_equal','autograd_gradients_equal','restored_model_optimizer_unchanged_by_original_update','final_model_optimizer_scheduler_scaler_exact'])
