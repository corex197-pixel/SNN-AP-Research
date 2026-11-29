"""EXP-031 CPU-only synthetic recovery and read-only historical evidence analysis."""
import os,sys,json,hashlib,csv,tempfile,copy,subprocess,resource,time,platform,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT);sys.path.insert(0,str(ROOT/'experiments/ROUND-029'))
import torch
import optimizer_recovery as recovery,output_guard
E=ROOT/'experiments/EXP-031';torch.set_num_threads(1)
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
def dump(name,obj): (E/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def csvwrite(name,rows):
 with (E/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
def exact(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
 if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
 if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
 return type(a)==type(b) and a==b
def storage(t):return {'data_ptr':t.untyped_storage().data_ptr(),'storage_offset':t.storage_offset(),'shape':list(t.shape),'dtype':str(t.dtype),'values':t.tolist()}
def setup(value):
 m=torch.nn.Linear(2,1,bias=False,dtype=torch.float64);m.weight.data.copy_(value)
 o=torch.optim.SGD(m.parameters(),lr=.01,momentum=.9,weight_decay=0,dampening=0,nesterov=False);s=torch.optim.lr_scheduler.CosineAnnealingLR(o,T_max=5);sc=torch.amp.GradScaler('cpu');return m,o,s,sc
def run():
 start=time.monotonic();c0=resource.getrusage(resource.RUSAGE_SELF);g1=torch.tensor([[2.,-1.]],dtype=torch.float64);g2=torch.tensor([[3.,4.]],dtype=torch.float64);initial=torch.tensor([[1.,-2.]],dtype=torch.float64);out={};rows=[];storage_rows=[]
 for mode in ['direct','deepcopy','disk']:
  m,o,s,sc=setup(initial);p=m.weight;p.grad=g1.clone();o.step();o.zero_grad(set_to_none=True)
  checkpoint={'model':m.state_dict(),'optimizer':o.state_dict(),'scheduler':s.state_dict(),'scaler':sc.state_dict()};r,ro,rs,rc=setup(torch.zeros_like(initial))
  with tempfile.TemporaryDirectory(prefix='exp031-') as temp:
   path=Path(temp)/'checkpoint.pth'
   if mode=='disk':torch.save(checkpoint,path);recovery.restore_from_trusted_disk(path,r,ro,rs,rc,m,o)
   else:
    loaded=checkpoint if mode=='direct' else copy.deepcopy(checkpoint);r.load_state_dict(loaded['model']);ro.load_state_dict(loaded['optimizer']);rs.load_state_dict(loaded['scheduler']);rc.load_state_dict(loaded['scaler'])
   z=ro.state[r.weight]['momentum_buffer'];v=o.state[p]['momentum_buffer'];original_initial=p.detach().clone();resumed_initial=r.weight.detach().clone();v_initial=v.clone();z_initial=z.clone();storage_a=storage(v);storage_b=storage(z);shared=recovery.storage_key(v)==recovery.storage_key(z);before_model=copy.deepcopy(r.state_dict());before_opt=copy.deepcopy(ro.state_dict());p.grad=g2.clone();o.step();after_a=v.clone();before_b=z.clone();preserved_model=exact(before_model,r.state_dict());preserved_opt=exact(before_opt,ro.state_dict());r.weight.grad=g2.clone();grad_same=torch.equal(p.grad,r.weight.grad);ro.step();theta_a=p.detach().clone();theta_b=r.weight.detach().clone();va=v.clone();vb=z.clone();difference=float((theta_a-theta_b).abs().max());equal=exact(m.state_dict(),r.state_dict()) and exact(o.state_dict(),ro.state_dict()) and exact(s.state_dict(),rs.state_dict()) and exact(sc.state_dict(),rc.state_dict())
   expected_va=.9*v_initial+g2;expected_vb=.9*expected_va+g2 if mode=='direct' and shared else expected_va;expected_a=original_initial-.01*expected_va;expected_b=resumed_initial-.01*expected_vb;analytic_delta=-.01*.9*((.9-1)*v_initial+g2) if shared else torch.zeros_like(v_initial);analytic_error=max(float((theta_a-expected_a).abs().max()),float((theta_b-expected_b).abs().max()),float(((theta_b-theta_a)-analytic_delta).abs().max()));d={'initial_parameter':initial.tolist(),'gradient_first':g1.tolist(),'gradient_next':g2.tolist(),'parameter_at_restore_A':original_initial.tolist(),'parameter_at_restore_B':resumed_initial.tolist(),'A_storage_at_restore':storage_a,'B_storage_at_restore':storage_b,'shared_storage':shared,'momentum_initial_A':v_initial.tolist(),'momentum_initial_B':z_initial.tolist(),'momentum_A_after_first_branch':after_a.tolist(),'momentum_B_after_first_branch_before_update':before_b.tolist(),'restored_model_unchanged_by_first_branch':preserved_model,'restored_optimizer_unchanged_by_first_branch':preserved_opt,'identical_gradients':grad_same,'final_parameter_A':theta_a.tolist(),'final_parameter_B':theta_b.tolist(),'final_momentum_A':va.tolist(),'final_momentum_B':vb.tolist(),'max_parameter_abs_difference':difference,'all_states_exact_after_step':equal,'analytic_expected_A':expected_a.tolist(),'analytic_expected_B':expected_b.tolist(),'analytic_parameter_difference_B_minus_A':analytic_delta.tolist(),'analytic_max_error':analytic_error};out[mode]=d;rows.append({'mode':mode,'shared_storage':shared,'restored_optimizer_unchanged':preserved_opt,'gradients_identical':grad_same,'parameter_max_abs_difference':difference,'all_states_exact_after_step':equal,'analytic_max_error':analytic_error});storage_rows.append({'mode':mode,'A_data_ptr':storage_a['data_ptr'],'B_data_ptr':storage_b['data_ptr'],'A_offset':storage_a['storage_offset'],'B_offset':storage_b['storage_offset'],'shape':str(storage_a['shape']),'dtype':storage_a['dtype'],'shared':shared})
  assert analytic_error < 1e-14
  if mode in ('disk','deepcopy'):assert not shared and preserved_model and preserved_opt and grad_same and equal and difference==0
 dump('cpu_alias_reproduction.json',out);csvwrite('cpu_recovery_comparison.csv',rows);csvwrite('optimizer_storage_audit.csv',storage_rows);dump('sgd_analytic_reference.json',{'formula_v_next':'mu*v+g','formula_theta_next':'theta-lr*v_next','shared_B_minus_A':'-lr*mu*((mu-1)*v+g)','mode_results':{k:{z:v[z] for z in ('analytic_expected_A','analytic_expected_B','analytic_parameter_difference_B_minus_A','analytic_max_error')} for k,v in out.items()}})
 # Read real checkpoints only after validating every complete-file hash.
 manifest=json.loads((ROOT/'experiments/EXP-030/raw_artifact_manifest.json').read_text());historical=[]
 for g in ['K0','K1','K2','K3','M6']:
  objects={}
  for name in ['original','restored','continuous','resumed']:
   p=ROOT/'experiments/EXP-030/models/evidence'/g/(name+'.pth');key=str(p.relative_to(ROOT));assert p.is_file() and sha(p)==manifest[key]['sha256'],key;objects[name]=torch.load(p,map_location='cpu',weights_only=False)
  orig,rest,cont,res=(objects[k] for k in ['original','restored','continuous','resumed']);r=[]
  for i,param in enumerate(['fc2.weight','fc2.bias']):
   v0=orig['optimizer']['state'][i]['momentum_buffer'];vr=rest['optimizer']['state'][i]['momentum_buffer'];va=cont['optimizer']['state'][i]['momentum_buffer'];vb=res['optimizer']['state'][i]['momentum_buffer'];pa=cont['model'][param];pb=res['model'][param];p0=orig['model'][param];lr=cont['optimizer']['param_groups'][0]['lr'];expected=-lr*(vb.double()-va.double());delta=pb.double()-pa.double();r.append({'parameter':param,'original_restored_momentum_equal':torch.equal(v0,vr),'continuous_resumed_momentum_equal':torch.equal(va,vb),'final_momentum_max_abs_difference':float((va-vb).abs().max()),'final_parameter_max_abs_difference':float((pb-pa).abs().max()),'parameter_difference_vs_momentum_formula_max_error':float((delta-expected).abs().max()),'starting_parameter_equal':torch.equal(p0,rest['model'][param]),'lr':lr})
  historical.append({'group':g,'checkpoint_sha256_verified':True,'tensors':r,'actual_next_gradient_recorded':False,'original_gradient_is_next_gradient':None})
 dump('historical_checkpoint_diagnosis.json',{'groups':historical,'GPU_alias_root_cause':'UNCONFIRMED','storage_address_on_original_GPU':'NOT_RECORDED','next_update_gradient':'NOT_RECORDED; initial stored gradient not substituted','scope':'read-only CPU analysis'})
 # Actual file operations use a temporary output root; protected paths remain read-only.
 with tempfile.TemporaryDirectory(prefix='exp031-output-') as d:
  root=Path(d);good=output_guard.write_bytes(root,'safe/result.json',b'{"ok":true}\n');results=[{'test':'normal','passed':good.read_bytes()==b'{"ok":true}\n'}]
  for label,base,rel in [('reject_EXP029',ROOT/'experiments/EXP-029','forbidden.json'),('reject_EXP030',ROOT/'experiments/EXP-030','forbidden.json'),('reject_traversal',root,'../escape.json')]:
   rejected=False
   try:output_guard.write_bytes(base,rel,b'FORBIDDEN')
   except (ValueError,FileExistsError):rejected=True
   results.append({'test':label,'passed':rejected})
  (root/'historical_link').symlink_to(ROOT/'experiments/EXP-029',target_is_directory=True)
  rejected=False
  try:output_guard.write_bytes(root,'historical_link/forbidden.json',b'FORBIDDEN')
  except (ValueError,FileExistsError):rejected=True
  results.append({'test':'reject_historical_symlink','passed':rejected});results.append({'test':'no_escape_file','passed':not (root.parent/'escape.json').exists()});assert all(x['passed'] for x in results)
 dump('output_path_tests.json',{'tests':results,'scope':'fresh temporary directory; historical directory hashes separately audited','result':'PASSED'})
 # CLI is checked as an actual subprocess; there is no formal callback.
 entries=[]
 for kind in ['training','evaluation']:
  r=subprocess.run([sys.executable,'experiments/ROUND-028/formal_entry.py',kind],env={**os.environ,'CUDA_VISIBLE_DEVICES':''},text=True,capture_output=True);entries.append({'kind':kind,'exit_code':r.returncode,'stderr':r.stderr,'refused':r.returncode!=0 and 'PermissionError' in r.stderr})
 dump('formal_entry_cpu_tests.json',{'tests':entries,'actual_cli_refuses':all(x['refused'] for x in entries),'limitations':'No authentication system or formal-action callback was enabled'});assert all(x['refused'] for x in entries)
 c1=resource.getrusage(resource.RUSAGE_SELF);ch=resource.getrusage(resource.RUSAGE_CHILDREN);dump('cpu_test_resource.json',{'wall_seconds_after_import':time.monotonic()-start,'self_cpu_seconds_after_import':c1.ru_utime-c0.ru_utime+c1.ru_stime-c0.ru_stime,'child_cpu_seconds':ch.ru_utime+ch.ru_stime,'gpu_seconds':0,'accounting_scope':'import and preparation outside this timer excluded'});(E/'environment.txt').write_text('Python: '+sys.version+'\nPyTorch: '+torch.__version__+'\nPlatform: '+platform.platform()+'\nCUDA_VISIBLE_DEVICES empty; no GPU initialization requested.\n');print('COMPLETE',json.dumps(rows),flush=True)
if __name__=='__main__':
 try:run()
 except BaseException as e:dump('failure.json',{'error':repr(e),'traceback':traceback.format_exc()});traceback.print_exc();raise
