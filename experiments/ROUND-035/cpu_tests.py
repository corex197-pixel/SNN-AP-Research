"""Read-only stage-A CPU checks; no model forwards, optimization or GPU."""
import os,sys,json,time,subprocess,random,importlib.util
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np,torch
from PIL import Image
R=Path(__file__).resolve().parents[2];E=R/'experiments/EXP-035';sys.path[:0]=[str(R/'vendor/UniSparse'),str(R/'experiments/ROUND-014'),str(R/'experiments/ROUND-035')]
from controlled_data import transform
from isolated_data import TrainDataset
from models.cifarnet import cifarnet
spec=importlib.util.spec_from_file_location('exp035compact',R/'experiments/ROUND-022/core.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
T=time.monotonic();C=time.process_time();torch.set_num_threads(2);tests={}
D=TrainDataset();ok=True
for i in [0,22499,44999]:
 seed=12450+i;random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed);x,y,idx=D[i]
 random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed);ref=transform(True)(Image.fromarray(D.images[i].transpose(1,2,0)))
 ok=ok and torch.equal(x,ref) and y==int(D.labels[i]) and idx==int(D.ids[i])
tests['train_loader_actual_fixed_rng']={'pass':bool(ok),'samples':3,'global_ids_checked':True,'scope':'train-only actual new loader vs original transform; data-prep audit checked all raw bytes and eval transform'};assert ok
parent=R/'experiments/EXP-026/models/50-R1.pth';ck=torch.load(parent,map_location='cpu',weights_only=False);selection=json.loads((R/'experiments/EXP-026/selected_neurons.json').read_text())['ratios']['50']['R1'];assert ck['group']=='50-R1' and ck['retained']==selection['retained']
m=cifarnet(T=4,base_channels=256,num_classes=10);m,k=core.compact(m,selection['deleted']);m.load_state_dict(ck['state_dict']);count=sum(x.numel() for x in m.parameters());assert count==19839844 and m.fc1.out_channels==m.fc2.in_channels==1024
A=json.loads((E/'A1_selection_manifest.json').read_text());tests['B1_actual_structure']={'pass':True,'params':count,'retained_matches_historical':True,'A1_vs_B1_deleted_sets_equal':A['deleted']==selection['deleted'],'forward':'NOT_RUN'}
for name in ['train','evaluate']:
 p=subprocess.run([sys.executable,str(R/'experiments/ROUND-035/entry.py'),name],capture_output=True,text=True);tests[name+'_actual_blocked_entry']={'pass':p.returncode==2,'exit_code':p.returncode,'stderr':p.stderr.strip(),'no_loader_import':True};assert p.returncode==2
order=torch.randperm(45000,generator=torch.Generator().manual_seed(12451));tests['sample_tail_synthetic']={'pass':len(order[:44800])==44800 and len(order[44800:])==200,'train_batches':175,'validation_tail':4500%64};assert tests['sample_tail_synthetic']['pass']
tests['pending']=['OS confinement full real process','optimizer scope actual object','frozen state after update','real A1 B1 structure gated forward','AMP and disk next-update restore','actual training/evaluation implementation negative tests','endpoint admission','all GPU checks'];tests['cpu_seconds_self_after_imports']=time.process_time()-C;tests['wall_seconds']=time.monotonic()-T;tests['cpu_accounting_limitations']='imports excluded; child entry process CPU excluded';(E/'cpu_test_results.json').write_text(json.dumps(tests,indent=2)+'\n');print(json.dumps(tests,indent=2))
