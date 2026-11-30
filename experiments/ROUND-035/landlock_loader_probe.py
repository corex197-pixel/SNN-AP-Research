"""Restricted actual train-only loader and fork inheritance, no model forward."""
import os,sys,json,ctypes,time,traceback,encodings.cp437
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'vendor/UniSparse'),str(R/'experiments/ROUND-014'),str(R/'experiments/ROUND-035')]
from isolated_data import TrainDataset,TRAIN
import landlock_probe as L
start=time.process_time();r,w=os.pipe();pid=os.fork()
if pid==0:
 os.close(r)
 try:
  prior=L.run();assert prior['kernel_enforced_probe_passed'];dataset=TrainDataset();assert len(dataset)==45000; a,b=os.pipe();p=os.fork()
  if p==0:
   os.close(a)
   try:
    f=os.open(R/'experiments/EXP-035/data/validation.npz',os.O_RDONLY);os.close(f);q='unexpected_allowed'
   except OSError as e:q='errno_'+str(e.errno)
   os.write(b,q.encode());os.close(b);os._exit(0)
  os.close(b);q=os.read(a,100).decode();os.waitpid(p,0);out={'actual_train_dataset_constructed':True,'sample_count':len(dataset),'validation_open_in_forked_worker':q,'worker_inherited_denial':q=='errno_13','no_image_transform_or_model_forward':True,'scope':'isolated loader probe after imports; not real training entry or verified torch DataLoader workers'}
 except Exception as e:out={'error':repr(e),'traceback':traceback.format_exc(),'actual_train_dataset_constructed':False}
 os.write(w,json.dumps(out).encode());os.close(w);os._exit(0)
os.close(w);result=json.loads(os.read(r,4096));_,st=os.waitpid(pid,0);result['child_exit_status']=os.waitstatus_to_exitcode(st);result['parent_cpu_only']=time.process_time()-start;(R/'experiments/EXP-035/landlock_loader_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
