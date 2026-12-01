"""Test-only process calling real worker with an inert GPU boundary."""
import sys,json,os
import worker

def fake_gpu_boundary(dataset,run_id,guard,emit):
 assert len(dataset)==45000;emit('synthetic_gpu_boundary',{'synthetic':True,'real_model_calls':0,'actual_train_count':len(dataset)});return {'synthetic':True,'real_gpu_calls':0}
if __name__=='__main__':
 fd=int(os.environ.pop('ROUND038_CONTROL_FD'));assert len(os.read(fd,33))==32;os.close(fd);worker.run(sys.argv[1],sys.argv[2],fake_gpu_boundary)
