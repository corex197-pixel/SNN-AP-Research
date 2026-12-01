"""CPU fixture uses the actual confined worker and substitutes only model computation."""
import os,sys
import worker

def fake(rid,guard,config_sha,code_sha,train):
 assert len(train)==45000
 return {'boundary':'synthetic only','real_model_calls':0,'training_epochs':0,'actual_train_stage':worker.train_run.__code__.co_filename,'actual_training_engine':worker.train_run.__globals__['fit_group'].__code__.co_filename}
if __name__=='__main__':
 fd=int(os.environ.pop('ROUND045_CONTROL_FD'));assert len(os.read(fd,33))==32;os.close(fd);worker.run(sys.argv[1],sys.argv[2],fake)
