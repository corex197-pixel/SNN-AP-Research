"""CPU-only fixture through the real restricted worker and training DataLoader."""
import os,sys,json
from pathlib import Path
import worker

def fixture(train,out,guard):
    return {'synthetic_only':True,'real_model_calls':0}

if __name__=='__main__':
    fd=int(os.environ.pop('ROUND040_CONTROL_FD'));os.read(fd,33);os.close(fd)
    worker.run(sys.argv[1],sys.argv[2],fixture)
