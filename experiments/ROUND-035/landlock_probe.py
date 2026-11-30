"""One-way kernel access isolation probe in a child; never reads image contents."""
import ctypes,os,json,errno,time
from pathlib import Path
P=Path(__file__).resolve().parents[1]/'EXP-035';DATA=P/'data';raw=Path('/home/hym/dataset/cifar10/cifar-10-batches-py/data_batch_1')
READ_FILE=1<<2;READ_DIR=1<<3;lib=ctypes.CDLL(None,use_errno=True)
class Ruleset(ctypes.Structure):_fields_=[('handled_access_fs',ctypes.c_uint64)]
class PathRule(ctypes.Structure):_fields_=[('allowed_access',ctypes.c_uint64),('parent_fd',ctypes.c_int)]
def sc(n,*args):
 r=lib.syscall(n,*args)
 if r<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
 return r
def run():
 abi=sc(444,0,0,1);rule=Ruleset(READ_FILE|READ_DIR);fd=sc(444,ctypes.byref(rule),ctypes.sizeof(rule),0);itemfd=os.open(DATA/'train.npz',getattr(os,'O_PATH',0o10000000)|os.O_CLOEXEC);path=PathRule(READ_FILE,itemfd);sc(445,fd,1,ctypes.byref(path),0)
 if lib.prctl(38,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'PR_SET_NO_NEW_PRIVS')
 sc(446,fd,0);os.close(fd);os.close(itemfd);observed={}
 for name,p in [('train',DATA/'train.npz'),('validation',DATA/'validation.npz'),('diagnostic',DATA/'diagnostic.npz'),('raw_mixed',raw)]:
  try:
   f=os.open(p,os.O_RDONLY);os.close(f);observed[name]='open_allowed'
  except OSError as e:observed[name]=f'errno_{e.errno}'
 return {'landlock_abi':abi,'child_uid':os.getuid(),'open_results':observed,'kernel_enforced_probe_passed':observed=={'train':'open_allowed','validation':'errno_13','diagnostic':'errno_13','raw_mixed':'errno_13'},'scope':'probe child after irreversible restriction; no actual training process or entire runtime policy tested','same_uid_unrestricted_parent_can_read_all':True,'full_training_entry_isolation':'PENDING'}
if __name__=='__main__':
 start=time.process_time();r,w=os.pipe();pid=os.fork()
 if pid==0:
  os.close(r)
  try:out=run()
  except Exception as e:out={'error':repr(e),'kernel_enforced_probe_passed':False}
  os.write(w,json.dumps(out).encode());os.close(w);os._exit(0)
 os.close(w);result=json.loads(os.read(r,4096));_,status=os.waitpid(pid,0);result['child_exit_status']=os.waitstatus_to_exitcode(status);result['parent_cpu_seconds']=time.process_time()-start;(P/'data_access_isolation_audit.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
