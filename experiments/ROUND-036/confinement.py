"""Linux Landlock enforced file reads; not a write sandbox or malicious-user boundary."""
import ctypes,os,platform
from pathlib import Path
READ_FILE=1<<2;READ_DIR=1<<3
class Ruleset(ctypes.Structure):_fields_=[('handled_access_fs',ctypes.c_uint64)]
class PathRule(ctypes.Structure):_fields_=[('allowed_access',ctypes.c_uint64),('parent_fd',ctypes.c_int)]
lib=ctypes.CDLL(None,use_errno=True)
def call(n,*a):
 result=lib.syscall(n,*a)
 if result<0:raise OSError(ctypes.get_errno(),os.strerror(ctypes.get_errno()))
 return result
def enforce(read_files,read_dirs):
 if platform.system()!='Linux' or platform.machine() not in ('x86_64','aarch64'):raise RuntimeError('unsupported architecture: Landlock syscall numbers not verified')
 abi=call(444,0,0,1)
 if abi<1:raise RuntimeError('Landlock ABI unavailable')
 rule=Ruleset(READ_FILE|READ_DIR);rs=call(444,ctypes.byref(rule),ctypes.sizeof(rule),0);used=[]
 try:
  for p,access in [(p,READ_FILE) for p in read_files]+[(p,READ_FILE|READ_DIR) for p in read_dirs]:
   path=Path(p).resolve(strict=True);fd=os.open(path,getattr(os,'O_PATH',0o10000000)|os.O_CLOEXEC)
   try:x=PathRule(access,fd);call(445,rs,1,ctypes.byref(x),0)
   finally:os.close(fd)
   used.append({'path':str(path),'access':'read_file' if access==READ_FILE else 'read_file_and_dir'})
  if lib.prctl(38,1,0,0,0)!=0:raise OSError(ctypes.get_errno(),'no_new_privs')
  call(446,rs,0)
 finally:os.close(rs)
 return {'abi':abi,'architecture':platform.machine(),'allowed':used,'scope':'read and directory enumeration only; not write isolation'}
