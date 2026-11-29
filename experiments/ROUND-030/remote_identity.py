"""Read-only verification of the actual GitHub ref and files in its exact commit."""
import subprocess,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
BRANCH='research/round-030-final-gpu-admission'
def sha(b):return hashlib.sha256(b).hexdigest()
def verify(commit,paths):
 if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit):raise ValueError('expected full commit SHA')
 ref='refs/heads/'+BRANCH
 line=subprocess.check_output(['git','ls-remote','--exit-code','origin',ref],cwd=ROOT,stderr=subprocess.PIPE,timeout=30,text=True).strip().split()
 if len(line)!=2 or line[0]!=commit or line[1]!=ref:raise RuntimeError('remote ref mismatch')
 subprocess.run(['git','fetch','--no-tags','origin',commit],cwd=ROOT,check=True,timeout=30,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 report={}
 for p in paths:
  local=ROOT/p
  if not local.is_file():raise FileNotFoundError('local object missing:'+p)
  remote=subprocess.check_output(['git','show',commit+':'+p],cwd=ROOT,stderr=subprocess.PIPE,timeout=20)
  a=sha(local.read_bytes());b=sha(remote)
  if a!=b:raise RuntimeError('remote identity mismatch:'+p)
  report[p]={'local_sha256':a,'remote_sha256':b}
 return {'branch':BRANCH,'commit':commit,'files':report,'actual_remote_query':True}
