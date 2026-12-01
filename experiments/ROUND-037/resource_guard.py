"""Persistent stage budget primitives, independent from any authorization."""
import os,json,time,resource
from pathlib import Path
class Budget:
 def __init__(self,path):
  self.path=Path(path);self.data=json.loads(self.path.read_text());self.start=time.monotonic();self.own=resource.getrusage(resource.RUSAGE_SELF);self.children=resource.getrusage(resource.RUSAGE_CHILDREN)
  if self.data.get('active_stage') is not None:raise RuntimeError('previous stage not closed: manual audit required')
  for k in ('cpu_used','cpu_cap','gpu_wall_used','gpu_wall_cap'):
   if not isinstance(self.data.get(k),(int,float)) or self.data[k]<0:raise ValueError('invalid budget')
 def write(self):
  temp=self.path.with_name(self.path.name+'.tmp')
  with temp.open('x') as f:json.dump(self.data,f,indent=2);f.flush();os.fsync(f.fileno())
  os.replace(temp,self.path)
 def begin(self,stage):
  self.check();self.data['active_stage']={'name':stage,'started_unix':time.time(),'prior_cpu':self.data['cpu_used'],'prior_gpu_wall':self.data['gpu_wall_used']};self.write()
 def elapsed_cpu(self):
  a=resource.getrusage(resource.RUSAGE_SELF);b=resource.getrusage(resource.RUSAGE_CHILDREN);return (a.ru_utime+a.ru_stime-self.own.ru_utime-self.own.ru_stime)+(b.ru_utime+b.ru_stime-self.children.ru_utime-self.children.ru_stime)
 def check(self):
  if self.data['cpu_used']+self.elapsed_cpu()>=self.data['cpu_cap'] or self.data['gpu_wall_used']+time.monotonic()-self.start>=self.data['gpu_wall_cap']:raise TimeoutError('cumulative approved resource exhausted')
 def finish(self,result):
  if self.data.get('active_stage') is None:raise RuntimeError('no active stage')
  self.data['cpu_used']+=self.elapsed_cpu();self.data['gpu_wall_used']+=time.monotonic()-self.start;record=self.data['active_stage'];record['result']=result;self.data.setdefault('history',[]).append(record);self.data['active_stage']=None;self.write()
