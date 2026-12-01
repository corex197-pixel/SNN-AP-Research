"""Runtime setup and ephemeral state handling for the authorized training path."""
import os,subprocess,datetime,re
import torch
from models.submodules.layers import SparseBN,SparseNeuron

def configure_runtime():
 torch.set_num_threads(2)
 torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.benchmark=False
 return {'cpu_threads':torch.get_num_threads(),'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_benchmark':torch.backends.cudnn.benchmark,'training_amp_enabled':True,'autocast_active_at_setup':torch.is_autocast_enabled(),'training_precision':'FP32 parameters with CUDA autocast'}

def clear_ephemeral(model):
 for z in model.modules():
  if isinstance(z,SparseBN):z.pre_norm_input=None

def model_runtime(model):
 return {'parameter_dtypes':sorted({str(p.dtype) for p in model.parameters()}),'neuron_backends':{n:str(getattr(m.activation,'backend',None)) for n,m in model.named_modules() if isinstance(m,SparseNeuron)}}

def utc_now():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def shared_gpu_snapshot():
 uuid=os.environ.get('CUDA_VISIBLE_DEVICES','')
 if not re.fullmatch(r'GPU-[0-9a-fA-F-]{36}',uuid):return {'status':'unavailable','reason':'single GPU UUID unavailable','interpretation':'total device utilization; includes this experiment'}
 try:
  p=subprocess.run(['nvidia-smi','-i',uuid,'--query-gpu=uuid,utilization.gpu,memory.used,memory.free','--format=csv,noheader,nounits'],text=True,capture_output=True,timeout=10,check=True)
  fields=[x.strip() for x in p.stdout.strip().split(',')]
  if len(fields)!=4 or fields[0].lower()!=uuid.lower():raise ValueError('unexpected GPU snapshot')
  return {'status':'recorded','uuid':fields[0],'utilization_percent':float(fields[1]),'memory_used_mib':int(fields[2]),'memory_free_mib':int(fields[3]),'interpretation':'total device utilization; includes this experiment and cannot attribute other workloads'}
 except (OSError,subprocess.SubprocessError,ValueError) as e:return {'status':'unavailable','reason':str(e),'interpretation':'total device utilization; includes this experiment'}
