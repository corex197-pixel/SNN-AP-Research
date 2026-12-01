import os,sys,json,time
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import torch
from model_loader import load
start=time.process_time();torch.set_num_threads(2);results=[]
for name in ['A0','A1','B0','B1']:
 m,record=load(name);record['hidden_in']=m.fc1.in_channels;record['hidden_out']=m.fc1.out_channels;record['readout_in']=m.fc2.in_channels;record['readout_out']=m.fc2.out_channels;results.append(record);del m
out={'actual_model_loads':results,'forward_calls':0,'gpu_used':False,'cpu_seconds_after_imports':time.process_time()-start};p=Path(__file__).resolve().parents[1]/'EXP-035/runs/EXP-035-INTEGRATION-002/model_loading_cpu_audit.json';p.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
