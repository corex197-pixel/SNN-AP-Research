"""Authorized one-time isolated CIFAR preparation; never opens official test batch."""
import os,sys,json,hashlib,pickle,time,resource,random
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
ROOT=Path(__file__).resolve().parents[2];E=ROOT/'experiments/EXP-035';OUT=E/'data';SPLIT=ROOT/'experiments/EXP-004/splits/indices.json';IDENT=ROOT/'experiments/EXP-034/validation_data_file_identities.json'
START=time.monotonic();CPU=time.process_time()
def guard():
 if time.process_time()-CPU>=580:raise TimeoutError('data preparation CPU reserve')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):guard();h.update(b)
 return h.hexdigest()
def dump(name,obj):(E/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
assert sha(SPLIT)=='69dccfe992236766aea575a0a66495802ca889ca329d61f51e8de3c1ab7f3165'
split=json.loads(SPLIT.read_text());names=['train','validation','diagnostic'];ids={n:np.array(split[n],dtype=np.int64) for n in names};sets=[set(x.tolist()) for x in ids.values()];assert [len(x) for x in sets]==[45000,4500,500] and sum(map(len,sets))==len(set.union(*sets))==50000 and set.union(*sets)==set(range(50000))
sources=json.loads(IDENT.read_text())['files'];assert len(sources)==5
OUT.mkdir(exist_ok=False);images=[];labels=[];source_audit=[]
for i,x in enumerate(sources,1):
 p=Path(x['path']);assert p.name==f'data_batch_{i}' and sha(p)==x['sha256'];source_audit.append({'path':str(p),'sha256':x['sha256']})
 with p.open('rb') as f:batch=pickle.load(f,encoding='bytes')
 arr=batch[b'data'];lab=np.asarray(batch[b'labels'],dtype=np.uint8);assert arr.shape==(10000,3072) and arr.dtype==np.uint8 and lab.shape==(10000,);images.append(arr.reshape(-1,3,32,32));labels.append(lab)
allimages=np.concatenate(images);alllabels=np.concatenate(labels);del images,labels,batch,arr,lab
manifest={};checks={}
for name in names:
 guard();p=OUT/f'{name}.npz';ix=ids[name]
 with p.open('xb') as f:np.savez(f,images=allimages[ix],labels=alllabels[ix],ids=ix)
 assert sum(x.stat().st_size for x in OUT.iterdir())<=1024**3
 with np.load(p,allow_pickle=False) as z:
  eq=bool(np.array_equal(z['ids'],ix) and np.array_equal(z['images'],allimages[ix]) and np.array_equal(z['labels'],alllabels[ix]));assert eq
  checks[name]={'all_image_bytes_labels_and_ids_match_original':eq,'count':len(ix),'unique':len(set(ix.tolist())),'shape':list(z['images'].shape),'dtype':str(z['images'].dtype)}
 manifest[name]={'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size,'samples':len(ix)}
# Original and isolated bytes are independently transformed under reset random states.
sys.path[:0]=[str(ROOT/'vendor/UniSparse'),str(ROOT/'experiments/ROUND-014')]
import torch
from PIL import Image
from controlled_data import transform
transform_results={}
for name in names:
 with np.load(OUT/f'{name}.npz',allow_pickle=False) as z:
  for training in (False,True):
   tf=transform(training);ok=True
   for j in [0,len(ids[name])//2,len(ids[name])-1]:
    src=Image.fromarray(allimages[ids[name][j]].transpose(1,2,0));dst=Image.fromarray(z['images'][j].transpose(1,2,0));seed=12450+j
    random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed);a=tf(src)
    random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed);b=tf(dst)
    ok=ok and torch.equal(a,b)
   transform_results[f'{name}_{"train_rng" if training else "deterministic_eval"}']={'samples':3,'tensor_exact':bool(ok)};assert ok
 dump('data_integrity_audit.json',{'source_files':source_audit,'split_sha256':sha(SPLIT),'counts_unique_disjoint_union':True,'per_record_byte_label_id_checks':checks,'post_disk_reload':True,'transform_checks':transform_results,'official_test_access':False,'stage':'authorized preparation only'})
 dump('data_preparation_manifest.json',{'files':manifest,'total_bytes':sum(x['bytes'] for x in manifest.values()),'storage_limit_bytes':1024**3,'format':'npz uncompressed; images uint8 NCHW, labels uint8, ids int64','official_test_access':False})
dump('data_preparation_resource.json',{'cpu_seconds_after_imports':time.process_time()-CPU,'wall_seconds_after_imports':time.monotonic()-START,'cpu_limit_seconds':600,'limitations':'imports and process launch before timer excluded; no subprocesses','gpu_used':False})
print('DATA_PREPARATION_COMPLETED',flush=True)
