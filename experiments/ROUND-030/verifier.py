"""Independent contract-driven evidence verification. No test-derived expectations."""
import json,hashlib,math,subprocess,io
import numpy as np,torch
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];CONTRACT=ROOT/'research/ROUND-030-ADMISSION-CONTRACT.json';CONTRACT_SHA='ece2e18d7a553a35d7bf60576e8954bed3e0c2897b5c245ceb7042b3f0bd0290'
def filehash(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(8*1024*1024),b''):h.update(x)
 return h.hexdigest()
def contract():
 if filehash(CONTRACT)!=CONTRACT_SHA:raise ValueError('contract identity changed')
 x=json.loads(CONTRACT.read_text());ids=[r['contract_id'] for r in x['checks']]
 if len(ids)!=len(set(ids)):raise ValueError('duplicate contract id')
 return x

def source_errors(manifest):
 errors=[]
 for x in manifest.get('sources',[]):
  p=Path(x['path']);p=p if p.is_absolute() else ROOT/p
  if not p.is_file() or filehash(p)!=x['sha256']:errors.append('source changed:'+str(p));continue
  if x.get('git_blob'):
   actual=subprocess.check_output(['git','hash-object',str(p)],cwd=ROOT,text=True).strip()
   if actual!=x['git_blob']:errors.append('source blob changed:'+str(p))
   if x.get('tracked'):
    try:committed=subprocess.check_output(['git','rev-parse',manifest['code_commit']+':'+x['path']],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (subprocess.CalledProcessError,KeyError):errors.append('source absent from pinned commit:'+str(p));continue
    if committed!=x['git_blob']:errors.append('source differs from pinned commit:'+str(p))
 if not manifest.get('sources'):errors.append('empty source manifest')
 return errors

def check_assertion(metric,rule):
 try:
  value=metric[rule['field']];target=rule['value'];op=rule['op']
  if op=='eq':return type(value)==type(target) and value==target
  if op=='finite_le':return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value<=target
  if op=='finite_ge':return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value>=target
 except (KeyError,TypeError,ValueError):pass
 return False

def validate_records(c,records,index,reader,manifest,code_hash,required_stage=None):
 errors=[];by={}
 for r in records:
  key=r.get('contract_id')
  if key in by:errors.append('duplicate:'+str(key))
  by[key]=r
 errors+=source_errors(manifest);cache={}
 for item in c['checks']:
  if required_stage and item['stage']!=required_stage:continue
  cid=item['contract_id'];r=by.get(cid)
  if not r:errors.append('missing:'+cid);continue
  if r.get('status')!='PASSED' or r.get('actual_exit_code')!=0:errors.append('exit:'+cid)
  if r.get('target_groups')!=item['target_groups']:errors.append('target:'+cid)
  if r.get('actual_sample_count')!=item['expected_sample_count'] or r.get('actual_input_ids_sha256')!=item['expected_input_ids_sha256']:errors.append('input:'+cid)
  if r.get('source_manifest_sha256')!=code_hash:errors.append('code_identity:'+cid)
  for path in item['required_evidence_files']:
   try:
    blob=reader(path);digest=hashlib.sha256(blob).hexdigest()
    if index.get(path)!=digest:errors.append('evidence_hash:'+cid);continue
    e=json.loads(blob)
    if e.get('contract_id')!=cid or e.get('target_groups')!=item['target_groups'] or e.get('actual_sample_count')!=item['expected_sample_count'] or e.get('actual_input_ids_sha256')!=item['expected_input_ids_sha256']:errors.append('evidence_identity:'+cid);continue
    if e.get('source_manifest_sha256')!=code_hash or e.get('actual_exit_code')!=0:errors.append('evidence_source_or_exit:'+cid)
    shape=e.get('tensor_shapes',{})
    for key,val in item['required_tensor_shapes'].items():
     if shape.get(key)!=val:errors.append('shape:'+cid+':'+key)
    for rule in item['required_assertions']:
     if not check_assertion(e.get('metrics',{}),rule):errors.append('assertion:'+cid+':'+rule['field'])
    if cid in ('B01','B02','B03'):
     d=e.get('details',{});a=d.get('computed',{});expected=d.get('hand_expected',{});pairs={'B01':[('teacher','teacher')],'B02':[('pruned','pruned'),('deleted_contribution','deleted_contribution')],'B03':[('margin_difference','margin_difference')]}[cid]
     for ak,ek in pairs:
      actual=np.asarray(a.get(ak),dtype=np.float64);reference=np.asarray(expected.get(ek),dtype=np.float64)
      if actual.shape!=reference.shape or actual.size==0 or not np.isfinite(actual).all() or np.max(np.abs(actual-reference))>1e-10:errors.append('independent_hand_value:'+cid)
    if cid.startswith('D'):
     group=cid.split('_',1)[1];detail=e.get('details',{});paths=[detail.get(k) for k in ('original','restored','continuous','resumed')]
     if group not in cache:
      loaded=[]
      for path2 in paths:
       blob2=reader(path2)
       if index.get(path2)!=hashlib.sha256(blob2).hexdigest():raise ValueError('artifact hash')
       loaded.append(torch.load(io.BytesIO(blob2),map_location='cpu',weights_only=False))
      cache[group]=loaded
     orig,rest,cont,resume=cache[group]
     def exact(a,b):
      if isinstance(a,torch.Tensor) or isinstance(b,torch.Tensor):return isinstance(a,torch.Tensor) and isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
      if isinstance(a,dict) or isinstance(b,dict):return isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
      if isinstance(a,(list,tuple)) or isinstance(b,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
      return type(a)==type(b) and a==b
     sub=cid[:3]
     if sub=='D02' and not exact(orig['model'],rest['model']):errors.append('independent_model_mismatch:'+cid)
     if sub=='D03' and not exact(orig['optimizer']['param_groups'],rest['optimizer']['param_groups']):errors.append('independent_param_groups_mismatch:'+cid)
     if sub=='D04' and not exact(orig['optimizer']['state'],rest['optimizer']['state']):errors.append('independent_optimizer_mismatch:'+cid)
     if sub=='D05':
      a=orig['optimizer']['state'];b=rest['optimizer']['state'];keys=[k for k in a if 'momentum_buffer' in a[k]]
      if not keys or any(k not in b or 'momentum_buffer' not in b[k] or not exact(a[k]['momentum_buffer'],b[k]['momentum_buffer']) for k in keys):errors.append('independent_momentum_mismatch:'+cid)
     if sub=='D06' and not exact(orig['scheduler'],rest['scheduler']):errors.append('independent_scheduler_mismatch:'+cid)
     if sub=='D07' and not exact(orig['scaler'],rest['scaler']):errors.append('independent_scaler_mismatch:'+cid)
     if sub=='D08' and not exact(cont,resume):errors.append('independent_continuation_mismatch:'+cid)

   except (FileNotFoundError,KeyError,ValueError,TypeError,json.JSONDecodeError,RuntimeError,EOFError):errors.append('evidence_missing:'+cid)
 return errors

def disk_reader(path):return (ROOT/path).read_bytes()

def guarded_entry(kind,c,records,index,reader,manifest,source_hash,approval,remote_matches,callbacks):
 errors=validate_records(c,records,index,reader,manifest,source_hash)
 if not approval:errors.append('independent_human_authorization_missing:'+kind)
 if not remote_matches:errors.append('remote_lock_mismatch')
 if kind=='evaluation':
  endpoints=admission_lock.get('endpoints',{})
  for group in ('K0','K1','K2','K3','M6'):
   ep=endpoints.get(group)
   if not isinstance(ep,dict):errors.append('missing_endpoint:'+group);continue
   if ep.get('model_sha256')!=runtime_models.get(group):errors.append('endpoint_identity:'+group)
   if ep.get('forward_reload_exact') is not True:errors.append('endpoint_reload:'+group)
   if ep.get('completed_epochs')!=5 or ep.get('steps_attempted')!=875:errors.append('training_incomplete:'+group)
 if errors:raise RuntimeError('DENIED:'+','.join(errors))
 # Only after all evidence and explicit human authorization are verified.
 if kind=='training':return callbacks['training']()
 loader=callbacks['validation_loader']();return callbacks['evaluation'](loader)

def entry(kind,records,index,reader,manifest,source_hash,admission_lock,authorization,remote_matches,runtime_models,callbacks):
 # Contract is loaded independently, never supplied by the evidence producer.
 c=contract();errors=validate_records(c,records,index,reader,manifest,source_hash)
 if admission_lock.get('contract_sha256')!=CONTRACT_SHA or admission_lock.get('source_manifest_sha256')!=source_hash:errors.append('old_or_wrong_admission_lock')
 required_scope='training' if kind=='training' else 'evaluation'
 if not isinstance(authorization,dict) or authorization.get('scope')!=required_scope or authorization.get('contract_sha256')!=CONTRACT_SHA or authorization.get('independent_review')!='APPROVED' or authorization.get('explicit_user_authorization') is not True:errors.append('missing_independent_review_or_user_authorization')
 if not remote_matches:errors.append('remote_lock_mismatch')
 if kind=='evaluation':
  endpoints=admission_lock.get('endpoints',{})
  for group in ('K0','K1','K2','K3','M6'):
   ep=endpoints.get(group)
   if not isinstance(ep,dict):errors.append('missing_endpoint:'+group);continue
   if ep.get('model_sha256')!=runtime_models.get(group):errors.append('endpoint_identity:'+group)
   if ep.get('forward_reload_exact') is not True:errors.append('endpoint_reload:'+group)
   if ep.get('completed_epochs')!=5 or ep.get('steps_attempted')!=875:errors.append('training_incomplete:'+group)
 if errors:raise RuntimeError('DENIED:'+','.join(errors))
 if kind=='training':return callbacks['training']()
 loader=callbacks['validation_loader']();return callbacks['evaluation'](loader)
