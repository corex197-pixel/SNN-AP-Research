"""Actual fail-closed evaluation entry. Tests inject fixtures; CLI always builds RealContext."""
import os,sys,json,hashlib,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];E=ROOT/'experiments/EXP-034';P=ROOT/'experiments/EXP-033';GROUPS=['K0','K1','K2','K3','M6'];MODELS=['B0','P0']+GROUPS
REQUIRED={'training_complete','entry_negative_tests'}|{'endpoint_'+g for g in GROUPS}|{'forward_reload_'+g for g in GROUPS}
FIXED={'B0':'cd6e151efe68ee77ef57ce474d0e83737321f271d4bace1ef8809013a66ae60d','P0':'95073e1c9b3731a792fc72d596b3fa1c96b86989b328241b00bb663020c80958','K0':'89cc4e189ed38dcb6feaa97c1a9a4425550a8d6d05385203b54ba12fe900c656','K1':'3efb2688ac015abd0ee6e493bc027e57bc06a5e8ca2a5d2c679b63c3ef466843','K2':'c52501f518634458a886dda4047fd76a1666666b2d310f704ca72075ea298138','K3':'8afafab95aecc2f90627c05a542d88a3b4e83a40602aa40acfd533d2ac30edf5','M6':'91544d648eb0f7242a3e7db889d52c7d789749c34cc99d0ef94552415fbe5261'}
SCENARIOS={'missing_endpoint','missing_forward','checkpoint_changed','training_incomplete','remote_lock_unsynced','missing_user_authorization','model_data_config_mismatch','source_changed','old_incomplete_lock','missing_deviation_acceptance'}
NUMERIC_GATES={'H030_K1_vs_K0_pp':0.3,'H031_K2_vs_K1_pp':0.3,'H032_M6_vs_K2_pp':0.3,'H032_M6_vs_K3_pp':0.3,'M6_vs_K0_K1_K2_K3_pp':0.3,'B0_minus_M6_pp_max':0.5,'M6_CE_le_K2':True,'M6_parameters':11399524,'M6_SOP_max_relative_P0':1.01}
PARENT_LOCK='d6a765d91f47d780fa8357c538fc169adff8bbbf3faf40414b16d8b6589da821';SPLIT='69dccfe992236766aea575a0a66495802ca889ca329d61f51e8de3c1ab7f3165';BRANCH='research/round-032-pdtkd-fixed-evaluation'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for z in iter(lambda:f.read(8*1024*1024),b''):h.update(z)
 return h.hexdigest()
def inspect(s):
 errors=[];lock=s['lock'];original=s['original_lock'];tests=s['endpoint_tests'];neg=s['negative_tests']
 if lock.get('experiment')!='EXP-034' or lock.get('parent_experiment')!='EXP-033' or set(lock.get('required_tests',[]))!=REQUIRED:errors.append('wrong_or_incomplete_lock')
 if s['old_lock_sha']!=PARENT_LOCK or lock.get('parent_lock_sha256')!=PARENT_LOCK:errors.append('parent_lock_identity')
 if s['actual_models']!=FIXED or lock.get('fixed_model_sha256')!=FIXED:errors.append('model_identity')
 if not s['recovery_hashes_ok']:errors.append('recovery_checkpoint_identity')
 if s['split_sha']!=SPLIT or lock.get('split_sha256')!=SPLIT:errors.append('data_identity')
 if s['config_sha']!=lock.get('evaluation_config_sha256'):errors.append('evaluation_config')
 if s['contract_sha']!=lock.get('admission_contract_sha256') or s['parent_audit_sha']!=lock.get('parent_training_evidence_audit_sha256') or s['fixed_model_manifest_sha']!=lock.get('fixed_model_manifest_sha256'):errors.append('admission_evidence_identity')
 if s['data_files_identity_sha']!=lock.get('validation_data_file_identities_sha256'):errors.append('validation_file_identity')
 if lock.get('numeric_performance_gates')!=NUMERIC_GATES:errors.append('performance_gates')
 if s['source_sha']!=lock.get('evaluation_source_manifest_sha256') or not s['source_files_ok']:errors.append('source_identity')
 if not s['remote_verified']:errors.append('remote_lock_identity')
 if not s['deviation_acknowledged'] or not lock.get('training_access_deviation_acknowledged') or s['deviation_sha']!=lock.get('deviation_disclosure_sha256'):errors.append('deviation_not_accepted')
 if not s['training_complete']:errors.append('training_incomplete')
 oldneed=REQUIRED-{'entry_negative_tests'}
 if set(original.get('required_tests',[]))!=oldneed or tests!=original.get('tests') or set(t.get('id') for t in tests)!=oldneed:errors.append('inherited_evidence_missing')
 for t in tests:
  name=t.get('id','');group=t.get('target_group');expected_count=512 if name.startswith('endpoint_') else 32 if name.startswith('forward_reload_') else 0;expected_hash='93c4c834c3fd3c8b92a64caa88da8a671e27be23dc2df11999c8e5f3dfbe47d8' if expected_count==512 else '3a51477124325fad4635926ee847693c92212b3df454712cd1636d455dfeb05f' if expected_count==32 else '4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945';v=t.get('observed_result',{})
  if t.get('status')!='PASSED' or t.get('actual_exit_code')!=0 or t.get('actual_sample_count')!=expected_count or t.get('expected_sample_count')!=expected_count or t.get('input_ids_sha256')!=expected_hash or t.get('expected_input_ids_sha256')!=expected_hash:errors.append('inherited_record:'+name)
  if expected_count==512 and (group not in GROUPS or name!='endpoint_'+group or v.get('model_sha256')!=FIXED[group] or v.get('parameter_count')!=11399524 or v.get('non_target_state_changes')!=[] or v.get('finite') is not True or v.get('spike_mismatch')!=0 or v.get('compared_spike_elements')!=1048576 or v.get('optimizer_attempts')!=875):errors.append('endpoint_assertion:'+name)
  if expected_count==32 and (group not in GROUPS or name!='forward_reload_'+group or v.get('inference_sha256')!=FIXED[group] or v.get('state_exact') is not True or v.get('logit_exact') is not True or v.get('max_abs_logit_diff')!=0):errors.append('forward_assertion:'+name)
  if name=='training_complete' and (v.get('matched') is not True or v.get('epoch_rows')!=25):errors.append('training_assertion')
 if not s['parent_files_ok']:errors.append('parent_evidence_identity')
 if neg.get('status')!='PASSED' or len(neg.get('tests',[]))!=10 or {z.get('scenario') for z in neg.get('tests',[])}!=SCENARIOS or any(not z.get('rejected') or z.get('validation_loader_constructions')!=0 or z.get('actual_evaluation_calls')!=0 for z in neg.get('tests',[])) or s['negative_tests_sha']!=lock.get('entry_negative_tests_sha256'):errors.append('entry_negative_tests')
 if lock.get('formal_evaluation_authorized') is not False or lock.get('independent_review')!='PENDING':errors.append('lock_scope')
 return errors
def run_entry(ctx):
 # Actual entry: all identity checks and explicit authorization precede loader construction.
 snapshot=ctx.snapshot();errors=inspect(snapshot)
 if errors:raise PermissionError('DENIED:'+','.join(errors))
 if not ctx.human_approval(snapshot):raise PermissionError('DENIED:human_evaluation_authorization')
 return ctx.evaluate(ctx.validation_loader())
class RealContext:
 def snapshot(self):
  commit=os.environ.get('ROUND032_REVIEW_COMMIT','');uuid=os.environ.get('CUDA_VISIBLE_DEVICES','')
  if len(commit)!=40 or any(c not in '0123456789abcdef' for c in commit) or not uuid.startswith('GPU-') or ',' in uuid:raise PermissionError('reviewed commit and single GPU UUID required')
  if subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()!=commit:raise PermissionError('local commit mismatch')
  ref='refs/heads/'+BRANCH;remote=subprocess.check_output(['git','ls-remote','--exit-code','origin',ref],cwd=ROOT,text=True,timeout=30).split()
  if remote!=[commit,ref]:raise PermissionError('actual remote branch identity mismatch')
  paths=['experiments/EXP-034/candidate_evaluation_admission_lock.json','experiments/EXP-034/source_identity_manifest.json','experiments/EXP-034/config.json','experiments/EXP-034/entry_negative_tests.json','experiments/EXP-034/protocol_deviation_assessment.md','experiments/EXP-034/admission_contract.json','experiments/EXP-034/fixed_model_manifest.json','experiments/EXP-034/parent_training_evidence_audit.json','experiments/EXP-034/validation_data_file_identities.json']
  for name in paths:
   if subprocess.check_output(['git','show',commit+':'+name],cwd=ROOT)!=(ROOT/name).read_bytes():raise PermissionError('remote object mismatch:'+name)
  lock=json.loads((E/'candidate_evaluation_admission_lock.json').read_text());old=json.loads((P/'candidate_evaluation_admission_lock.json').read_text());tests=json.loads((P/'endpoint_tests.json').read_text())['tests'];neg=json.loads((E/'entry_negative_tests.json').read_text());manifest=json.loads((E/'fixed_model_manifest.json').read_text());actual={g:sha(manifest[g]['path']) for g in MODELS};parent_manifest=json.loads((P/'checkpoint_manifest.json').read_text());recovery=all(sha(manifest[g]['recovery_path'])==manifest[g]['recovery_sha256']==parent_manifest[g]['recovery_sha256'] and manifest[g]['path']==parent_manifest[g]['path'] and manifest[g]['recovery_path']==parent_manifest[g]['recovery_path'] and manifest[g]['sha256']==parent_manifest[g]['sha256'] for g in GROUPS);source=json.loads((E/'source_identity_manifest.json').read_text());source_ok=all(sha(ROOT/r['path'])==r['sha256'] for r in source['sources']);train=json.loads((P/'training_status.json').read_text());original_ids={t['id'] for t in tests};parent_ok=all(sha(P/n)==v for n,v in lock['parent_evidence_sha256'].items());return {'lock':lock,'original_lock':old,'endpoint_tests':tests,'negative_tests':neg,'old_lock_sha':sha(P/'candidate_evaluation_admission_lock.json'),'actual_models':actual,'recovery_hashes_ok':recovery,'split_sha':sha(ROOT/'experiments/EXP-004/splits/indices.json'),'config_sha':sha(E/'config.json'),'source_sha':sha(E/'source_identity_manifest.json'),'source_files_ok':source_ok,'remote_verified':True,'deviation_acknowledged':True,'deviation_sha':sha(E/'protocol_deviation_assessment.md'),'training_complete':train['status']=='COMPLETED' and train['completed_epochs']=={g:5 for g in GROUPS},'parent_files_ok':parent_ok,'negative_tests_sha':sha(E/'entry_negative_tests.json'),'contract_sha':sha(E/'admission_contract.json'),'parent_audit_sha':sha(E/'parent_training_evidence_audit.json'),'fixed_model_manifest_sha':sha(E/'fixed_model_manifest.json'),'data_files_identity_sha':sha(E/'validation_data_file_identities.json'),'review_commit':commit,'gpu_uuid':uuid}
 def human_approval(self,s):
  if not sys.stdin.isatty():return False
  locksha=sha(E/'candidate_evaluation_admission_lock.json');challenge='APPROVE EXP-034 '+s['review_commit']+' '+s['source_sha']+' '+s['config_sha']+' '+locksha
  print('Exploratory evaluation with disclosed training data access deviation; no training and no official test.\nType exactly: '+challenge,flush=True)
  if input().strip()!=challenge:return False
  path=E/'evaluation_authorization_record.json'
  if path.exists():raise PermissionError('existing authorization prevents retry')
  path.write_text(json.dumps({'source':'interactive terminal human confirmation','scope':'EXP-034 exploratory fixed 4500-sample evaluation; no training, no official test','review_commit':s['review_commit'],'source_manifest_sha256':s['source_sha'],'config_sha256':s['config_sha'],'candidate_lock_sha256':locksha,'gpu_uuid':s['gpu_uuid'],'deviation_acknowledged':True},indent=2)+'\n');return True
 def validation_loader(self):
  from evaluation import make_validation_loader
  return make_validation_loader()
 def evaluate(self,loader):
  from evaluation import actual_evaluation
  try:return actual_evaluation(loader)
  except BaseException as ex:
   import io_utils as IO,traceback
   IO.dump('status.json',{'execution_status':'PARTIAL','evidence_scope':'EXPLORATORY_WITH_DISCLOSED_TRAINING_ACCESS_DEVIATION','error':repr(ex),'traceback':traceback.format_exc(),'original_strict_training_protocol_validity':'NOT_ESTABLISHED'});raise
if __name__=='__main__':run_entry(RealContext())
