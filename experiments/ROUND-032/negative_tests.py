"""Call actual run_entry with isolated, explicitly synthetic providers and inert spies."""
import copy,json,hashlib
from pathlib import Path
import entry,io_utils as IO
old=json.loads((entry.P/'candidate_evaluation_admission_lock.json').read_text());tests=json.loads((entry.P/'endpoint_tests.json').read_text())['tests'];config_sha=entry.sha(entry.E/'config.json');deviation_sha=entry.sha(entry.E/'protocol_deviation_assessment.md');fake_source='fixture-source-sha256';fake_negative='fixture-negative-sha256';fake_tests=[{'scenario':name,'rejected':True,'validation_loader_constructions':0,'actual_evaluation_calls':0} for name in sorted(entry.SCENARIOS)]
base={'lock':{'experiment':'EXP-034','parent_experiment':'EXP-033','required_tests':sorted(entry.REQUIRED),'parent_lock_sha256':entry.PARENT_LOCK,'fixed_model_sha256':entry.FIXED,'split_sha256':entry.SPLIT,'evaluation_config_sha256':config_sha,'evaluation_source_manifest_sha256':fake_source,'training_access_deviation_acknowledged':True,'deviation_disclosure_sha256':deviation_sha,'entry_negative_tests_sha256':fake_negative,'formal_evaluation_authorized':False,'independent_review':'PENDING','validation_data_file_identities_sha256':'fixture-data-source','numeric_performance_gates':entry.NUMERIC_GATES,'admission_contract_sha256':'fixture-contract','parent_training_evidence_audit_sha256':'fixture-parent-audit','fixed_model_manifest_sha256':'fixture-model-manifest'},'original_lock':old,'endpoint_tests':tests,'negative_tests':{'status':'PASSED','tests':fake_tests},'old_lock_sha':entry.PARENT_LOCK,'actual_models':entry.FIXED,'recovery_hashes_ok':True,'split_sha':entry.SPLIT,'config_sha':config_sha,'source_sha':fake_source,'source_files_ok':True,'remote_verified':True,'deviation_acknowledged':True,'deviation_sha':deviation_sha,'training_complete':True,'parent_files_ok':True,'negative_tests_sha':fake_negative,'data_files_identity_sha':'fixture-data-source','contract_sha':'fixture-contract','parent_audit_sha':'fixture-parent-audit','fixed_model_manifest_sha':'fixture-model-manifest'}
class Fixture:
 def __init__(self,x,allow=True):self.x=copy.deepcopy(x);self.allow=allow;self.loader=0;self.calls=0
 def snapshot(self):return self.x
 def human_approval(self,_):return self.allow
 def validation_loader(self):self.loader+=1;return 'synthetic-only'
 def evaluate(self,x):assert x=='synthetic-only';self.calls+=1;return 'accepted-synthetic-fixture'
pos=Fixture(base);assert entry.run_entry(pos)=='accepted-synthetic-fixture' and pos.loader==pos.calls==1
cases=['missing_endpoint','missing_forward','checkpoint_changed','training_incomplete','remote_lock_unsynced','missing_user_authorization','model_data_config_mismatch','source_changed','old_incomplete_lock','missing_deviation_acceptance'];out=[]
for name in cases:
 c=Fixture(base,allow=name!='missing_user_authorization');s=c.x
 if name=='missing_endpoint':s['endpoint_tests']=[x for x in s['endpoint_tests'] if x['id']!='endpoint_M6']
 if name=='missing_forward':s['endpoint_tests']=[x for x in s['endpoint_tests'] if x['id']!='forward_reload_M6']
 if name=='checkpoint_changed':s['recovery_hashes_ok']=False
 if name=='training_incomplete':s['training_complete']=False
 if name=='remote_lock_unsynced':s['remote_verified']=False
 if name=='model_data_config_mismatch':s['split_sha']='changed'
 if name=='source_changed':s['source_files_ok']=False
 if name=='old_incomplete_lock':s['lock']=copy.deepcopy(old)
 if name=='missing_deviation_acceptance':s['deviation_acknowledged']=False
 why=None
 try:entry.run_entry(c)
 except PermissionError as e:why=str(e)
 subcases=[]
 def sub(label,mutate):
  z=Fixture(base);mutate(z.x);error=None
  try:entry.run_entry(z)
  except PermissionError as ex:error=str(ex)
  subcases.append({'case':label,'rejected':bool(error),'validation_loader_constructions':z.loader,'actual_evaluation_calls':z.calls,'reason':error});assert error and z.loader==z.calls==0,label
 if name=='missing_endpoint':
  for g in entry.GROUPS:sub(g,lambda q,g=g:q.update(endpoint_tests=[v for v in q['endpoint_tests'] if v['id']!='endpoint_'+g]))
 if name=='missing_forward':
  for g in entry.GROUPS:sub(g,lambda q,g=g:q.update(endpoint_tests=[v for v in q['endpoint_tests'] if v['id']!='forward_reload_'+g]))
 if name=='checkpoint_changed':sub('inference_model_hash',lambda q:q['actual_models'].update(K0='changed'))
 if name=='model_data_config_mismatch':
  sub('model_hash',lambda q:q['actual_models'].update(M6='changed'));sub('configuration_hash',lambda q:q.update(config_sha='changed'));sub('split_hash',lambda q:q.update(split_sha='changed'))
 out.append({'scenario':name,'rejected':bool(why),'reason':why,'validation_loader_constructions':c.loader,'actual_evaluation_calls':c.calls,'subcases':subcases});assert why and c.loader==c.calls==0,name
IO.dump('entry_negative_tests.json',{'status':'PASSED','tests':out,'positive_control':{'synthetic_fixture_accepted':True,'loader_spy':pos.loader,'evaluation_spy':pos.calls},'scope':'actual entry.run_entry with explicitly synthetic providers; no real validation images, labels, loaders or model evaluation; fixture cannot authorize production'})
print('TEN_ACTUAL_ENTRY_NEGATIVES_PASSED',flush=True)
