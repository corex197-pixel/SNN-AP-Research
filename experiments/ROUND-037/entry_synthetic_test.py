"""Calls the actual dispatcher with exclusively synthetic fixture contexts."""
import copy,json,time
from pathlib import Path
from entry import run_entry,REQUIRED
class Fixture:
 def __init__(self,stage):
  self.s={'lock':{'stage':stage,'required':sorted(REQUIRED[stage]),'checks':{x:{'status':'PASSED','exit_code':0,'evidence_sha256':'synthetic-only'} for x in REQUIRED[stage]}},'fixed_models':True,'config':True,'source':True,'remote':True,'budget':True,'isolation':True,'endpoints':True};self.allowed=True;self.execution=0;self.isolations=0
 def snapshot(self,stage):return copy.deepcopy(self.s)
 def human_authorization(self,stage,s):return self.allowed
 def establish_isolation(self,stage):self.isolations+=1
 def execute(self,stage):self.execution+=1;return 'SYNTHETIC_EXECUTION'
def trial(stage,label,mut):
 x=Fixture(stage);mut(x)
 try:run_entry(stage,x);raise AssertionError('expected rejection '+label)
 except PermissionError as e:assert x.execution==0 and x.isolations==0;return {'stage':stage,'scenario':label,'rejected':True,'execute_calls':x.execution,'isolation_calls':x.isolations,'error':str(e)}
start=time.process_time();rows=[]
for stage in REQUIRED:
 for key in ('fixed_models','config','source','remote','budget','isolation'):
  rows.append(trial(stage,key,lambda c,k=key:c.s.__setitem__(k,False)))
 rows.append(trial(stage,'missing_evidence',lambda c:c.s['lock']['checks'].clear()));rows.append(trial(stage,'missing_authorization',lambda c:setattr(c,'allowed',False)))
 if stage=='evaluate':rows.append(trial(stage,'missing_endpoint',lambda c:c.s.__setitem__('endpoints',False)))
 x=Fixture(stage);assert run_entry(stage,x)=='SYNTHETIC_EXECUTION' and x.isolations==x.execution==1;rows.append({'stage':stage,'scenario':'positive_fixture','execution_calls':1,'isolation_calls':1})
out={'tests':rows,'fixture_only':True,'production_entry_complete':False,'negative_scenario_train_validation_access':'PENDING actual isolated entry','cpu_seconds':time.process_time()-start};p=Path(__file__).resolve().parents[1]/'EXP-035/runs/EXP-035-INTEGRATION-002/entry_synthetic_test.json';p.write_text(json.dumps(out,indent=2)+'\n');print('dispatcher fixture checks',len(rows))
