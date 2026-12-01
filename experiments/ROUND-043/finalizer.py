"""Strict preflight evidence binding; external supervisor-exit audit remains required."""
import hashlib,json
from pathlib import Path

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def validate(provisional,result,budget,authorization,contract):
 required=set(contract['checks']);records=provisional.get('actual_checks',[]);seen=[x.get('name') for x in records]
 if provisional.get('source')!='real_GPU_object_preflight' or provisional.get('formal_training_authorized') is not False or provisional.get('valid_training_admission') is not False:raise ValueError('not provisional GPU evidence')
 if provisional.get('preflight_authorization')!=authorization or authorization.get('authorization')!='interactive exact challenge':raise ValueError('authorization mismatch')
 if budget.get('stage')!='FINISHED' or budget.get('exit_code')!=0 or budget.get('timeout') is not None:raise ValueError('supervised process failed or timed out')
 if budget['gpu_wall_seconds']>authorization['gpu_cap'] or budget['measured_cpu_seconds']>authorization['cpu_cap']:raise ValueError('budget overrun')
 if set(provisional.get('required_checks',[]))!=required or not required.issubset(set(seen)) or any(seen.count(k)!=1 for k in required):raise ValueError('required GPU coverage mismatch')
 if any(x.get('status')!='PASSED' or x.get('exit_code')!=0 or not isinstance(x.get('actual'),dict) or not x['actual'] for x in records):raise ValueError('invalid GPU check content')
 if result.get('backend')!='run' or result.get('records')!=records:raise ValueError('worker result does not match')
 return True

def bind(out,contract,authorization,ledger_path):
 out=Path(out);provisional=out/'provisional_preflight_evidence.json';result=out/'worker_result.json';budget=out/'budget_finished.json';auth=out/'preflight_authorization.json'
 p=json.loads(provisional.read_text());r=json.loads(result.read_text());b=json.loads(budget.read_text());a=json.loads(auth.read_text());ledger=json.loads(Path(ledger_path).read_text());validate(p,r,b,a,contract)
 if p.get('training_data_sha256')!=contract.get('train_data_sha256') or a.get('identity',{}).get('contract_sha256')!=sha(out.parent/'EXP-035-INTEGRATION-005/preflight_contract.json'):raise ValueError('fixed contract or data identity mismatch')
 if a!=authorization or ledger.get('state')!='FINISHED' or ledger.get('exit_code')!=0 or ledger.get('timeout') is not None:raise ValueError('supervisor ledger not successfully closed')
 if ledger.get('gpu_wall_used')!=b['gpu_wall_seconds'] or ledger.get('cpu_measured')!=b['measured_cpu_seconds'] or ledger.get('gpu_cap')!=a['gpu_cap'] or ledger.get('cpu_cap')!=a['cpu_cap']:raise ValueError('supervisor budget ledgers disagree')
 from model_loader import FILES
 fixed={name:h for name,(path,h) in FILES.items()};after=[x['actual'] for x in p['actual_checks'] if x['name']=='fixed_parent_files_after']
 if p.get('fixed_models')!=fixed or len(after)!=1 or after[0]!=fixed:raise ValueError('fixed model identity or post-run hashes disagree')
 return {'experiment':'EXP-035','kind':'candidate_training_admission','valid_training_admission':False,'formal_training_authorized':False,'independent_review':'PENDING','remote_sync':'PENDING','supervisor_process_exit_confirmation':'PENDING_EXTERNAL_AUDIT','supervisor_return_status':'completed_child_exit_zero_no_timeout','identities':a['identity'],'fixed_models':p['fixed_models'],'training_data_sha256':p['training_data_sha256'],'preflight_authorization_sha256':sha(auth),'preflight_evidence_sha256':sha(provisional),'worker_result_sha256':sha(result),'supervisor_budget_sha256':sha(budget),'supervisor_ledger_sha256':sha(ledger_path),'required_checks':sorted(contract['checks'])}
