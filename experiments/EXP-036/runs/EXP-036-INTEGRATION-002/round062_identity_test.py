"""ROUND-062 read-only identity branch audit: no data images, GPU or model computation."""
import json,hashlib,importlib.util,resource,time
from pathlib import Path
R=Path(__file__).resolve().parents[4];D=R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-002';start=resource.getrusage(resource.RUSAGE_SELF);wall=time.monotonic();spec=importlib.util.spec_from_file_location('round062_actual_supervisor',R/'experiments/ROUND-061/supervisor.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();manifest=json.loads(s.SOURCE.read_text());result={'mode':'READ_ONLY_REAL_IDENTITY_FUNCTION_WITH_HASH_SUBSTITUTION','reviewed_commit':'d056c0a8f7de5a943d589bc0ec23132e8988992e','source_file_count':len(manifest['sources']),'checks':[],'gpu_calls':0,'real_model_forward':0,'real_images_read':False}
try:
 if len(manifest['sources'])!=186:raise AssertionError('unexpected source file count')
 identities=s.identities();expect={'source_sha256':'ac1f20962951d242d27414a2ad46c7ac606eca6de8321d068cddf6c93dda8848','cpu_sha256':'f55ecf3536af22465f4cd8b791a004ced660551491726847f043c34c0b6cc7fd','contract_sha256':'412b2399e3dd748e4e4f90ccdbf04b61fdd2dc74faf4e8be061968520eb5603b','C1_sha256':'3d99b1e2006c3abcf8339218bc6233930f7f004e4e82850749b363a2e3a9462b','C2_sha256':'102773611cc5608f3f80aaec8bc718d2e313191d5df9daf034126e2156c23ed1'}
 if any(identities.get(k)!=v for k,v in expect.items()):raise AssertionError('fixed identity mismatch')
 result['baseline_identities']=identities
 actual_sha=s.old.sha
 for name,target,expected in [('contract',s.CONTRACT,'contract identity mismatch'),('source_file',R/'experiments/ROUND-060/core.py','source mismatch experiments/ROUND-060/core.py')]:
  hits=[]
  def substitute(p):
   if Path(p).resolve()==target.resolve():hits.append(str(p));return '0'*64
   return actual_sha(p)
  s.old.sha=substitute
  try:
   try:s.identities();entry={'name':name,'passed':False,'error':'identity checker incorrectly accepted altered hash'}
   except PermissionError as e:entry={'name':name,'passed':str(e)==expected and len(hits)>0,'actual_exception':type(e).__name__,'actual_reason':str(e),'expected_reason':expected,'target':str(target),'substituted_sha256':'0'*64,'substitution_hits':len(hits),'real_file_modified':False}
  finally:s.old.sha=actual_sha
  result['checks'].append(entry)
 if not all(x['passed'] for x in result['checks']):raise AssertionError('targeted identity check failed')
 after=s.identities()
 if after!=identities:raise AssertionError('real identities changed during tests')
 result['all_passed']=True
except Exception as e:
 result['all_passed']=False;result['failure_type']=type(e).__name__;result['failure']=str(e)
finally:
 end=resource.getrusage(resource.RUSAGE_SELF);result['measured_cpu_seconds']=end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime;result['wall_seconds']=time.monotonic()-wall;result['limitations']='actual identities() called directly; altered SHA values supplied in memory only; no output-directory or budget precheck; imports, git and other process overhead not fully measured'
 with (D/'round062_identity_checks.json').open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False);f.write('\n')
 print(json.dumps(result,indent=2,ensure_ascii=False))
if not result['all_passed']:raise SystemExit(1)
