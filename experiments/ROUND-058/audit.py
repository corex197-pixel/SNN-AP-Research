"""Read-only CPU audit of existing failed run; no model forwards or candidate builds."""
import os,sys,json,hashlib,resource,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R/'experiments/ROUND-037'),str(R/'vendor/UniSparse')]
import torch
from model_loader import load

def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def main():
 torch.set_num_threads(2);start=resource.getrusage(resource.RUSAGE_SELF);wall=time.monotonic();root=R/'experiments/EXP-036/runs/EXP-036-OBJECTS-001';i=R/'experiments/EXP-036/runs/EXP-036-INTEGRATION-001';out=R/'experiments/EXP-036/runs/EXP-036-DIAG-PREP-001';fixed=read(R/'experiments/EXP-036/fixed_parent_models.json');act=read(root/'C2_activity.json');m=read(root/'candidate_models.json');plan=read(R/'experiments/EXP-036/data_id_plan.json');files={str(p.relative_to(R)):{'sha256':sha(p),'size':p.stat().st_size} for p in sorted(root.iterdir()) if p.is_file()};files[str((i/'objects_live_ledger.json').relative_to(R))]={'sha256':sha(i/'objects_live_ledger.json'),'size':(i/'objects_live_ledger.json').stat().st_size}
 counts=act['counts'];scores=act['scores'];den=act['denominator'];order=sorted(range(256),key=lambda k:(scores[k],k));assert len(counts)==len(scores)==256 and den>0 and all(0<=x<=den and abs(scores[k]-x/den)<1e-12 for k,x in enumerate(counts));assert act['ids']==plan['D_cal'] and act['batch_sizes']==[64]*8 and act['score_order']==order and act['selected_order']==order[:16] and sorted(order[:16])==m['C2_deleted']
 c2=root/'C2.pth';assert sha(c2)==m['C2_sha256']; ck=torch.load(c2,map_location='cpu',weights_only=False);assert ck['group']=='C2' and ck['parent_sha256']==fixed['models']['B1']['sha256'] and ck['deleted']==m['C2_deleted'];parent,_=load('B1');src=parent.state_dict();dst=ck['state_dict'];keep=torch.tensor([x for x in range(256) if x not in ck['deleted']]);inputs=(keep[:,None]*64+torch.arange(64)[None,:]).reshape(-1);assert ck['retained']==keep.tolist() and ck['fc1_input_indices']==inputs.tolist();bad=[]
 for name in src.keys()|dst.keys():
  if name not in src or name not in dst:bad.append(name);continue
  x=src[name]
  if name=='conv5.weight':x=x.index_select(0,keep)
  elif name in ['bn5.weight','bn5.bias','bn5.running_mean','bn5.running_var','bn5.penalty_gamma','bn5.penalty_beta']:x=x.index_select(0,keep)
  elif name=='fc1.weight':x=x.index_select(1,inputs)
  if not torch.equal(x,dst[name]):bad.append(name)
 params=sum(dst[k].numel() for k,_ in parent.named_parameters());assert params==18754372 and not bad
 identity={g:{'actual_sha256':sha(v['path']),'expected_sha256':v['sha256']} for g,v in fixed['models'].items()};identity['C1']={'actual_sha256':sha(R/'experiments/EXP-036/models/C1.pth'),'expected_sha256':m['C1_sha256']};assert all(v['actual_sha256']==v['expected_sha256'] for v in identity.values());a=set(m['C1_deleted']);b=set(m['C2_deleted']);result={'run':'EXP-036-OBJECTS-001','activity':{'samples':len(act['ids']),'batch_sizes':act['batch_sizes'],'channel_count':len(counts),'denominator':den,'scores_recomputed':True,'tie_rule':'ascending channel ID','selected_order':order[:16],'deleted_sorted':sorted(order[:16])},'c2_sha256':sha(c2),'parameter_count':params,'tensor_keys_checked':len(src),'tensor_mismatches':bad,'fixed_files':identity,'intersection':sorted(a&b),'jaccard':len(a&b)/len(a|b),'raw_files':files,'large_checkpoint_committed':False,'no_model_forward':True};end=resource.getrusage(resource.RUSAGE_SELF);result['cpu_seconds']=end.ru_utime+end.ru_stime-start.ru_utime-start.ru_stime;result['wall_seconds']=time.monotonic()-wall
 with (out/'cpu_static_audit.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
 print(json.dumps({k:v for k,v in result.items() if k!='raw_files'},indent=2))
if __name__=='__main__':main()
