"""Fixed EXP-028 epoch sampling; indices only, no dataset or model access."""
import hashlib,json,torch
def epoch_order(ids,epoch):
 if len(ids)!=45000 or len(set(ids))!=45000 or epoch not in range(1,6):raise ValueError('invalid split or epoch')
 perm=torch.randperm(len(ids),generator=torch.Generator().manual_seed(12450+epoch)).tolist();used=[ids[i] for i in perm[:44800]];dropped=[ids[i] for i in perm[44800:]]
 return {'used':used,'dropped':dropped,'order_sha256':hashlib.sha256(json.dumps(used,separators=(',',':')).encode()).hexdigest(),'sampler_seed':12450+epoch,'worker_seed':99912450+epoch,'batches':len(used)//256}
