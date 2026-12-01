"""Stage-specific read confinement: endpoint=train only, evaluation=validation only."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/ROUND-036'))
from confinement import enforce
DATA=ROOT/'experiments/EXP-035/data';RAW=Path('/home/hym/dataset/cifar10/cifar-10-batches-py')
def protected(stage):
 if stage not in ('endpoint','evaluate'):raise ValueError('unknown stage')
 return [DATA/('validation.npz' if stage=='endpoint' else 'train.npz'),DATA/'diagnostic.npz']+[RAW/('data_batch_'+str(i)) for i in range(1,6)]+[RAW/'test_batch']
def restrict(stage,files,dirs):
 files=[Path(p).resolve(strict=True) for p in files];dirs=[Path(p).resolve(strict=True) for p in dirs if Path(p).exists()];deny=[x.resolve() for x in protected(stage)]
 for q in deny:
  if q in files or any(d==q or d in q.parents for d in dirs):raise PermissionError('protected path covered '+str(q))
 if any(d in [ROOT.resolve(),Path('/home'),Path.home().resolve(),DATA.resolve(),RAW.resolve()] for d in dirs):raise PermissionError('broad path denied')
 return enforce(files,dirs)
def denied(stage):
 rows=[]
 for p in protected(stage):
  try:
   fd=os.open(p,os.O_RDONLY);os.close(fd);raise RuntimeError('protected file opened: '+str(p))
  except PermissionError as e:rows.append({'path':str(p),'errno':e.errno})
 return rows
