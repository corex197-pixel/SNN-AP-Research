"""Train-only Landlock policy, checking ancestor coverage for protected paths."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/ROUND-036'))
from confinement import enforce
DATA=ROOT/'experiments/EXP-035/data';RAW=Path('/home/hym/dataset/cifar10/cifar-10-batches-py')
PROTECTED=[DATA/'validation.npz',DATA/'diagnostic.npz']+[RAW/('data_batch_'+str(i)) for i in range(1,6)]+[RAW/'test_batch']
def allowed_policy(extra_files,extra_dirs):
 files=[(DATA/'train.npz').resolve(strict=True)]+[Path(p).resolve(strict=True) for p in extra_files]
 dirs=[Path(p).resolve(strict=True) for p in extra_dirs if Path(p).exists()]
 for p in PROTECTED:
  q=p.resolve()
  if q in files or any(d==q or d in q.parents for d in dirs):raise PermissionError('whitelist would cover protected file: '+str(q))
 # A broad ancestor that is not known to cover files at present is still forbidden.
 if any(d in [ROOT.resolve(),Path('/home'),Path.home().resolve(),DATA.resolve(),RAW.resolve()] for d in dirs):raise PermissionError('broad directory denied')
 return files,dirs
def restrict(extra_files,extra_dirs):
 files,dirs=allowed_policy(extra_files,extra_dirs);return enforce(files,dirs)
def denied_paths():
 rows=[]
 for p in PROTECTED:
  try:
   fd=os.open(p,os.O_RDONLY);os.close(fd);raise RuntimeError('protected file opened unexpectedly; no bytes read: '+str(p))
  except PermissionError as e:rows.append({'path':str(p),'errno':e.errno})
 return rows
