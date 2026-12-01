"""Single Landlock policy factory for restricted training-related processes."""
import os,sys,encodings.cp437
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT/'experiments/ROUND-036')]
from confinement import enforce
TRAIN=ROOT/'experiments/EXP-035/data/train.npz'
RUNTIME=('/opt/conda','/usr','/lib','/lib64','/dev','/proc','/home/heiyuming/.local/lib/python3.11/site-packages')
def isolate_training(extra_files=(),extra_dirs=(),tempdir='/tmp/exp035-round037-worker'):
 tmp=Path(tempdir).resolve(strict=True)
 dirs=[Path(x) for x in RUNTIME if Path(x).exists()]+[tmp]+[Path(x).resolve(strict=True) for x in extra_dirs]
 forbidden=[ROOT.resolve(),(ROOT/'experiments/EXP-035/data').resolve(),Path('/home').resolve(),Path.home().resolve()]
 if any(d in forbidden for d in dirs):raise PermissionError('overbroad file whitelist')
 files=[TRAIN]+[Path(x).resolve(strict=True) for x in extra_files]
 protected=[(ROOT/'experiments/EXP-035/data/validation.npz').resolve(),(ROOT/'experiments/EXP-035/data/diagnostic.npz').resolve()]
 if any(f in protected for f in files):raise PermissionError('protected file whitelisted')
 return enforce(files,dirs)
