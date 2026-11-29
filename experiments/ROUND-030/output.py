"""Explicit guarded EXP-032 output paths for all experiment artifacts."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'experiments/ROUND-029'))
from output_guard import checked_output
E=(ROOT/'experiments/EXP-032').resolve(strict=True)
assert E==ROOT/'experiments/EXP-032'
def path(name):
 p=checked_output(E,str(name))
 protected=[(ROOT/'experiments'/n).resolve() for n in ['EXP-029','EXP-030','EXP-031']]
 if any(p==x or x in p.parents for x in protected):raise ValueError('historical path protected')
 return p
