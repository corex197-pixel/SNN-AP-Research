"""Test-only failure injection into the real confined worker before dataset access."""
import sys
from pathlib import Path
import worker

def deny(*args,**kwargs):raise PermissionError('synthetic landlock failure')
def unreachable(*args,**kwargs):raise AssertionError('training boundary reached')
worker.restrict=deny
try:worker.run(sys.argv[1],sys.argv[2],unreachable)
except PermissionError as e:
 if str(e)!='synthetic landlock failure':raise
 print('ACTUAL_WORKER_REFUSED_BEFORE_DATASET')
else:raise SystemExit('isolation failure incorrectly accepted')
