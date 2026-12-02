"""Fail-closed placeholder; actual GPU screening entry is not yet integrated."""
import sys
if __name__=='__main__':
 print('EXP-036 SCREENING BLOCKED: no production worker, object admission or independent-review binding has been implemented; no GPU execution is permitted.',file=sys.stderr)
 raise SystemExit(2)
