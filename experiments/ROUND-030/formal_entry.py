"""Formal actions remain disabled pending separately established human approval."""
import json,sys,subprocess
from pathlib import Path
from verifier import entry
import remote_identity
ROOT=Path(__file__).resolve().parents[2]
PATHS=['research/ROUND-030-ADMISSION-CONTRACT.json','experiments/EXP-032/source_identity_manifest.json','experiments/EXP-032/evidence_index.json','experiments/EXP-032/candidate_training_admission_lock.json']
def remote_state():
 try:
  commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();remote_identity.verify(commit,PATHS);return True
 except (Exception,):return False
def human_review_authorized():
 # Explicitly fail closed: no trusted machine-verifiable human approval source exists.
 return False
def run(kind,records,index,reader,manifest,source_hash,lock,authorization,runtime_models,callbacks):
 if not human_review_authorized():raise RuntimeError('DENIED:independent_human_approval_unavailable')
 return entry(kind,records,index,reader,manifest,source_hash,lock,authorization,remote_state(),runtime_models,callbacks)
def main():
 if len(sys.argv)!=2 or sys.argv[1] not in ('training','evaluation'):raise SystemExit('invalid action')
 raise PermissionError('No formal actions authorized; independent human review and subsequent explicit authorization required')
if __name__=='__main__':main()
