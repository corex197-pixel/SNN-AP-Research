"""Future formal entry is deliberately inert in phase A; guard is shared by CPU negative tests."""
import sys,json
from pathlib import Path
from verifier import contract,filehash,entry,CONTRACT_SHA
ROOT=Path(__file__).resolve().parents[2];E=ROOT/'experiments/EXP-030'
def run(kind,records,index,reader,manifest,source_hash,lock,authorization,remote_matches,runtime_models,callbacks):
 return entry(kind,records,index,reader,manifest,source_hash,lock,authorization,remote_matches,runtime_models,callbacks)
def main():
 kind=sys.argv[1];assert kind in ('training','evaluation')
 # Stage A has no human-reviewed authorization record and no formal-action callback.
 lock=json.loads((E/'candidate_training_admission_lock.json').read_text()) if (E/'candidate_training_admission_lock.json').exists() else {}
 raise PermissionError('Stage A only: independent review and explicit new user authorization are required; formal entry is inert.')
if __name__=='__main__':main()
