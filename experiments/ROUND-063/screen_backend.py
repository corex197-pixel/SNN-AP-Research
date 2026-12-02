"""Reuse fixed five-group screen; add B0/B1 comparisons only after complete paired results."""
import json,importlib.util
from pathlib import Path
R=Path(__file__).resolve().parents[2];spec=importlib.util.spec_from_file_location('round063_inherited_screen',R/'experiments/ROUND-054/screen_workload.py');screen=importlib.util.module_from_spec(spec);spec.loader.exec_module(screen)
def run(dataset,plan,out,objects,guard):
 result=screen.run(dataset,plan,out,objects,guard);root=Path(out);summary=json.loads((root/'screen_summary.json').read_text());gates=json.loads((root/'screen_gates.json').read_text())
 if list(summary)!=['B0','B1','B2','C1','C2'] or result['status']!='SCREEN_COMPLETED':raise ValueError('incomplete five groups')
 comparisons={g:{b:{'correct_count_delta':summary[g]['correct_count']-summary[b]['correct_count'],'accuracy_delta':summary[g]['accuracy']-summary[b]['accuracy'],'SOP_delta':summary[g]['SOP_sample_weighted']-summary[b]['SOP_sample_weighted'],'SOP_reduction':1-summary[g]['SOP_sample_weighted']/summary[b]['SOP_sample_weighted']} for b in ['B0','B1']} for g in ['C1','C2']}
 screen.save(root/'screen_comparisons.json',{'groups':comparisons,'intersection':gates['intersection'],'jaccard':gates['jaccard'],'evidence_scope':'exploratory training-source screen'});return result
