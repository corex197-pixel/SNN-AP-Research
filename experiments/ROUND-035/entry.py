"""Phase A fail-closed entry: no loader or execution until separately implemented and authorized."""
import sys
class AdmissionDenied(RuntimeError):pass
def training_entry():raise AdmissionDenied('BLOCKED: training implementation, confined real entry, GPU admission and separate human authorization are absent')
def evaluation_entry():raise AdmissionDenied('BLOCKED: evaluation implementation, endpoint lock, real entry and separate human authorization are absent')
if __name__=='__main__':
 if len(sys.argv)!=2 or sys.argv[1] not in ('train','evaluate'):raise SystemExit('usage: entry.py train|evaluate')
 try:(training_entry if sys.argv[1]=='train' else evaluation_entry)()
 except AdmissionDenied as e:print(str(e),file=sys.stderr);raise SystemExit(2)
