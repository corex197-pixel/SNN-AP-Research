"""Fixed C2 historical activity validation without image or model access."""
def validate_activity(activity,candidates,expected_ids):
 counts=activity.get('counts',[]);scores=activity.get('scores',[]);den=activity.get('denominator',0)
 if activity.get('ids')!=expected_ids or activity.get('batch_sizes')!=[64]*8 or len(counts)!=256 or len(scores)!=256 or den!=524288:raise PermissionError('C2 activity coverage mismatch')
 if any(not isinstance(x,(int,float)) or x<0 or x>den or not float(x).is_integer() or scores[i]!=x/den for i,x in enumerate(counts)):raise PermissionError('C2 activity score mismatch')
 order=sorted(range(256),key=lambda i:(scores[i],i))
 if activity.get('score_order')!=order or activity.get('selected_order')!=order[:16] or sorted(order[:16])!=candidates.get('C2_deleted') or candidates.get('C2_sha256')!='102773611cc5608f3f80aaec8bc718d2e313191d5df9daf034126e2156c23ed1':raise PermissionError('C2 activity ranking mismatch')
 return True
