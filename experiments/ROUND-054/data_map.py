"""Explicit mapping from original sample IDs to positions, independent of ordering."""
def positions(actual_ids,desired_ids):
 values=[int(x) for x in actual_ids];desired=[int(x) for x in desired_ids]
 if len(values)!=45000 or len(set(values))!=45000 or len(desired)!=len(set(desired)):raise ValueError('invalid sample ID set')
 mapping={x:i for i,x in enumerate(values)}
 if any(x not in mapping for x in desired):raise ValueError('fixed sample ID missing')
 return [mapping[x] for x in desired]
