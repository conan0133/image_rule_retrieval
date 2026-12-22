"""Disease-proxy RuleHit and max-pooled DiseaseHit over the complete bank."""
import argparse,json,numpy as np
from collections import defaultdict,Counter
from common import *
KS=[1,5,10,20]
def load_mapping(path,approvals=None):
 approved={r['rule_id'] for r in csvread(approvals) if truth(r.get('approved'))} if approvals else set();maps={'strict':{},'hierarchical':{}};pending=[]
 for r in csvread(path):
  kind=r['mapping_type'];rid=r['rule_id']
  if kind not in ['exact','synonym','subtype'] or not r['target_id']:continue
  verified=not truth(r.get('manual_review_recommended')) or rid in approved
  if not verified:pending.append(r);continue
  maps['hierarchical'][rid]=r['target_id']
  if kind in ['exact','synonym']:maps['strict'][rid]=r['target_id']
 return maps,pending

def metrics_from_scores(scores,rule_ids,targets,queries,maps):
 rows=[];details=[];aggregate=[]
 for mode,mapping in maps.items():
  group_indices=defaultdict(list)
  for j,rid in enumerate(rule_ids):group_indices[mapping.get(rid,'unmapped_target:'+norm(targets[j]))].append(j)
  group_names=list(group_indices);disease_scores=np.stack([scores[:,ix].max(axis=1) for ix in group_indices.values()],axis=1)
  groups=defaultdict(list)
  for i,q in enumerate(queries):
   gt=q['true_disease_id'];ranks=np.argsort(-scores[i],kind='stable')[:20];dranks=np.argsort(-disease_scores[i],kind='stable')[:20]
   rh=[mapping.get(rule_ids[int(j)])==gt for j in ranks];dh=[group_names[int(j)]==gt for j in dranks]
   record=dict(image_id=q['image_id'],true_disease=q['true_disease'],true_disease_id=gt,mode=mode,**{f'RuleHit@{k}':int(any(rh[:k])) for k in KS},**{f'DiseaseHit@{k}':int(any(dh[:k])) for k in KS});groups[gt].append(record)
   for rank,j in enumerate(ranks,1):details.append(dict(**record,rank=rank,rule_id=rule_ids[int(j)],target_name=targets[int(j)],similarity=float(scores[i,j]),mapped_disease_id=mapping.get(rule_ids[int(j)],''),rule_target_hits=int(mapping.get(rule_ids[int(j)])==gt)))
  cols=[f'{metric}@{k}' for metric in ['RuleHit','DiseaseHit'] for k in KS]
  for gt,items in groups.items():rows.append(dict(mode=mode,disease_id=gt,disease=items[0]['true_disease'],n_images=len(items),**{col:float(np.mean([x[col] for x in items])) for col in cols}))
  selected=[r for r in rows if r['mode']==mode];total=sum(r['n_images'] for r in selected)
  aggregate.append(dict(mode=mode,n_images=total,n_diseases=len(selected),**{col:sum(r[col]*r['n_images'] for r in selected)/total if total else None for col in cols},**{'Macro '+col:float(np.mean([r[col] for r in selected])) if selected else None for col in cols}))
 return aggregate,rows,details

def main(run,approvals=None):
 run=Path(run);c=config();meta=json.loads((run/'retrieval_metadata.json').read_text());rr=list(jsonl(outdir(c)/'all_5057_rule_texts.jsonl'));assert meta['candidate_rule_ids']==[r['rule_id'] for r in rr] and len(rr)==5057
 queries=csvread(run/'query_manifest.csv')
 if not all(q.get('true_disease_id') for q in queries):raise ValueError('External independent disease labels missing')
 maps,pending=load_mapping(c['mapping_csv'],approvals);scores=np.load(run/'scores.npy');aggregate,rows,details=metrics_from_scores(scores,[r['rule_id'] for r in rr],[r['target_name'] for r in rr],queries,maps)
 csvwrite(run/'per_disease_metrics.csv',rows);csvwrite(run/'retrieval_examples.csv',details);jwrite(run/'external_metrics.json',dict(metrics=aggregate,pending_subtype_mapping_rules=len(pending),strict_mapped_rules=len(maps['strict']),hierarchical_mapped_rules=len(maps['hierarchical']),definition='RuleHit is the user-requested target-disease proxy, not proof of visual finding support. DiseaseHit=max rule scores per canonical mapped disease; unmapped target groups remain competitors. Full 5057 rules scored first.',no_label_prefilter=True,mapping_sha256=sha(c['mapping_csv'])));print(aggregate)
 csvwrite(run/'mapping_approval_template.csv',[dict(rule_id=r['rule_id'],target_name=r['target_name'],target_id=r['target_id'],mapping_type=r['mapping_type'],approved='',reviewer='',evidence='') for r in pending],fields=['rule_id','target_name','target_id','mapping_type','approved','reviewer','evidence'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--mapping-approvals');a=p.parse_args();main(a.run,a.mapping_approvals)
