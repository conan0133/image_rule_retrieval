"""Internal weak-supervision retrieval relevance, NOT independent disease truth."""
import argparse,json,numpy as np
from collections import defaultdict
from common import *
KS=[1,5,10,20]
def main(run):
 run=Path(run);meta=json.loads((run/'retrieval_metadata.json').read_text());assert meta['candidate_rule_count']==5057
 ids=meta['candidate_rule_ids'];scores=np.load(run/'scores.npy');queries=csvread(run/'query_manifest.csv');prepared=outdir(config());gold=defaultdict(set);strict=defaultdict(set)
 for p in csvread(prepared/'all_positive_pairs.csv'):
  if p['image_id'] and p['rule_id']:
   gold[p['image_id']].add(p['rule_id'])
   if false(p['requires_review']) and false(p['human_review_required']) and truth(p['medical_decision_valid']) and p['quote_validation_status'] in ['exact','repaired_exact']:strict[p['image_id']].add(p['rule_id'])
 metrics=[];examples=[]
 for label,relevance in [('all_known_support',gold),('review_free_support',strict)]:
  hits={k:[] for k in KS}
  for i,q in enumerate(queries):
   truthset=relevance[q['image_id']]
   if not truthset:continue
   ranking=np.argsort(-scores[i],kind='stable')[:20];found=[ids[int(j)] in truthset for j in ranking]
   for k in KS:hits[k].append(any(found[:k]))
   examples.append(dict(image_id=q['image_id'],relevance=label,known_positive_rule_ids=sorted(truthset),**{f'JudgeSupportedRuleHit@{k}':any(found[:k]) for k in KS}))
  metrics.append(dict(relevance=label,n_images=len(hits[1]),**{f'JudgeSupportedRuleHit@{k}':float(np.mean(v)) if v else None for k,v in hits.items()}))
 jwrite(run/'internal_metrics.json',dict(metrics=metrics,definition='Top-K contains an exact Judge-supported rule_id; this is caption-derived weak-supervision retrieval relevance, not independent visual validation or disease ground truth.',disease_metrics_status='not_computed_no_independent_internal_disease_labels',candidate_rules=5057));csvwrite(run/'internal_hits.csv',examples);print(metrics)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',required=True);main(p.parse_args().run)
