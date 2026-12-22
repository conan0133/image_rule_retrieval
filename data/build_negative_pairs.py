"""Verified negatives only. Missing mention is NOT evidence of absence."""
import argparse
from collections import Counter
from common import *
def main(cfg='config/data.yaml'):
 c=config(cfg);out=outdir(c);positives={(r['image_id'],r['rule_id']) for r in csvread(out/'all_positive_pairs.csv') if r['image_id'] and r['rule_id']}
 pools={'contradictory':{},'hard':{}};excluded=[];reason=Counter();raw=Counter()
 for r in jsonl(out/'judge_records.jsonl'):
  d=r['decision']
  if d not in ['contradictory','related but nonsupportive']:continue
  raw[d]+=1;j=r['judge_evidence'];cons=j.get('decision_component_consistency') or {};components=j.get('rule_components') or []
  why=[]
  if not r['image_valid']:why.append('invalid_image')
  if not r['rule_id']:why.append('unresolved_rule')
  if not false(r['requires_review']) or not false(r['human_review_required']):why.append('review_required')
  if not truth(r['medical_decision_valid']) or r['quote_validation_status'] not in c['accepted_quote_status']:why.append('invalid_medical_or_quote')
  if not false(cons.get('requires_review')) or decision(cons.get('llm_decision'))!=d:why.append('decision_component_inconsistent_or_unknown')
  if (r['image_id'],r['rule_id']) in positives:why.append('known_positive_same_image')
  conflicts=set(cons.get('verified_conflicts') or [])
  grounded=[x for x in components if x.get('component_id') in conflicts and x.get('status')=='conflict' and x.get('requirement')=='required' and x.get('same_target') is True and x.get('caption_quote') and x['caption_quote'] in r['caption_clean']]
  if not grounded:why.append('no_grounded_explicit_required_conflict; missing_or_partial_is_not_negation')
  if why:
   reason.update(why);excluded.append(dict(pair_id=r['pair_id'],source_line=r['source_line'],decision=d,exclusion_reasons=why));continue
  row={k:v for k,v in r.items() if k!='judge_evidence'};row.update(negative_type='contradictory' if d=='contradictory' else 'hard',sample_weight=1.0,negative_evidence=j,selection_basis='review-free verified conflict of required component with verbatim same-target caption evidence')
  pools[row['negative_type']].setdefault((r['image_id'],r['rule_id']),row)
 fields=list(next(iter(pools['contradictory'].values()),{})) or ['pair_id','image_id','rule_id','negative_type','negative_evidence']
 csvwrite(out/'contradictory_pairs.csv',pools['contradictory'].values(),fields=fields);csvwrite(out/'hard_negative_pairs.csv',pools['hard'].values(),fields=fields);csvwrite(out/'negative_exclusions.csv',excluded)
 report=dict(raw_candidates=dict(raw),reliable_contradictory=len(pools['contradictory']),usable_hard_negatives=len(pools['hard']),exclusion_counts=dict(reason),known_positive_veto_scope='all strong/weak, including review-required, across all captions sharing decoded image hash',unknown_rules_policy='never sampled',hard_negative_policy='Require explicit grounded core/required conflict; absence of description alone excluded. Zero is legitimate; no LLM used.')
 jwrite(out/'negative_quality_report.json',report);print(report,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',default='config/data.yaml');main(p.parse_args().config)
