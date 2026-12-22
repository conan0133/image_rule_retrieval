"""Recover every retained rule; metadata never becomes a disease prompt."""
import argparse,json
from common import *
def main(cfg='config/data.yaml'):
 c=config(cfg);out=outdir(c);rr=rules(c);inventory=[];texts=[]
 for r in rr:
  raw=r['raw'];base={'Finding':r['finding'],'Anatomy':r['anatomy']}
  detail={**base,'Morphology':raw.get('morphology',''),'Location':raw.get('location',''),'Polarity':r['polarity'],'Modality':r['modality'],'Other visual qualifiers':raw.get('visual_qualifiers','')}
  # C is a visual-only serialization of complete available visual fields. Raw rule remains metadata.
  full={k:v for k,v in raw.items() if k in ['finding','anatomy','morphology','location','polarity','modality','visual_qualifiers','severity','size','color','shape','distribution']}
  render=lambda d:'\n'.join(k+': '+(json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else str(v)) for k,v in d.items() if v not in ['',None,[]])
  leak=bool(norm(r['target_name']) and norm(r['target_name']) in norm(r['finding']))
  row={**r,'text_A':render(base),'text_B':render(detail),'text_C':render(full),'possible_identity_word_in_finding':leak,'missing_visual_fields':[k for k in ['morphology','location','visual_qualifiers'] if not raw.get(k)]}
  texts.append(row);inventory.append({k:v for k,v in row.items() if k!='raw'})
 with (out/'all_5057_rule_texts.jsonl').open('w') as f:
  for r in texts:f.write(json.dumps(r,ensure_ascii=False)+'\n')
 csvwrite(out/'rule_inventory.csv',[{k:v for k,v in r.items() if k!='raw'} for r in rr]);csvwrite(out/'rule_text_inventory.csv',inventory)
 jwrite(out/'rule_text_validation.json',dict(rule_count=len(rr),unique_ids=len({r['rule_id'] for r in rr}),templates=['A','B','C'],default='B',identity_fields_in_template=False,possible_identity_word_in_finding=sum(r['possible_identity_word_in_finding'] for r in texts),policy='Do not delete disease-related words inside finding. Missing morphology/location are omitted, not fabricated. C excludes evidence/chapter/etiology/background and retains full original rule in metadata.',refs_sha256=sha(c['kept_refs'])))
 print('Recovered all rules:',len(rr),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',default='config/data.yaml');a=p.parse_args();main(a.config)
