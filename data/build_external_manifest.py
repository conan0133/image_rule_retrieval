"""Existing 11 disease labels from TWO datasets; no guessed paths or labels."""
import argparse,json
from collections import defaultdict,Counter
from common import *
from data.build_training_pairs import ImageResolver

def main(cfg='config/data.yaml'):
 c=config(cfg);out=outdir(c);mapping=csvread(c['mapping_csv']);target_meta={r['target_id']:r['target_disease'] for r in mapping if r.get('target_id')}
 # Existing mapping generator is read as AST literals only: never executed or rewritten.
 import ast
 module=ast.parse(Path(c['mapping_script']).read_text());targets=None
 for st in module.body:
  if isinstance(st,ast.AnnAssign) and isinstance(st.target,ast.Name) and st.target.id=='TARGETS':targets=ast.literal_eval(st.value)
 if targets is None:raise RuntimeError('Cannot recover explicit existing target vocabulary')
 rawmap={(x['dataset'],x['raw_label']):(x['target_id'],x['target_disease']) for x in targets}
 training={r['image_id'] for r in csvread(out/'image_inventory.csv')};resolver=ImageResolver(c);found=defaultdict(list);exclusions=[]
 for r in csvread(c['source_labels']):
  key=(r['dataset'],r['raw_label'])
  if key not in rawmap or r['label_field']!='directory_class':continue
  im=resolver.resolve({'absolute_path':r['image_path']});tid,disease=rawmap[key]
  record=dict(image_id=im['image_id'],image_path=im['image_path'],dataset=r['dataset'],raw_label=r['raw_label'],true_disease=disease,true_disease_id=tid,label_source=r['evidence_source'],file_sha256=im.get('file_sha256',''),pixel_sha256=im.get('pixel_sha256',''))
  if not im['valid']:exclusions.append({**record,'reason':im['error']})
  elif im['image_id'] in training:exclusions.append({**record,'reason':'overlap_with_entire_judge_corpus'})
  else:found[im['image_id']].append(record)
 final=[]
 for iid,rows in sorted(found.items()):
  if len({r['true_disease_id'] for r in rows})>1:
   exclusions.extend({**r,'reason':'duplicate_image_conflicting_disease_labels'} for r in rows);continue
  final.append(rows[0]);exclusions.extend({**r,'reason':'duplicate_image_same_label'} for r in rows[1:])
 csvwrite(out/'external_test_manifest.csv',final,fields=list(final[0]) if final else ['image_id','image_path','dataset','raw_label','true_disease','true_disease_id','label_source']);csvwrite(out/'external_exclusions.csv',exclusions)
 csvwrite(out/'external_manifest_template.csv',[],fields=['image_id','image_path','dataset','raw_label','true_disease','true_disease_id','article_id','patient_id','label_source'])
 jwrite(out/'external_report.json',dict(images=len(final),diseases=dict(Counter(r['true_disease'] for r in final)),datasets=dict(Counter(r['dataset'] for r in final)),exclusions=dict(Counter(r['reason'] for r in exclusions)),overlap_check='decoded RGB hash against ALL Judge images, including validation/test',limitation='Exact decoded-content dedup, not patient identity or near-duplicate/resized/cropped detection; existing web/augmented dataset labels are not independently clinically validated.',mapping_sha256=sha(c['mapping_csv'])))
 print('External independent manifest',len(final),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',default='config/data.yaml');main(p.parse_args().config)
