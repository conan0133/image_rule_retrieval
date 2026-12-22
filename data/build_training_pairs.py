"""Streaming top-level Judge audit, exact rule linkage and decoded-image deduplication."""
import argparse,json,re,hashlib,time
from collections import Counter,defaultdict
from PIL import Image,ImageOps
from common import *
QUALITY=['requires_review','human_review_required','coverage_eligible','full_rule_coverage_eligible','high_confidence_dataset_eligible','medical_decision_valid','quote_validation_status','visual_finding_evidence_present','meaningful_visual_support']
class RuleIndex:
 def __init__(self,rr):
  self.byid={r['rule_id']:r for r in rr};self.bykey=defaultdict(list)
  for r in rr:self.bykey[self.key(r['source_file'],r['target_name'],r['finding'],r['anatomy'])].append(r['rule_id'])
 def key(self,*v):return tuple(norm(x).replace('\\','/') for x in v)
 def resolve(self,r):
  rid=r.get('rule_id');key=self.key(r.get('rule_source_file'),r.get('rule_disease'),r.get('rule_finding'),r.get('rule_anatomy'))
  candidates=self.bykey.get(key,[])
  if rid in self.byid:
   x=self.byid[rid]
   if norm(r.get('rule_finding'))!=norm(x['finding']) or norm(r.get('rule_disease'))!=norm(x['target_name']):return '', 'rule_id_content_conflict',[rid]
   return rid,'exact_rule_id',[rid]
  # Judge fingerprints include retrieval-only fields/legacy IDs absent from kept refs.
  # No synthetic fingerprint or reduced, anatomy-free guess is used.
  candidates=[rid for rid in candidates if all(not r.get('rule_'+k) or norm(r['rule_'+k])==norm(self.byid[rid][k]) for k in ['modality','polarity'])]
  if len(candidates)==1:return candidates[0],'unique_full_source_target_finding_anatomy',candidates
  return '', 'ambiguous_identity' if candidates else 'unmatched_identity',candidates
class ImageResolver:
 def __init__(self,c):self.c=c;self.cache={}
 def resolve(self,meta):
  raw=meta.get('_raw_csv_row') or {};candidates=[]
  for owner in [meta,raw]:
   for k in ['absolute_path','local_path','image_path','orig_path','path','impath']:
    if not owner.get(k):continue
    p=Path(str(owner[k]));candidates+=([p] if p.is_absolute() else [Path(root)/p for root in self.c['image_roots']])
  existing=list(dict.fromkeys(str(p.resolve()) for p in candidates if p.is_file()))
  if not existing:return dict(image_id='',image_path='',valid=False,error='missing_file',attempted_paths=[str(p) for p in candidates])
  found=[]
  for path in existing:
   if path not in self.cache:
    try:
     with Image.open(path) as im:
      im=ImageOps.exif_transpose(im).convert('RGB');im.load();width,height=im.size
      pixel=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
     self.cache[path]=dict(image_id='img_'+pixel,image_path=path,pixel_sha256=pixel,file_sha256=sha(path),width=width,height=height,valid=True,error='')
    except Exception as exc:self.cache[path]=dict(image_id='',image_path=path,valid=False,error=type(exc).__name__+': '+str(exc))
   found.append(self.cache[path])
  valid=[r for r in found if r['valid']]
  if len({r['image_id'] for r in valid})>1:return dict(image_id='',image_path='',valid=False,error='ambiguous_paths_different_images',attempted_paths=existing)
  return valid[0] if valid else found[0]
def grouping(meta):
 raw=meta.get('_raw_csv_row') or {};ids={}
 for field in ['article_id','pmcid','pmid','patient_id']:
  ids[field]=str(meta.get(field) or raw.get(field) or raw.get(field.upper()) or '')
 orig=meta.get('orig_path','');parts=Path(orig).parts
 m=re.search(r'\bPMC\d+\b',orig,re.I)
 if m and not ids['pmcid']:ids['pmcid']=m.group().upper()
 document=''
 if 'figures' in parts:
  document='/'.join(parts[:parts.index('figures')]);document=re.sub(r'_part\d+$','',document)
 elif len(parts)>1:document='/'.join(parts[:-1])
 return dict(**ids,document_group=document,grouping_method='explicit_identifier' if any(ids.values()) else 'source_document_container' if document else 'image_only')
def main(cfg='config/data.yaml'):
 c=config(cfg);out=outdir(c);rr=rules(c);idx=RuleIndex(rr);resolver=ImageResolver(c)
 rawcounts=Counter();counts=Counter();methods=Counter();datasets=Counter();quality=defaultdict(Counter);missing=[];unmatched=[];captions=[];pairs={};duplicates=[];image_sources=defaultdict(list);fp_ids=defaultdict(set);positive_raw=[]
 with open(c['judge_jsonl'],'rb') as f,(out/'judge_records.jsonl').open('w') as jf:
  offset=0
  for line_no,line in enumerate(f,1):
   if not line.strip():offset+=len(line);continue
   obj=json.loads(line);meta=obj['caption_meta'];dataset=obj['dataset'];image=resolver.resolve(meta);orig=meta.get('orig_path','');cap=meta.get('caption_clean','');cid='cap_'+digest([image['image_id'] or orig,cap]);groups=grouping(meta)
   counts['caption_records']+=1;datasets[dataset]+=1
   if image['valid']:counts['valid_image_caption_records']+=1;image_sources[image['image_id']].append(dict(dataset=dataset,orig_path=orig,image_path=image['image_path'],caption_id=cid,line_no=line_no,**groups))
   else:missing.append(dict(line_no=line_no,dataset=dataset,orig_path=orig,**image))
   caption=dict(caption_id=cid,source_line=line_no,source_byte_offset=offset,dataset=dataset,orig_path=orig,caption_clean=cap,image_id=image['image_id'],image_path=image['image_path'],image_valid=image['valid'],**groups);captions.append(caption)
   for j,r in enumerate(obj['judge']['results']):
    rawcounts[r.get('decision','')]+=1;d=decision(r.get('decision'));counts['judge_results']+=1;rid,method,candidates=idx.resolve(r);methods[method]+=1
    for k in QUALITY:quality[k][str(r.get(k))]+=1
    if rid and r.get('rule_fingerprint'):fp_ids[r['rule_fingerprint']].add(rid)
    rule=idx.byid.get(rid,{});pid='pair_'+digest([cid,rid or [r.get('rule_fingerprint'),r.get('rule_id'),r.get('rule_source_file'),r.get('rule_finding')]])
    row=dict(pair_id=pid,**caption,judge_result_index=j,judge_rule_id=r.get('rule_id',''),rule_id=rid,rule_fingerprint=r.get('rule_fingerprint',''),target_name=rule.get('target_name',r.get('rule_disease','')),finding=rule.get('finding',r.get('rule_finding','')),anatomy=rule.get('anatomy',r.get('rule_anatomy','')),decision=d,raw_decision=r.get('decision'),identity_method=method,identity_candidates=candidates,**{k:r.get(k) for k in QUALITY})
    row['sample_weight'] = (
    c['weights']['strong']
    if d == 'strong support'
    else c['weights']['weak']
    )
    jf.write(json.dumps(dict(**row,judge_evidence={k:v for k,v in r.items() if k not in ['model_original','model_response_status']}),ensure_ascii=False)+'\n')
    if not rid:unmatched.append(dict(pair_id=pid,source_line=line_no,judge_result_index=j,decision=d,identity_method=method,candidates=candidates,judge_rule_id=r.get('rule_id',''),fingerprint=r.get('rule_fingerprint','')))
    if d not in ['strong support','weak support']:continue
    positive_raw.append(row)
    if pid in pairs:
     old=pairs[pid];duplicates.append(dict(pair_id=pid,source_line=line_no,kept_source_line=old['source_line'],decision=d,previous_decision=old['decision']))
     old['source_records'].append([line_no,j,d,dataset]);old['annotation_conflict']|=d!=old['decision']
     # Do not increase quality by choosing the most favorable repeated judgment.
     for k in ['requires_review','human_review_required']:old[k]=not(false(old[k]) and false(row[k]))
     old['sample_weight']=min(old['sample_weight'],row['sample_weight'])
    else:pairs[pid]={**row,'source_records':[[line_no,j,d,dataset]],'annotation_conflict':False}
   offset+=len(line)
   if line_no%1000==0:print('Audited captions',line_no,flush=True)
 counts['physical_lines']=line_no
 normalized=Counter()
 for k,v in rawcounts.items():normalized[decision(k)]+=v
 assert dict(normalized)==c['expected_decisions'],('Observed counts differ; do not massage data',normalized)
 assert not any(len(v)>1 for v in fp_ids.values()),'Fingerprint links conflict: manual audit required'
 pos=list(pairs.values());valid=[p for p in pos if p['image_valid'] and p['rule_id'] and p['caption_clean'].strip()]
 # Review status
 review_required = lambda p: (
  not false(p.get('requires_review'))
  or not false(p.get('human_review_required'))
 )

 # Shared quality requirements
 quality_safe = lambda p: (
  not p['annotation_conflict']
  and truth(p.get('medical_decision_valid'))
  and p.get('quote_validation_status') in c['accepted_quote_status']
 )

 # A: Strong support, excluding review-required relationships
 A = [
  p for p in valid
  if p['decision'] == 'strong support'
  and not review_required(p)
  and quality_safe(p)
 ]

 # B: Strong + Weak support, including review-required relationships
 B = [
  p for p in valid
  if quality_safe(p)
 ]

 # C: Same positive pairs as B, with review-required pairs downweighted
 C = []
 for p in B:
  cp = dict(p)
  if review_required(p):
   cp['sample_weight'] *= c['weights']['review_multiplier']
  C.append(cp)

 # B and C must contain exactly the same positive pairs
 assert {p['pair_id'] for p in B} == {p['pair_id'] for p in C}, (
  'Dataset B and C positive pairs differ!'
 )
 for name,rows in [('all_positive_pairs',pos),('strong_pairs',[p for p in pos if p['decision']=='strong support']),('weak_pairs',[p for p in pos if p['decision']=='weak support']),('dataset_A',A),('dataset_B',B),('dataset_C',C)]:csvwrite(out/(name+'.csv'),rows,fields=list(pos[0]))
 csvwrite(out/'caption_inventory.csv',captions);csvwrite(out/'missing_images.csv',missing,fields=list(dict.fromkeys(k for r in missing for k in r)) or ['source_line','orig_path','error']);csvwrite(out/'duplicate_pairs.csv',duplicates,fields=['pair_id','source_line','kept_source_line','decision','previous_decision']);csvwrite(out/'identity_issues.csv',unmatched)
 inv=[];dups=[]
 for iid,src in sorted(image_sources.items()):
  paths=sorted({s['image_path'] for s in src});im=resolver.cache[paths[0]];inv.append({**im,'paths':paths,'caption_ids':sorted({s['caption_id'] for s in src}),'sources':src})
  for path in paths[1:]:dups.append(dict(image_id=iid,canonical_path=paths[0],duplicate_path=path,file_sha256=resolver.cache[path]['file_sha256'],dedup_method='decoded_RGB_pixels'))
 csvwrite(out/'image_inventory.csv',inv);csvwrite(out/'duplicate_images.csv',dups,fields=['image_id','canonical_path','duplicate_path','file_sha256','dedup_method'])
 jwrite(out/'fingerprint_aliases.json',{k:next(iter(v)) for k,v in fp_ids.items()})
 report=dict(**counts,raw_decisions=dict(rawcounts),normalized_decisions=dict(normalized),raw_support_relationships=len(positive_raw),deduplicated_caption_rule_pairs=len(pos),valid_positive_pairs=len(valid),independent_images=len(inv),positive_images=len({p['image_id'] for p in valid}),positive_rules=len({p['rule_id'] for p in valid}),usable_strong=sum(p['decision']=='strong support' for p in valid),usable_weak=sum(p['decision']=='weak support' for p in valid),dataset_sizes={'A':len(A),'B':len(B),'C':len(C)},A_intersection_high_confidence=sum(truth(p['high_confidence_dataset_eligible']) for p in A),strong_intersection_high_confidence_raw=sum(truth(p['high_confidence_dataset_eligible']) for p in positive_raw if p['decision']=='strong support'),review_positive_pairs=sum(not false(p['requires_review']) or not false(p['human_review_required']) for p in pos),dataset_sources=dict(datasets),image_path_validity=counts['valid_image_caption_records']/counts['caption_records'],identity_methods=dict(methods),identity_success_rate=sum(v for k,v in methods.items() if k.startswith(('exact','unique')))/counts['judge_results'],quality_fields={k:dict(v) for k,v in quality.items()},image_errors=len(missing),duplicate_image_files=len(dups),duplicate_pairs=len(duplicates),rules=len(rr),judge_sha256=sha(c['judge_jsonl']),refs_sha256=sha(c['kept_refs']),notes=['Raw decisions use underscores in actual file; canonical decisions use spaces. Top-level only.','No disease filtering. All 5057 rules retained.','Judge fingerprint includes legacy retrieval metadata; unique full composite provides independently auditable crosswalk, ambiguous identities excluded.','C review weight is multiplicative: strong review=.25; weak review=.125.','Support is caption-based supervision, not independent visual-ground-truth adjudication.'])
 jwrite(out/'pair_quality_report.json',report);print(json.dumps({k:report[k] for k in ['raw_support_relationships','valid_positive_pairs','independent_images','dataset_sizes','identity_methods']},indent=2),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',default='config/data.yaml');a=p.parse_args();main(a.config)
