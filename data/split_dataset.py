import argparse,random,json
from collections import defaultdict,Counter
from common import *
class UnionFind:
 def __init__(self):self.parent={}
 def find(self,x):
  self.parent.setdefault(x,x)
  if self.parent[x]!=x:self.parent[x]=self.find(self.parent[x])
  return self.parent[x]
 def union(self,a,b):
  a,b=self.find(a),self.find(b)
  if a!=b:self.parent[b]=a

def main(cfg='config/data.yaml'):
 c=config(cfg);out=outdir(c);images=csvread(out/'image_inventory.csv');captions=csvread(out/'caption_inventory.csv');uf=UnionFind();unknown=[]
 for x in images:uf.find(x['image_id'])
 for cap in captions:
  iid=cap['image_id']
  if not iid:continue
  keys=[f'{field}:{cap[field]}' for field in ['pmcid','pmid','article_id'] if cap.get(field)]
  # Patient IDs may be article-local; tie to the document rather than merge patient "1" globally.
  if cap.get('patient_id'):keys.append('patient:'+str((cap.get('pmcid') or cap.get('article_id') or cap.get('document_group'),cap['patient_id'])))
  if c['article_path_grouping'] and cap.get('document_group'):keys.append('document:'+cap['document_group'])
  for key in keys:uf.union(iid,key)
  if not keys:unknown.append(dict(image_id=iid,caption_id=cap['caption_id'],source_line=cap['source_line'],reason='no_article_identifier_or_document_container; grouped_by_image_only'))
 groups=defaultdict(list)
 for im in images:groups[uf.find(im['image_id'])].append(im['image_id'])
 rng=random.Random(c['seed']);items=sorted(groups.items());rng.shuffle(items);items.sort(key=lambda x:-len(x[1]))
 names=['train','validation','internal_test'];ratios=c['split_ratios'];assert abs(sum(ratios)-1)<1e-8
 targets={n:ratios[i]*len(images) for i,n in enumerate(names)};sizes=Counter();assignment={};group_ids={}
 for g,ids in items:
  split=max(names,key=lambda n:(targets[n]-sizes[n])/max(targets[n],1));gid='group_'+digest(sorted(ids))
  for iid in ids:assignment[iid]=split;group_ids[iid]=gid
  sizes[split]+=len(ids)
 rows=[dict(image_id=iid,split=assignment[iid],group_id=group_ids[iid],seed=c['seed']) for iid in sorted(assignment)]
 path=out/'image_splits.csv'
 if path.exists() and csvread(path)!=[{k:str(v) for k,v in x.items()} for x in rows]:raise RuntimeError('Existing fixed split differs. Use a new output directory for a changed data/config snapshot.')
 csvwrite(path,rows);csvwrite(out/'unreliable_grouping.csv',unknown,fields=['image_id','caption_id','source_line','reason'])
 training_feasible={}
 for version in ['A','B','C']:
  pairs=csvread(out/f'dataset_{version}.csv')
  for split in names:csvwrite(out/f'dataset_{version}_{split}.csv',[{**p,'split':split,'group_id':group_ids[p['image_id']]} for p in pairs if assignment[p['image_id']]==split],fields=list(pairs[0])+['split','group_id'] if pairs else ['pair_id','image_id','rule_id','split','group_id'])
  pids={p['image_id'] for p in pairs if assignment[p['image_id']]=='train'}
  neg=csvread(out/'contradictory_pairs.csv');training_feasible[version]=dict(training_images=len(pids),train_images_with_reliable_negative=len(pids & {p['image_id'] for p in neg}))
 for name in ['contradictory_pairs','hard_negative_pairs']:
  pairs=csvread(out/(name+'.csv'))
  for split in names:csvwrite(out/(name+'_'+split+'.csv'),[{**p,'split':split} for p in pairs if assignment.get(p['image_id'])==split],fields=list(pairs[0])+['split'] if pairs else ['pair_id','image_id','rule_id','split'])
 assert all(len({assignment[i] for i in ids})==1 for ids in groups.values())
 jwrite(out/'split_report.json',dict(seed=c['seed'],ratios=ratios,image_counts=dict(sizes),connected_groups=len(groups),largest_group=max(map(len,groups.values())),unreliable_grouping_rows=len(unknown),leakage_checks_passed=True,training_feasibility=training_feasible,grouping='connected components over image pixels, article IDs/PMCID/PMID and document containers (part suffix removed); not random pairs',fixed_split_sha256=sha(path)))
 print('SPLITS',sizes,'FEASIBILITY',training_feasible,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--config',default='config/data.yaml');main(p.parse_args().config)
