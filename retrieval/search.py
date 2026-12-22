import argparse,json,torch,numpy as np
from pathlib import Path
from PIL import Image
from common import *
from models.base import load_model
from retrieval.encode_rules import encode_rule_bank

def run(model,manifest,records,output,template='B',batch_size=16,cache=None):
 output=Path(output);output.mkdir(parents=True,exist_ok=True);source=outdir(config())/'all_5057_rule_texts.jsonl'
 if cache:
  bank=torch.load(cache,map_location='cpu',weights_only=False)
  assert bank['rule_ids']==[r['rule_id'] for r in records] and bank['text_source_sha256']==sha(source) and bank['template']==template
  for k in ['backbone_sha256','finetuned_checkpoint_sha256']:assert bank['metadata'].get(k)==model.metadata.get(k),'stale embedding cache: '+k
  text=bank['features']
 else:text=encode_rule_bank(model,records,template,64)
 assert text.shape==(5057,model.dim)
 lengths=model.token_lengths([r['text_'+template] for r in records]);context=model.metadata['context_length']
 csvwrite(output/'rule_token_audit.csv',[dict(rule_id=r['rule_id'],token_count=n,context_length=context,truncated=n>context) for r,n in zip(records,lengths)])
 torch.save(dict(features=text,rule_ids=[r['rule_id'] for r in records],template=template,text_source_sha256=sha(source),metadata=model.metadata),output/'rule_embeddings.pt')
 embeddings=[];accepted=[];errors=[];start=0;bs=batch_size
 while start<len(manifest):
  current=manifest[start:start+bs];images=[];valid=[]
  for row in current:
   try:
    with Image.open(row['image_path']) as im:images.append(model.preprocess(im.convert('RGB')))
    valid.append(row)
   except Exception as exc:errors.append(dict(image_id=row.get('image_id',''),image_path=row['image_path'],error=str(exc)))
  try:
   if images:
    with torch.no_grad(),torch.autocast(device_type=model.device.type,enabled=model.device.type=='cuda',dtype=torch.float16):v=model.encode_image(torch.stack(images).to(model.device))
    if not torch.isfinite(v).all():raise RuntimeError('nonfinite image embedding')
    embeddings.append(v.float().cpu());accepted+=valid
   start+=len(current)
  except torch.cuda.OutOfMemoryError:
   if bs==1:raise
   bs=max(1,bs//2);torch.cuda.empty_cache()
 if not embeddings:raise RuntimeError('No valid query images')
 image=torch.cat(embeddings);scores=image@text.T
 assert scores.shape==(len(accepted),5057)
 torch.save(dict(features=image,image_ids=[r['image_id'] for r in accepted],metadata=model.metadata),output/'image_embeddings.pt');np.save(output/'scores.npy',scores.numpy());csvwrite(output/'query_manifest.csv',accepted)
 rows=[]
 values,indices=scores.topk(20,dim=1)
 for i,query in enumerate(accepted):
  for rank,(score,k) in enumerate(zip(values[i].tolist(),indices[i].tolist()),1):
   r=records[k];rows.append(dict(image_id=query['image_id'],image_path=query['image_path'],rank=rank,rule_id=r['rule_id'],target_name=r['target_name'],finding=r['finding'],anatomy=r['anatomy'],similarity=score))
 csvwrite(output/'top20_rules.csv',rows);csvwrite(output/'image_errors.csv',errors,fields=['image_id','image_path','error']);jwrite(output/'retrieval_metadata.json',dict(model=model.metadata,template=template,query_count=len(accepted),requested_queries=len(manifest),candidate_rule_count=5057,candidate_rule_ids=[r['rule_id'] for r in records],text_source_sha256=sha(source),full_bank_ranking=True,ground_truth_used_for_retrieval=False))
 return output

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=['eyeclip','biomedclip']);p.add_argument('--device',default='cuda:0');p.add_argument('--checkpoint');p.add_argument('--unfreeze-last',type=int,default=0);p.add_argument('--manifest');p.add_argument('--image');p.add_argument('--split',default='internal_test',choices=['train','validation','internal_test','none']);p.add_argument('--limit',type=int,default=0);p.add_argument('--output',required=True);p.add_argument('--rule-cache');p.add_argument('--template',default='B',choices=['A','B','C']);p.add_argument('--batch-size',type=int,default=16);a=p.parse_args();out=outdir(config())
 if a.image:manifest=[dict(image_id='query_'+sha(a.image),image_path=str(Path(a.image).resolve()))]
 else:
  manifest=csvread(a.manifest or out/'image_inventory.csv')
  if not a.manifest and a.split!='none':ids={r['image_id'] for r in csvread(out/'image_splits.csv') if r['split']==a.split};manifest=[r for r in manifest if r['image_id'] in ids]
 if a.limit:manifest=manifest[:a.limit]
 model=load_model(a.model,a.device,a.checkpoint,unfreeze_last=a.unfreeze_last);run(model,manifest,list(jsonl(out/'all_5057_rule_texts.jsonl')),a.output,a.template,a.batch_size,a.rule_cache)
 print('Full-bank retrieval complete:',a.output,flush=True)
if __name__=='__main__':main()
