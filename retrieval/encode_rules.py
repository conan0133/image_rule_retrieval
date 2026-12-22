import argparse,torch,json,time
from common import *
from models.base import load_model

def encode_rule_bank(model,records,template='B',batch_size=64):
 assert len(records)==5057 and len({r['rule_id'] for r in records})==5057
 results=[];pos=0;bs=batch_size
 while pos<len(records):
  chunk=records[pos:pos+bs]
  try:
   with torch.no_grad(),torch.autocast(device_type=model.device.type,enabled=model.device.type=='cuda',dtype=torch.float16):features=model.encode_text([r['text_'+template] for r in chunk])
   assert torch.isfinite(features).all();results.append(features.float().cpu());pos+=len(chunk)
  except torch.cuda.OutOfMemoryError:
   if bs==1:raise
   bs=max(1,bs//2);torch.cuda.empty_cache()
 return torch.cat(results)
def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=['eyeclip','biomedclip']);p.add_argument('--device',default='cuda:0');p.add_argument('--template',default='B',choices=['A','B','C']);p.add_argument('--checkpoint');p.add_argument('--output');p.add_argument('--batch-size',type=int,default=64);p.add_argument('--unfreeze-last',type=int,default=0);a=p.parse_args()
 model=load_model(a.model,a.device,a.checkpoint,unfreeze_last=a.unfreeze_last);source=outdir(config())/'all_5057_rule_texts.jsonl';rr=list(jsonl(source));features=encode_rule_bank(model,rr,a.template,a.batch_size)
 target=Path(a.output) if a.output else ROOT/'outputs'/f'{a.model}_rules_{a.template}_{"finetuned" if a.checkpoint else "zeroshot"}.pt'
 torch.save(dict(features=features,rule_ids=[r['rule_id'] for r in rr],template=a.template,text_source_sha256=sha(source),metadata=model.metadata),target)
 print('Saved',tuple(features.shape),target,flush=True)
if __name__=='__main__':main()
