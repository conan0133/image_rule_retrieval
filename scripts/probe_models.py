import argparse,json,traceback,time
import torch
from PIL import Image
from common import *
from models.base import load_model

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=['eyeclip','biomedclip']);p.add_argument('--device',default='cuda:0');a=p.parse_args();out=ROOT/'outputs';start=time.time()
 try:
  model=load_model(a.model,a.device);items=csvread(outdir(config())/'image_inventory.csv')[:2]
  if not items:raise RuntimeError('Phase 1 image inventory missing/empty')
  imgs=torch.stack([model.preprocess(Image.open(x['image_path']).convert('RGB')) for x in items]).to(a.device)
  with torch.no_grad():i=model.encode_image(imgs);t=model.encode_text(['Finding: Corneal epithelial defect.\nAnatomy: cornea','Finding: Pigmented conjunctival lesion.\nAnatomy: conjunctiva']);s=model.similarity(i,t)
  assert i.shape==t.shape==(2,512) and torch.isfinite(s).all() and not torch.allclose(t[0],t[1])
  result=dict(status='success',model=a.model,image_shape=list(i.shape),text_shape=list(t.shape),similarity=s.tolist(),metadata=model.metadata,elapsed_seconds=time.time()-start)
 except Exception as exc:result=dict(status='blocked',model=a.model,error=str(exc),traceback=traceback.format_exc());print(result['traceback'])
 jwrite(out/f'{a.model}_probe.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
 if result['status']!='success':raise SystemExit(1)
if __name__=='__main__':main()
