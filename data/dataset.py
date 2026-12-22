from collections import defaultdict
import json,torch
from PIL import Image
from common import *
class RetrievalDataset:
 def __init__(self,version='A',split='train',negative_types=('contradictory',)):
  out=outdir(config());self.positives=defaultdict(dict);self.negatives=defaultdict(set);self.paths={};self.pair_sources=defaultdict(list)
  for p in csvread(out/f'dataset_{version}_{split}.csv'):
   iid=p['image_id'];rid=p['rule_id'];self.positives[iid][rid]=max(self.positives[iid].get(rid,0),float(p['sample_weight']));self.paths[iid]=p['image_path'];self.pair_sources[(iid,rid)].append(p['pair_id'])
  known=defaultdict(set)
  for p in csvread(out/'all_positive_pairs.csv'):known[p['image_id']].add(p['rule_id'])
  for name in negative_types:
   for p in csvread(out/f'{name}_pairs_{split}.csv'):
    if p['rule_id'] not in known[p['image_id']]:self.negatives[p['image_id']].add(p['rule_id'])
  self.ids=sorted(self.positives)
 def __len__(self):return len(self.ids)
 def batch(self,ids,model,rules,error_file):
  valid=[];images=[]
  for iid in ids:
   try:
    with Image.open(self.paths[iid]) as im:images.append(model.preprocess(im.convert('RGB')))
    valid.append(iid)
   except Exception as exc:
    with open(error_file,'a') as f:f.write(json.dumps(dict(image_id=iid,image_path=self.paths[iid],error=str(exc)))+'\n')
  if not valid:return None
  # All version-selected positive rules for every image are present, without per-image cap.
  rids=sorted({r for iid in valid for r in self.positives[iid]}|{r for iid in valid for r in self.negatives[iid]})
  w=torch.tensor([[self.positives[iid].get(r,0) for r in rids] for iid in valid],device=model.device)
  neg=torch.tensor([[r in self.negatives[iid] and r not in self.positives[iid] for r in rids] for iid in valid],device=model.device)
  return torch.stack(images).to(model.device),[rules[r] for r in rids],w,neg,valid,rids
