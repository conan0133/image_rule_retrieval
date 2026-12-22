"""Unknown pairs never enter denominators or negative penalties."""
import torch,math
from torch import nn
import torch.nn.functional as F

def masked_multi_positive(similarity,positive_weights,negative_mask,temperature=0.07):
 pos=positive_weights>0;neg=negative_mask.bool() & ~pos
 # Per-positive denominators contain this positive and ONLY judged negatives.
 # Other positives do not compete with each other. Unknown entries have zero gradient.
 logits=similarity.float()/temperature;terms=[];weights=[]
 for i in range(logits.shape[0]):
  if not pos[i].any() or not neg[i].any():continue
  negative_lse=torch.logsumexp(logits[i,neg[i]],dim=0)
  for j in torch.where(pos[i])[0]:
   terms.append(F.softplus(negative_lse-logits[i,j]));weights.append(positive_weights[i,j])
 if not terms:return similarity.sum()*0,0
 w=torch.stack(weights);return (torch.stack(terms)*w).sum()/w.sum(),len(terms)

class MultiPositiveLoss(nn.Module):
 def __init__(self,mode='hybrid_pu',temperature=0.07,variance_weight=0.1):super().__init__();self.mode=mode;self.temperature=temperature;self.variance_weight=variance_weight
 def forward(self,image_features,text_features,positive_weights,negative_mask):
  s=image_features@text_features.T;contrastive,n=masked_multi_positive(s,positive_weights,negative_mask,self.temperature)
  if self.mode=='masked_contrastive':return contrastive,dict(contrastive_terms=n,alignment=0.,variance=0.)
  if self.mode!='hybrid_pu':raise ValueError(self.mode)
  # Quality weights are absolute (normalization by pair count), so uniformly reviewed
  # batches do not cancel the intended .25 reduction in supervision strength.
  pos=positive_weights>0;alignment=((1-s)*positive_weights).sum()/pos.sum().clamp_min(1)
  def variance(f):
   if len(f)<2:return f.sum()*0
   f=f.float()*math.sqrt(f.shape[-1]);return F.relu(1-torch.sqrt(f.var(dim=0,unbiased=False)+1e-4)).mean()
  reg=(variance(image_features)+variance(text_features))/2
  return alignment+self.variance_weight*reg+contrastive,dict(contrastive_terms=n,alignment=float(alignment.detach()),variance=float(reg.detach()))
