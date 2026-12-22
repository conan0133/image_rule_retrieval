import torch
from torch import nn
import torch.nn.functional as F
from common import ROOT,config,sha
class ImageRuleModel(nn.Module):
 def __init__(self,backbone,preprocess,tokenizer,dim,metadata):
  super().__init__();self.backbone=backbone;self.preprocess=preprocess;self.tokenizer=tokenizer;self.metadata=metadata;self.dim=dim
  for p in backbone.parameters():p.requires_grad=False
  self.image_adapter=nn.Linear(dim,dim,bias=False);self.text_adapter=nn.Linear(dim,dim,bias=False)
  nn.init.zeros_(self.image_adapter.weight);nn.init.zeros_(self.text_adapter.weight);self.unfrozen=0
 @property
 def device(self):return self.image_adapter.weight.device
 def train(self,mode=True):
  super().train(mode)
  if not self.unfrozen:self.backbone.eval()
  return self
 def raw_image(self,images):return self.backbone.encode_image(images).float()
 def raw_text(self,texts):return self.backbone.encode_text(self.tokenizer(texts).to(self.device)).float()
 def project_image(self,f):return F.normalize(f+self.image_adapter(f),dim=-1)
 def project_text(self,f):return F.normalize(f+self.text_adapter(f),dim=-1)
 def encode_image(self,images):return self.project_image(self.raw_image(images))
 def encode_text(self,texts):return self.project_text(self.raw_text(texts))
 def similarity(self,image_features,text_features):return image_features@text_features.T
 def configure_unfreeze(self,last_n=0):
  if not last_n:return
  if self.metadata['model']=='eyeclip':groups=[self.backbone.visual.transformer.resblocks,self.backbone.transformer.resblocks]
  else:groups=[self.backbone.visual.trunk.blocks,self.backbone.text.transformer.encoder.layer]
  for group in groups:
   if last_n>len(group):raise ValueError('last_n exceeds architecture depth')
   for layer in group[-last_n:]:
    for p in layer.parameters():p.requires_grad=True
  self.unfrozen=last_n
 def trainable_state(self):return {n:p.detach().cpu() for n,p in self.named_parameters() if p.requires_grad}

def load_model(name,device='cuda:0',checkpoint=None,models_config='config/models.yaml',unfreeze_last=0):
 c=config(models_config)['models'][name]
 if name=='eyeclip':
  from models.eyeclip import create
 else:
  from models.biomedclip import create
 model=create(c);model.configure_unfreeze(unfreeze_last)
 if checkpoint:
  ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
  if ck['model_name']!=name:raise ValueError('Checkpoint model mismatch')
  if ck['backbone_sha256']!=model.metadata['backbone_sha256']:raise ValueError('Pretrained backbone differs from checkpoint')
  if ck.get('unfreeze_last',0)!=unfreeze_last:raise ValueError('Resume unfreeze configuration mismatch')
  missing,unexpected=model.load_state_dict(ck['trainable_state'],strict=False)
  expected={n for n,p in model.named_parameters() if p.requires_grad}
  if unexpected or expected-set(ck['trainable_state']):raise ValueError('Incomplete adapter/trainable state')
  model.metadata['finetuned_checkpoint_sha256']=sha(checkpoint)
 return model.float().to(device).eval()
