from pathlib import Path
import sys,torch
from common import ROOT,sha
from models.base import ImageRuleModel

def create(c):
 sys.path.insert(0,c['implementation'])
 import eyeclip
 from eyeclip.model import build_model
 from eyeclip.clip import _transform
 p=Path(c['checkpoint']);p=p if p.is_absolute() else ROOT/p
 if not p.is_file():raise FileNotFoundError('Official EyeCLIP checkpoint missing: '+str(p))
 ck=torch.load(p,map_location='cpu',weights_only=False)
 state=ck.get('model_state_dict',ck.get('state_dict',ck));state={k.removeprefix('module.'):v for k,v in state.items()};del ck
 for key in ['token_embedding.weight','text_projection','transformer.resblocks.0.attn.in_proj_weight']:
  if key not in state:raise RuntimeError('Checkpoint lacks text tower: '+key)
 # Official build_model uses strict=False internally; explicitly verify every key here.
 model=build_model(dict(state)).float();model.load_state_dict(state,strict=True)
 dim=model.text_projection.shape[1];assert dim==model.visual.proj.shape[1]==c['feature_dim']
 tokens=lambda texts:eyeclip.tokenize(texts,context_length=model.context_length,truncate=True)
 meta=dict(model='eyeclip',checkpoint=str(p),version=c['checkpoint_version'],backbone_sha256=sha(p),feature_dim=dim,context_length=model.context_length,official_code=str(Path(eyeclip.__file__).resolve()),code_sha256=sha(Path(c['implementation'])/'eyeclip/model.py'),strict_state_load=True,preprocess='official Resize/CenterCrop/RGB/CLIP normalization')
 wrapped=ImageRuleModel(model,_transform(model.visual.input_resolution),tokens,dim,meta)
 from eyeclip.clip import _tokenizer
 wrapped.token_lengths=lambda texts:[len(_tokenizer.encode(t))+2 for t in texts]
 return wrapped
