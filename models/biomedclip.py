from pathlib import Path
import os,json,copy
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
import torch,open_clip
from open_clip.factory import _MODEL_CONFIGS
from transformers import AutoTokenizer
from common import sha
from models.base import ImageRuleModel

def create(c):
 root=Path(c['snapshot']);token=Path(c['tokenizer_snapshot']);weights=root/'open_clip_pytorch_model.bin'
 for p in [weights,root/'open_clip_config.json',token/'config.json',token/'vocab.txt']:
  if not p.is_file():raise FileNotFoundError('Missing local BioMedCLIP dependency: '+str(p))
 conf=json.loads((root/'open_clip_config.json').read_text());cfg=copy.deepcopy(conf['model_cfg']);cfg['text_cfg']['hf_model_name']=str(token);cfg['text_cfg']['hf_tokenizer_name']=str(token)
 key='local-biomedclip-retrieval';_MODEL_CONFIGS[key]=cfg
 model,_,preprocess=open_clip.create_model_and_transforms(key,pretrained=None,pretrained_hf=False,**{'image_mean':conf['preprocess_cfg']['mean'],'image_std':conf['preprocess_cfg']['std']})
 state=torch.load(weights,map_location='cpu',weights_only=True)
 # Older transformers persisted this deterministic buffer; current BERT registers it non-persistently.
 buffer_key='text.transformer.embeddings.position_ids';removed=[]
 if buffer_key in state and buffer_key not in model.state_dict():
  if not torch.equal(state[buffer_key],model.text.transformer.embeddings.position_ids):raise RuntimeError('Position-id buffer mismatch')
  state.pop(buffer_key);removed.append(buffer_key)
 model.load_state_dict(state,strict=True)
 tokenizer=AutoTokenizer.from_pretrained(token,local_files_only=True)
 tokenize=lambda texts:tokenizer(texts,padding='max_length',truncation=True,max_length=c['context_length'],return_tensors='pt')['input_ids']
 meta=dict(model='biomedclip',checkpoint=str(weights),version=c['checkpoint_version'],backbone_sha256=sha(weights),feature_dim=cfg['embed_dim'],context_length=c['context_length'],strict_state_load=True,verified_nonpersistent_buffers=removed,tokenizer=str(token),preprocess=str(preprocess),offline=True)
 wrapped=ImageRuleModel(model,preprocess,tokenize,cfg['embed_dim'],meta)
 wrapped.token_lengths=lambda texts:[len(tokenizer.encode(t,add_special_tokens=True,truncation=False)) for t in texts]
 return wrapped
