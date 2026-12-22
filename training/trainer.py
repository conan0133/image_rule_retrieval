import random,json,time,math
import numpy as np
import torch
from common import *
from training.losses import MultiPositiveLoss
from data.dataset import RetrievalDataset
from retrieval.search import run as retrieve
from evaluation.evaluate_retrieval import main as evaluate_internal

def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def save_checkpoint(path,model,optimizer,scaler,state,settings):
 payload=dict(model_name=model.metadata['model'],backbone_sha256=model.metadata['backbone_sha256'],pretrained_metadata=model.metadata,trainable_state=model.trainable_state(),optimizer=optimizer.state_dict(),scaler=scaler.state_dict(),state=state,settings=settings,unfreeze_last=model.unfrozen,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
 temp=Path(str(path)+'.partial');torch.save(payload,temp);temp.replace(path)
def restore(path,model,optimizer,scaler):
 c=torch.load(path,map_location='cpu',weights_only=False)
 if c['backbone_sha256']!=model.metadata['backbone_sha256'] or c['model_name']!=model.metadata['model'] or c['unfreeze_last']!=model.unfrozen:raise ValueError('Resume model/backbone/unfreeze mismatch')
 if set(c['trainable_state'])!={n for n,p in model.named_parameters() if p.requires_grad}:raise ValueError('Resume trainable parameter set differs')
 model.load_state_dict(c['trainable_state'],strict=False);optimizer.load_state_dict(c['optimizer']);scaler.load_state_dict(c['scaler'])
 random.setstate(c['python_rng']);np.random.set_state(c['numpy_rng']);torch.set_rng_state(c['torch_rng'])
 if c['cuda_rng'] is not None:torch.cuda.set_rng_state_all(c['cuda_rng'])
 return c['state']

def train(model,settings,output,smoke=False,max_steps=0,resume=None):
 output=Path(output);output.mkdir(parents=True,exist_ok=True);seed_all(settings['seed']);prepared=outdir(config());rr=list(jsonl(prepared/'all_5057_rule_texts.jsonl'));texts={r['rule_id']:r['text_'+settings['template']] for r in rr};dataset=RetrievalDataset(settings['positive_dataset'],'train',settings['negatives'])
 if not len(dataset):raise RuntimeError('No usable training images')
 signal_images=sum(bool(dataset.negatives[i]) for i in dataset.ids)
 if settings['loss']=='masked_contrastive' and not signal_images:raise RuntimeError('No train image has both positives and reliable negatives. Cannot train masked contrastive loss; unknowns remain unknown. Select explicit hybrid_pu or obtain adjudicated negatives.')
 jwrite(output/'run_config.json',dict(settings=settings,model=model.metadata,smoke=smoke,train_images=len(dataset),images_with_reliable_negatives=signal_images,split_sha256=sha(prepared/'image_splits.csv'),rule_text_sha256=sha(prepared/'all_5057_rule_texts.jsonl')))
 optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=settings['learning_rate'],weight_decay=settings['weight_decay']);scaler=torch.amp.GradScaler('cuda',enabled=settings['amp'] and model.device.type=='cuda');lossfn=MultiPositiveLoss(settings['loss'],settings['temperature'],settings['variance_weight'])
 state=dict(epoch=0,cursor=0,global_step=0,batch_size=settings['batch_size']);state=restore(resume,model,optimizer,scaler) if resume else state;start_step=state['global_step'];history=[];last_validation=None
 # Each persisted boundary is an optimizer step; no unsaved accumulated gradients.
 for epoch in range(state['epoch'],settings['epochs']):
  ids=list(dataset.ids);random.Random(settings['seed']+epoch).shuffle(ids)
  if smoke:ids=ids[:settings['batch_size']];state['cursor']=0
  cursor=state['cursor'] if epoch==state['epoch'] else 0
  steps_limit=max_steps or (8 if smoke else 0)
  while cursor<len(ids) or smoke:
   optimizer.zero_grad(set_to_none=True);model.train();accum=1 if smoke else settings['gradient_accumulation'];accepted=0;step_loss=0.;components={};begin_cursor=cursor
   try:
    for micro in range(accum):
     if cursor>=len(ids) and not smoke:break
     batch_ids=ids if smoke else ids[cursor:cursor+state['batch_size']];batch=dataset.batch(batch_ids,model,texts,output/'bad_images.jsonl');cursor+=len(batch_ids)
     if batch is None:continue
     images,ts,w,neg,valid,rids=batch
     with torch.autocast(device_type=model.device.type,enabled=settings['amp'] and model.device.type=='cuda',dtype=torch.float16):
      fi=model.encode_image(images);ft=model.encode_text(ts);loss,components=lossfn(fi,ft,w,neg)
     if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
     scaler.scale(loss/accum).backward();step_loss+=float(loss.detach());accepted+=1
    if not accepted:break
    scaler.unscale_(optimizer)
    # Correct the final partial accumulation group.
    if accepted<accum:
     for p in model.parameters():
      if p.grad is not None:p.grad.mul_(accum/accepted)
    grad=float(torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.0))
    if not math.isfinite(grad):raise RuntimeError('Nonfinite gradient')
    scaler.step(optimizer);scaler.update()
   except torch.cuda.OutOfMemoryError:
    optimizer.zero_grad(set_to_none=True);torch.cuda.empty_cache();cursor=begin_cursor
    if state['batch_size']==1:raise
    state['batch_size']=max(1,state['batch_size']//2)
    if smoke:ids=ids[:state['batch_size']]
    continue
   state.update(epoch=epoch,cursor=cursor,global_step=state['global_step']+1)
   log=dict(step=state['global_step'],epoch=epoch,loss=step_loss/accepted,gradient_norm=grad,batch_size=state['batch_size'],**components);history.append(log)
   with (output/'training.jsonl').open('a') as f:f.write(json.dumps(log)+'\n')
   print(json.dumps(log),flush=True)
   save_checkpoint(output/'last.pt',model,optimizer,scaler,state,settings)
   if steps_limit and state['global_step']-start_step>=steps_limit:break
  model.eval()
  valdata=RetrievalDataset(settings['positive_dataset'],'validation',settings['negatives']);limit=8 if smoke else settings['validation_limit'];q=[dict(image_id=i,image_path=valdata.paths[i]) for i in valdata.ids[:limit or None]]
  if q:
   last_validation=output/f'validation_step_{state["global_step"]}';retrieve(model,q,rr,last_validation,settings['template'],8);evaluate_internal(last_validation)
  if smoke or cursor>=len(ids):state.update(epoch=epoch+1,cursor=0)
  save_checkpoint(output/'last.pt',model,optimizer,scaler,state,settings)
  if smoke or (steps_limit and state['global_step']-start_step>=steps_limit):break
 if smoke:
  # Verify serialization and actual optimizer/scaler/RNG restore, not just file existence.
  expected={k:v.clone() for k,v in model.trainable_state().items()}
  with torch.no_grad():model.image_adapter.weight.add_(1)
  restored=restore(output/'last.pt',model,optimizer,scaler)
  exact=all(torch.equal(v,model.trainable_state()[k]) for k,v in expected.items())
  summary=dict(status='success' if exact and history and all(x['gradient_norm']>0 for x in history) and history[-1]['loss']<history[0]['loss'] else 'failed',steps=len(history),initial_loss=history[0]['loss'] if history else None,final_loss=history[-1]['loss'] if history else None,gradient_nonzero=all(x['gradient_norm']>0 for x in history),checkpoint_restore_exact=exact,objective=settings['loss'],reliable_negative_train_images=signal_images,full_validation_rule_bank=5057,validation_queries=len(q),purpose='Fixed real training minibatch overfit engineering check; NOT a performance experiment')
  jwrite(output/'smoke_test.json',summary)
  if summary['status']!='success':raise RuntimeError('Smoke checks failed: '+str(summary))
 return history
