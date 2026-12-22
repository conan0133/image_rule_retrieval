import argparse
from common import *
from models.base import load_model
from training.trainer import train

def main():
 p=argparse.ArgumentParser();p.add_argument('--model',required=True,choices=['eyeclip','biomedclip']);p.add_argument('--experiment',default='E1',choices=['E1','E2','E3','E4']);p.add_argument('--device',default='cuda:0');p.add_argument('--smoke',action='store_true');p.add_argument('--steps',type=int,default=0);p.add_argument('--epochs',type=int);p.add_argument('--batch-size',type=int);p.add_argument('--loss',choices=['hybrid_pu','masked_contrastive']);p.add_argument('--resume');p.add_argument('--unfreeze-last',type=int,default=0);p.add_argument('--output');a=p.parse_args()
 c=config('config/experiments.yaml');s={**c['defaults'],**c['experiments'][a.experiment], 'seed':c['seed'],'experiment':a.experiment}
 for arg,k in [(a.epochs,'epochs'),(a.batch_size,'batch_size'),(a.loss,'loss')]:
  if arg is not None:s[k]=arg
 s['unfreeze_last']=a.unfreeze_last
 if a.smoke:s['epochs']=max(s['epochs'],100);s['batch_size']=a.batch_size or 8;s['gradient_accumulation']=1
 output=a.output or ROOT/'outputs'/f'{a.model}_{a.experiment}_{"smoke" if a.smoke else "finetuned"}'
 model=load_model(a.model,a.device,unfreeze_last=a.unfreeze_last);train(model,s,output,a.smoke,a.steps,a.resume)
if __name__=='__main__':main()
