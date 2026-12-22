import unittest,tempfile
from pathlib import Path
import torch,numpy as np
from training.losses import masked_multi_positive,MultiPositiveLoss
from data.build_training_pairs import RuleIndex
from data.split_dataset import UnionFind
from evaluation.evaluate_external import metrics_from_scores,load_mapping
from common import *
class Invariants(unittest.TestCase):
 def test_unknown_has_no_contrastive_gradient(self):
  s=torch.tensor([[.2,.4,.8,-.1]],requires_grad=True);w=torch.tensor([[1.,.5,0.,0.]]);n=torch.tensor([[False,False,False,True]])
  loss,terms=masked_multi_positive(s,w,n);loss.backward();self.assertEqual(terms,2);self.assertEqual(s.grad[0,2].item(),0);self.assertLess(s.grad[0,0],0);self.assertLess(s.grad[0,1],0);self.assertGreater(s.grad[0,3],0)
  changed=s.detach().clone();changed[0,2]=100;self.assertTrue(torch.equal(loss.detach(),masked_multi_positive(changed,w,n)[0]))
 def test_known_positive_cannot_be_negative(self):
  s=torch.randn(2,3,requires_grad=True);w=torch.tensor([[1.,1.,0.],[0.,1.,0.]])
  both=torch.ones(2,3,dtype=torch.bool);loss,_=masked_multi_positive(s,w,both);loss.backward();self.assertTrue(torch.isfinite(loss));self.assertLess(s.grad[0,0],0);self.assertLess(s.grad[0,1],0)
 def test_no_negatives_means_no_fake_contrast(self):
  s=torch.randn(2,3,requires_grad=True);l,n=masked_multi_positive(s,torch.ones_like(s),torch.zeros_like(s,dtype=torch.bool));self.assertEqual(n,0);l.backward();self.assertEqual(float(s.grad.abs().sum()),0)
 def test_absolute_quality_weight(self):
  i=torch.nn.functional.normalize(torch.randn(3,8),dim=1);t=torch.nn.functional.normalize(torch.randn(3,8),dim=1);w=torch.eye(3);n=torch.zeros(3,3,dtype=torch.bool);f=MultiPositiveLoss(variance_weight=0)
  self.assertAlmostEqual(float(f(i,t,w*.25,n)[0]),float(f(i,t,w,n)[0])*.25,places=6)
 def test_ambiguous_identity_never_guessed(self):
  a=dict(rule_id='r1',source_file='a.json',target_name='D',finding='f',anatomy='a',modality='m',polarity='positive');b={**a,'rule_id':'r2'};idx=RuleIndex([a,b]);j=dict(rule_source_file='a.json',rule_disease='D',rule_finding='f',rule_anatomy='a')
  self.assertEqual(idx.resolve(j)[1],'ambiguous_identity')
  idx=RuleIndex([a,{**b,'polarity':'negative'}]);self.assertEqual(idx.resolve({**j,'rule_polarity':'positive'})[0],'r1')
 def test_transitive_groups(self):
  u=UnionFind();u.union('image1','article1');u.union('image2','article2');u.union('image1','image2');self.assertEqual(u.find('article1'),u.find('article2'))
 def test_disease_max_aggregation_keeps_unmapped_competitors(self):
  s=np.array([[.9,.8,.7,.6]]);rid=['a','b','c','d'];targets=['unknown','X','X','Y'];q=[dict(image_id='i',true_disease_id='D2',true_disease='Y')];m={'strict':{'b':'D1','c':'D1','d':'D2'}}
  agg,rows,details=metrics_from_scores(s,rid,targets,q,m);self.assertEqual(agg[0]['DiseaseHit@1'],0);self.assertEqual(agg[0]['RuleHit@1'],0);self.assertEqual(agg[0]['DiseaseHit@5'],1)
 def test_unreviewed_subtype_not_approved(self):
  with tempfile.TemporaryDirectory() as td:
   p=Path(td)/'m.csv';csvwrite(p,[dict(rule_id='r',target_id='D',mapping_type='subtype',manual_review_recommended=True)])
   m,pending=load_mapping(p);self.assertEqual(m['hierarchical'],{});self.assertEqual(len(pending),1)
 def test_actual_full_bank_and_splits(self):
  out=outdir(config());rr=list(jsonl(out/'all_5057_rule_texts.jsonl'));self.assertEqual(len(rr),5057);self.assertEqual(len({r['rule_id'] for r in rr}),5057)
  splits=csvread(out/'image_splits.csv');groups={}
  for r in splits:
   if r['group_id'] in groups:self.assertEqual(groups[r['group_id']],r['split'])
   groups[r['group_id']]=r['split']
  known={(r['image_id'],r['rule_id']) for r in csvread(out/'all_positive_pairs.csv')}
  for file in ['contradictory_pairs.csv','hard_negative_pairs.csv']:
   self.assertFalse(known & {(r['image_id'],r['rule_id']) for r in csvread(out/file)})
if __name__=='__main__':unittest.main()
