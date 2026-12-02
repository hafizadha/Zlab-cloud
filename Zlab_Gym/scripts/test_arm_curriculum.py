import copy,json,unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import torch
from torch import nn
from tensordict import TensorDict
from scripts.stop_arm_aux import ArmTargetCurriculum,interpolate_arm_target,update_stop_arms,curriculum_arm_targets
ROOT=Path(__file__).resolve().parents[1]
class Actor(nn.Module):
 def __init__(self):
  super().__init__();act=nn.ELU()
  self.mlp=nn.Sequential(nn.Linear(99,8),act,nn.Linear(8,8),act,nn.Linear(8,29))
 def get_latent(self,td):return td['actor']
 def forward(self,td,stochastic_output=False):return self.mlp(self.get_latent(td))
class CurriculumTest(unittest.TestCase):
 def test_endpoints_intermediate_and_invalid_progress(self):
  a=torch.tensor([[1.,2.],[3.,4.]]);b=torch.tensor([-.1,.2])
  torch.testing.assert_close(interpolate_arm_target(a,b,0.),a,rtol=0,atol=0)
  torch.testing.assert_close(interpolate_arm_target(a,b,1.),b.expand_as(a),rtol=0,atol=0)
  torch.testing.assert_close(interpolate_arm_target(a,b,.5),(a+b)/2)
  for v in [-.1,1.1,float('nan')]:
   with self.assertRaises(ValueError):interpolate_arm_target(a,b,v)
 def test_training_clock_resume_excludes_downtime_and_is_strict(self):
  c=ArmTargetCurriculum(2)
  with patch('scripts.stop_arm_aux.time.monotonic',return_value=10.):
   self.assertEqual(c.fraction(),0.)
  with patch('scripts.stop_arm_aux.time.monotonic',return_value=3610.):
   self.assertEqual(c.fraction(),.5);saved=c.save()
  d=ArmTargetCurriculum(2);d.restore(saved)
  self.assertEqual(d.fraction(now=100000.),.5)
  self.assertEqual(d.fraction(now=103600.),1.)
  with self.assertRaisesRegex(ValueError,'changed'):ArmTargetCurriculum(1).restore(saved)
  for v in [-1.,float('inf'),float('nan')]:
   with self.assertRaises(ValueError):ArmTargetCurriculum(v)
  self.assertEqual(ArmTargetCurriculum().fraction(),1.)
 def test_full_actor_auxiliary_starts_at_anchor_then_moves_only_arm_rows(self):
  torch.manual_seed(5);actor=Actor();anchor=copy.deepcopy(actor)
  names=json.loads((ROOT/'src/assets/robots/Z01_std_add_head/walking_motor_profile.json').read_text())['joint_names']
  term=NS(target_names=names,scale=torch.full((32,29),.25),offset=torch.zeros(32,29))
  raw=torch.zeros(32,99);raw[:,8]=-1.;raw[16:,96]=2.
  td=TensorDict({'actor':raw},batch_size=[32])
  initial=copy.deepcopy(actor.state_dict())
  result=update_stop_arms(actor,anchor,term,raw,target_fraction=0.)
  self.assertLess(result['stop_arm_aux_loss'],1e-12)
  for k,v in initial.items():torch.testing.assert_close(actor.state_dict()[k],v,rtol=0,atol=1e-7)
  from src.tasks.velocity.config.z01_std_add_head.ball_sprint import STANDING_ARM_POSE
  ids=[names.index(n) for n in STANDING_ARM_POSE]
  target=curriculum_arm_targets(anchor,term,raw,1.)
  before=actor(td).detach()*.25
  before_error=(before[:16,ids]-target[:16]).square().mean()
  result=update_stop_arms(actor,anchor,term,raw,target_fraction=1.)
  after=actor(td).detach()*.25
  self.assertLess(float((after[:16,ids]-target[:16]).square().mean()),float(before_error))
  self.assertLessEqual(float((after-before).abs().max()),.030001)
  other=[i for i in range(29) if i not in ids]
  torch.testing.assert_close(after[:,other],before[:,other],rtol=0,atol=0)
  self.assertEqual(result['stop_arm_target_fraction'],1.)
 def test_scalar_pd_broadcast_and_reward_uses_curriculum_target(self):
  from scripts.stop_arm_aux import arm_pd_layout
  from src.tasks.velocity.config.z01_std_add_head.ball_sprint import STANDING_ARM_POSE,RelaxedStopArms
  names=json.loads((ROOT/'src/assets/robots/Z01_std_add_head/walking_motor_profile.json').read_text())['joint_names']
  ids,scale,offset,desired=arm_pd_layout(NS(target_names=names,scale=.25,offset=0.),torch.zeros(3,99))
  self.assertEqual(scale.shape,(3,8));self.assertEqual(offset.shape,(3,8))
  q=torch.ones(3,29)
  env=NS(scene={'robot':NS(data=NS(joint_pos=q))},stop_arm_curriculum_target=torch.ones(3,8))
  obj=NS(_env=env,_joint_ids=ids,_target=desired)
  torch.testing.assert_close(RelaxedStopArms.pose_error(obj),torch.zeros(3,8))
  env.stop_arm_curriculum_target=desired.expand(3,-1)
  torch.testing.assert_close(RelaxedStopArms.pose_error(obj),q[:,ids]-desired)
 def test_tolerance_has_zero_gradient_inside_and_corrective_gradient_outside(self):
  from scripts.stop_arm_aux import arm_tolerance_residual
  x=torch.tensor([0.,.1,.15,.2,-.2],requires_grad=True)
  residual=arm_tolerance_residual(x,.15)
  torch.testing.assert_close(residual,torch.tensor([0.,0.,0.,.05,.05]))
  residual.square().sum().backward()
  torch.testing.assert_close(x.grad,torch.tensor([0.,0.,0.,.1,-.1]))
  for bad in [-.1,.3,float('nan')]:
   with self.assertRaises(ValueError):arm_tolerance_residual(x,bad)
 def test_accepted_full_actor_pose_is_preserved_instead_of_chased_to_exact_target(self):
  from src.tasks.velocity.config.z01_std_add_head.ball_sprint import STANDING_ARM_POSE
  names=json.loads((ROOT/'src/assets/robots/Z01_std_add_head/walking_motor_profile.json').read_text())['joint_names']
  ids=[names.index(n) for n in STANDING_ARM_POSE]
  actor=Actor()
  with torch.no_grad():
   for p in actor.parameters():p.zero_()
   actor.mlp[-1].bias[ids]=(torch.tensor(list(STANDING_ARM_POSE.values()))+.1)/.25
  anchor=copy.deepcopy(actor);initial=copy.deepcopy(actor.state_dict())
  raw=torch.zeros(32,99);raw[:,8]=-1.;raw[16:,96]=2.
  term=NS(target_names=names,scale=.25,offset=0.)
  result=update_stop_arms(actor,anchor,term,raw,target_fraction=1.,target_tolerance=.15)
  self.assertEqual(result['stop_arm_aux_loss'],0.)
  for k,v in initial.items():torch.testing.assert_close(actor.state_dict()[k],v,rtol=0,atol=0)
  point=copy.deepcopy(anchor)
  result=update_stop_arms(point,anchor,term,raw,target_fraction=1.,target_tolerance=0.)
  self.assertGreater(result['stop_arm_aux_loss'],0.)
if __name__=='__main__':unittest.main()
