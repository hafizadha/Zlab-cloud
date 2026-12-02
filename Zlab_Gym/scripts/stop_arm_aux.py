"""Stop-conditioned arm-head fitting; normal policy inference remains unchanged."""
import math
import time
import torch
from tensordict import TensorDict
from scripts.restricted_actor import penultimate_features

class ArmTargetCurriculum:
    """Training time only; downtime on checkpoint resume never advances the target."""
    def __init__(self, hours=0.):
        if not math.isfinite(hours) or hours < 0:
            raise ValueError('Arm curriculum hours must be finite and nonnegative.')
        self.hours=float(hours)
        self.elapsed_s=0.
        self.last_time=None

    def fraction(self, now=None):
        if self.hours == 0:return 1.
        now=time.monotonic() if now is None else now
        if self.last_time is not None:self.elapsed_s+=max(0.,now-self.last_time)
        self.last_time=now
        return min(1.,self.elapsed_s/(3600*self.hours))

    def save(self):
        fraction=self.fraction()
        return dict(hours=self.hours,elapsed_s=self.elapsed_s,fraction=fraction)

    def restore(self, state):
        if state['hours']!=self.hours:raise ValueError('Arm curriculum changed on resume.')
        if not math.isfinite(state['elapsed_s']) or state['elapsed_s']<0:
            raise ValueError('Invalid arm curriculum elapsed time.')
        self.elapsed_s=float(state['elapsed_s'])
        self.last_time=None


def interpolate_arm_target(anchor_pd, desired, fraction):
    if not math.isfinite(fraction) or not 0.<=fraction<=1.:
        raise ValueError('Arm target fraction must be within [0,1].')
    return torch.lerp(anchor_pd,desired.expand_as(anchor_pd),fraction)


def arm_tolerance_residual(error, tolerance=0.):
    """Zero fitting pressure inside an explicitly bounded resting-pose band."""
    if not math.isfinite(tolerance) or not 0.<=tolerance<.3:
        raise ValueError('Arm target tolerance must be finite and within [0,.3).')
    return (error.abs()-tolerance).clamp_min(0.)


def arm_pd_layout(term, raw):
    from src.tasks.velocity.config.z01_std_add_head.ball_sprint import STANDING_ARM_POSE
    names=list(term.target_names);ids=[names.index(n) for n in STANDING_ARM_POSE]
    scale=torch.as_tensor(term.scale,device=raw.device)
    offset=torch.as_tensor(term.offset,device=raw.device)
    scale=(scale if scale.ndim<2 else scale[:1]).expand(len(raw),len(names))[:,ids]
    offset=(offset if offset.ndim<2 else offset[:1]).expand(len(raw),len(names))[:,ids]
    if (scale<=0).any() or not torch.isfinite(scale).all():raise ValueError('Invalid arm PD scales.')
    desired=torch.tensor(list(STANDING_ARM_POSE.values()),device=raw.device)
    return ids,scale,offset,desired


@torch.no_grad()
def curriculum_arm_targets(anchor, term, raw, fraction):
    ids,scale,offset,desired=arm_pd_layout(term,raw)
    td=TensorDict({'actor':raw},batch_size=[len(raw)])
    target=anchor(td,stochastic_output=False)[:,ids]*scale+offset
    return interpolate_arm_target(target,desired,fraction)


def update_stop_arms(actor, anchor, term, raw, target_fraction=1., target_tolerance=0.):
    ids,scale,offset,desired=arm_pd_layout(term,raw)
    # Verified actor schema: velocity0:3, gravity6:9, command96:99.
    stopped=(raw[:,96:98].norm(dim=1)<=.25)&(raw[:,:2].norm(dim=1)<.3)&(raw[:,8]<-.9)
    running=raw[:,96]>=1.5
    if not stopped.any():return {'stop_arm_aux_states':0.}
    td=TensorDict({'actor':raw},batch_size=[len(raw)])
    with torch.no_grad():
        features=penultimate_features(actor,td).detach()
        before=actor(td,stochastic_output=False)[:,ids]*scale+offset
        running_target=anchor(td,stochastic_output=False)[:,ids]*scale+offset
    desired=interpolate_arm_target(running_target,desired,target_fraction)
    head=actor.mlp[-1];weight=head.weight;bias=head.bias
    prediction=(features @ weight[ids].T+bias[ids])*scale+offset
    loss=arm_tolerance_residual(prediction[stopped]-desired[stopped],target_tolerance).square().mean()
    if running.any():loss=loss+2*(prediction[running]-running_target[running]).square().mean()
    gw,gb=torch.autograd.grad(loss,(weight,bias));norm=torch.sqrt(gw.square().sum()+gb.square().sum()).clamp_min(1.)
    oldw=weight.detach().clone();oldb=bias.detach().clone();retained=1.
    with torch.no_grad():
        for _ in range(18):
            weight.copy_(oldw);bias.copy_(oldb)
            weight[ids]-=.05*retained*gw[ids]/norm;bias[ids]-=.05*retained*gb[ids]/norm
            after=(features @ weight[ids].T+bias[ids])*scale+offset
            if torch.isfinite(after).all() and (after-before).abs().max()<=.03:break
            retained*=.5
        else:weight.copy_(oldw);bias.copy_(oldb);retained=0.
    return {'stop_arm_aux_loss':float(loss.detach()),'stop_arm_aux_states':float(stopped.sum()),'stop_arm_aux_fraction':retained,'stop_arm_target_fraction':target_fraction,'stop_arm_target_tolerance_rad':target_tolerance}
