"""Sagittal torso orientation: positive forward, negative backward."""
import math
import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import matrix_from_quat

CONTRACT=dict(version='r27.torso_pitch.v1',maximum_mean_rearward_deg=2.,maximum_mean_absolute_pitch_deg=3.,
    maximum_peak_rearward_deg=6.,maximum_peak_forward_deg=8.,
    definition='Sagittal root pitch relative to gravity; forward positive; after the existing1.4s forward/standing or1.2s transition settling window')


def costs(pitch):
    return (pitch/4.).square().clamp(max=36),((-pitch-1.)/3.).clamp(min=0).square().clamp(max=36)


def center_cost(env):return costs(pitch_degrees(env))[0]
def rearward_cost(env):return costs(pitch_degrees(env))[1]


def qualities(pitch):
    """Bounded positive posture return retains sensitivity around5–14deg."""
    return 1./(1.+(pitch/3.).square()),1./(1.+((-pitch-1.)/3.).clamp(min=0).square())


def center_quality(env):return qualities(pitch_degrees(env))[0]
def rearward_quality(env):return qualities(pitch_degrees(env))[1]


def focus_factor(command,actual_yaw=None):
    """More posture return in the measured right-turn and standing failures."""
    turning=(command[:,:2].norm(dim=1)<.025)&(command[:,2].abs()>.05)
    stopped=command.abs().sum(dim=1)<.005
    factor=torch.where(turning,torch.where(command[:,2]<0,4.,2.),torch.where(stopped,1.5,1.))
    if actual_yaw is not None:
        tracking=(actual_yaw*command[:,2].sign()/(.95*command[:,2].abs()).clamp(min=.04)).clamp(0,1)
        factor=torch.where(turning,1.+(factor-1.)*tracking,factor)
    return factor


class FocusedQuality(ManagerTermBase):
    """Earn extra turn-upright return while tracking the requested turn sign/rate."""
    def __init__(self,cfg,env):
        super().__init__(env)
        self.yaw=torch.zeros(env.num_envs,device=env.device);self.direction=torch.zeros_like(self.yaw)
    def reset(self,env_ids=None):
        ids=slice(None) if env_ids is None else env_ids
        self.yaw[ids]=0.;self.direction[ids]=0.
    def __call__(self,env):
        command=env.command_manager.get_command('twist')
        turning=(command[:,:2].norm(dim=1)<.025)&(command[:,2].abs()>.05)
        direction=torch.where(turning,command[:,2].sign(),0.)
        actual=env.scene['robot'].data.root_link_ang_vel_b[:,2]
        filtered=self.yaw+(1.-math.exp(-env.step_dt/.35))*(actual-self.yaw)
        self.yaw=torch.where(turning,torch.where(direction!=self.direction,actual,filtered),0.)
        self.direction=direction
        center,rear=qualities(pitch_degrees(env))
        return (8.*center+2.*rear)*focus_factor(command,self.yaw)


def gate(absolute,rear,peak_rear,peak_forward,count):
    return (absolute<=3.)&(rear<=2.)&(peak_rear<=6.)&(peak_forward<=8.)&(count>0)


def pitch_from_rotation(rotation):
    return torch.atan2(-rotation[...,2,0],rotation[...,:2,0].square().sum(-1).sqrt())*180/torch.pi


def pitch_degrees(env):
    return pitch_from_rotation(matrix_from_quat(env.scene['robot'].data.root_link_quat_w))


class Monitor:
    def __init__(self,n,device):
        self.sum=torch.zeros(n,device=device);self.absolute=torch.zeros_like(self.sum)
        self.rear=torch.zeros_like(self.sum);self.peak_rear=torch.zeros_like(self.sum)
        self.peak_forward=torch.zeros_like(self.sum);self.count=torch.zeros_like(self.sum)
        self.nonfinite=torch.zeros(n,device=device,dtype=torch.long)

    def observe(self,env,alive,settled):
        self.observe_pitch(pitch_degrees(env),alive&settled)

    def observe_pitch(self,pitch,valid):
        self.nonfinite+=(~torch.isfinite(pitch))&valid
        pitch=torch.nan_to_num(pitch,nan=0.,posinf=0.,neginf=0.)
        self.sum+=pitch*valid;self.absolute+=pitch.abs()*valid;self.rear+=(-pitch).clamp(min=0)*valid
        self.peak_rear=torch.maximum(self.peak_rear,(-pitch).clamp(min=0)*valid)
        self.peak_forward=torch.maximum(self.peak_forward,pitch.clamp(min=0)*valid);self.count+=valid

    @property
    def passed(self):
        return gate(self.absolute/self.count.clamp(min=1),self.rear/self.count.clamp(min=1),self.peak_rear,self.peak_forward,self.count)&(self.nonfinite==0)

    def case(self,start,stop):
        def trial(j):
            n=self.count[j].clamp(min=1)
            return dict(mean_pitch_deg=float(self.sum[j]/n),mean_absolute_pitch_deg=float(self.absolute[j]/n),
                mean_rearward_deg=float(self.rear[j]/n),peak_rearward_deg=float(self.peak_rear[j]),
                peak_forward_deg=float(self.peak_forward[j]),samples=int(self.count[j]),nonfinite_samples=int(self.nonfinite[j]),passed=bool(self.passed[j]))
        ts=[trial(j) for j in range(start,stop)]
        return dict(trials=stop-start,pass_count=int(self.passed[start:stop].sum()),contract=CONTRACT['version'],minimum_trial_mean_pitch_deg=min(t['mean_pitch_deg'] for t in ts),
            maximum_trial_mean_pitch_deg=max(t['mean_pitch_deg'] for t in ts),
            worst_mean_rearward_deg=max(t['mean_rearward_deg'] for t in ts),
            worst_mean_absolute_pitch_deg=max(t['mean_absolute_pitch_deg'] for t in ts),
            peak_rearward_deg=max(t['peak_rearward_deg'] for t in ts),peak_forward_deg=max(t['peak_forward_deg'] for t in ts),trials_detail=ts)
