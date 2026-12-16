"""Explicit foot/foot margins and trajectory-relative toe-in; reward-only state."""
import numpy as np
import math
import torch
from mjlab.managers.manager_base import ManagerTermBase
from sunday_locomotion.clearance_mdp import box_separation
from week7_locomotion.mdp import foot_heading_error,inward_angles,swing_targets

CONTRACT=dict(version="r27.foot_safety.v1",minimum_gap_m=.020,maximum_mean_inward_deg=3.,
    maximum_inward_deg=8.,maximum_contact_steps=0,maximum_crossing_steps=0,
    gap_definition="Signed conservative SAT separation of the two existing oriented foot collision boxes sampled every20ms",
    contact_definition="Dedicated foot-pair sensor, including all10 physics substeps; native contacts checked each substep",
    angle_definition="Inward toe yaw relative to body plus commanded foot-turn trajectory, after settling")

def geometry(env):
    if not hasattr(env,"_r27_foot_boxes"):
        m=env.sim.mj_model
        a=m.geom("robot/collision_l_foot_link_1").id;b=m.geom("robot/collision_r_foot_link_1").id
        half=torch.as_tensor(m.geom_size.copy(),dtype=torch.float32,device=env.device)
        env._r27_foot_boxes=(a,b,half[a],half[b])
    a,b,ha,hb=env._r27_foot_boxes
    p=env.sim.data.geom_xpos;r=env.sim.data.geom_xmat.reshape(env.num_envs,-1,3,3)
    return p[:,a],r[:,a],ha,p[:,b],r[:,b],hb

def gap(env):return box_separation(*geometry(env))

def values(env):
    ca,ra,ha,cb,rb,hb=geometry(env)
    separation=box_separation(ca,ra,ha,cb,rb,hb)
    root=env.scene['robot'].data.root_link_quat_w
    from mjlab.utils.lab_api.math import matrix_from_quat
    rot=matrix_from_quat(root);yaw=torch.atan2(rot[:,1,0],rot[:,0,0])
    delta=ca-cb
    lateral=-yaw.sin()*delta[:,0]+yaw.cos()*delta[:,1]
    contact=env.scene['r27_foot_pair'].data
    hit=(contact.found>0).any(dim=1)
    if contact.force_history is not None:hit|=(contact.force_history.norm(dim=-1)>1e-5).any(dim=(1,2))
    if contact.dist_history is not None:hit|=(contact.dist_history< -1e-6).any(dim=(1,2))
    return separation,inward_angles(foot_heading_error(env))*180/torch.pi,hit,lateral<=0

def inward_cost(env):
    excess=(inward_angles(foot_heading_error(env))-.035).clamp(min=0)
    return (excess/(3*torch.pi/180)).square().clamp(max=9).amax(dim=1)

def gap_cost(env):
    margin=.030
    if env.cfg.r27_foot_mean_scale:
        margin=torch.where(env.episode_length_buf*env.step_dt<1.2,.035,.030)
    return ((margin-gap(env))/.010).clamp(min=0,max=3).square()

class InwardMeanWindow:
    """Match the mean-angle acceptance objective after each motion transition."""
    def __init__(self,n,device):
        self.mean=torch.zeros(n,2,device=device)
        self.age=torch.zeros(n,device=device)
        self.mode=torch.full((n,),99.,device=device)

    def reset(self,env_ids=None):
        ids=slice(None) if env_ids is None else env_ids
        self.mean[ids]=0.;self.age[ids]=0.;self.mode[ids]=99.

    def update(self,inward_deg,command,dt,turn_scale=1.,target_deg=1.5,stop_warmup_s=1.2,stop_scale=1.5):
        turning=(command[:,:2].norm(dim=1)<.025)&(command[:,2].abs()>.05)
        stopped=command.abs().sum(dim=1)<.005
        mode=torch.where(turning,command[:,2].sign()*2,torch.where(stopped,0.,command[:,0].sign()))
        changed=mode!=self.mode
        filtered=self.mean+(1.-math.exp(-dt/.4))*(inward_deg-self.mean)
        self.mean=torch.where(changed[:,None],inward_deg,filtered)
        self.age=torch.where(changed,dt,self.age+dt);self.mode=mode
        deficit=((self.mean-target_deg)/2.).clamp(min=0,max=3).square().amax(dim=1)
        factor=torch.where(turning,turn_scale,torch.where(stopped,stop_scale,1.))
        warmup=torch.where(stopped,stop_warmup_s,1.2)
        return deficit*factor*(self.age>warmup)

class MeanInwardCost(ManagerTermBase):
    def __init__(self,cfg,env):
        super().__init__(env);self.window=InwardMeanWindow(env.num_envs,env.device)
    def reset(self,env_ids=None):self.window.reset(env_ids)
    def __call__(self,env):
        inward=inward_angles(foot_heading_error(env))*180/torch.pi
        command=env.command_manager.get_command('twist')
        target=1.5
        focused=getattr(env.cfg,'r27_trunk_reward_profile','quadratic_v12')=='focused_positive_v14'
        if env.cfg.r27_foot_focus_fraction:
            turning=(command[:,:2].norm(dim=1)<.025)&(command[:,2].abs()>.05)
            stopped=command.abs().sum(dim=1)<.005
            target=torch.where(turning,.75,torch.where(stopped,.75 if focused else 1.,1.5))[:,None]
        return self.window.update(inward,command,env.step_dt,env.cfg.r27_foot_turn_scale,target,
            stop_warmup_s=.35 if focused else 1.2,stop_scale=3. if focused else 1.5)

class GapGuardWindow:
    """Retain brief near-contact events long enough to affect PPO returns."""
    def __init__(self,n,device):self.cost=torch.zeros(n,device=device)
    def reset(self,ids=None):self.cost[slice(None) if ids is None else ids]=0.
    def update(self,separation,dt):
        current=((.024-separation)/.004).clamp(min=0,max=3).square()
        self.cost=torch.maximum(current,self.cost*math.exp(-dt/.3))
        return self.cost

class GapGuardCost(ManagerTermBase):
    def __init__(self,cfg,env):
        super().__init__(env);self.window=GapGuardWindow(env.num_envs,env.device)
    def reset(self,env_ids=None):self.window.reset(env_ids)
    def __call__(self,env):return self.window.update(gap(env),env.step_dt)

def sweep_cost(env):
    ca,ra,ha,cb,rb,hb=geometry(env)
    robot=env.scene['robot'];ids=robot.find_sites(('l_sole','r_sole'),preserve_order=True)[0]
    velocity=robot.data.site_lin_vel_w[:,ids]
    predicted=box_separation(ca+.08*velocity[:,0],ra,ha,cb+.08*velocity[:,1],rb,hb)
    swing=(~swing_targets(env)[0]).any(dim=1)
    return ((.030-predicted)/.015).clamp(min=0,max=3).square()*swing

def collision_cost(env):
    _,_,hit,crossed=values(env)
    return hit.float()+crossed.float()

def gate(min_gap,mean_inward,max_inward,contacts,crossings,samples):
    return ((min_gap>=CONTRACT['minimum_gap_m'])&(mean_inward.amax(dim=1)<=3.)&
        (max_inward<=8.)&(contacts==0)&(crossings==0)&(samples>0))

class Monitor:
    def __init__(self,n,device):
        self.minimum=torch.full((n,),1.,device=device)
        self.inward_sum=torch.zeros(n,2,device=device)
        self.maximum=torch.zeros(n,device=device)
        self.contacts=torch.zeros(n,device=device,dtype=torch.long)
        self.crossings=torch.zeros_like(self.contacts)
        self.samples=torch.zeros(n,device=device)
        self.elapsed=0.
        self.minimum_time=torch.zeros(n,device=device)

    def observe(self,env,alive,settled):
        separation,inward,hit,crossed=values(env)
        self.elapsed+=getattr(env,'step_dt',.02)
        self.minimum_time=torch.where(alive&(separation<self.minimum),self.elapsed,self.minimum_time)
        self.minimum=torch.minimum(self.minimum,torch.where(alive,separation,1.))
        self.contacts+=hit&alive;self.crossings+=crossed&alive
        valid=alive&settled
        self.inward_sum+=inward*valid[:,None];self.samples+=valid
        self.maximum=torch.maximum(self.maximum,torch.where(valid,inward.amax(dim=1),0.))

    @property
    def mean(self):return self.inward_sum/self.samples[:,None].clamp(min=1)
    @property
    def passed(self):return gate(self.minimum,self.mean,self.maximum,self.contacts,self.crossings,self.samples)

    def case(self,start,stop):
        ids=range(start,stop)
        return dict(contract=CONTRACT['version'],trials=stop-start,pass_count=int(self.passed[start:stop].sum()),
            minimum_gap_m=float(self.minimum[start:stop].min()),
            worst_trial_mean_inward_deg=float(self.mean[start:stop].amax()),maximum_inward_deg=float(self.maximum[start:stop].max()),
            contact_steps=int(self.contacts[start:stop].sum()),crossing_steps=int(self.crossings[start:stop].sum()),
            trials_detail=[dict(passed=bool(self.passed[j]),minimum_gap_m=float(self.minimum[j]),
                minimum_gap_segment_time_s=float(self.minimum_time[j]),
                mean_inward_left_right_deg=self.mean[j].tolist(),maximum_inward_deg=float(self.maximum[j]),
                contact_steps=int(self.contacts[j]),crossing_steps=int(self.crossings[j]),settled_samples=int(self.samples[j])) for j in ids])

def native_values(model,data):
    a=model.geom('robot/collision_l_foot_link_1').id;b=model.geom('robot/collision_r_foot_link_1').id
    tensors=[torch.as_tensor(x.copy()) for x in (data.geom_xpos[a],data.geom_xmat[a].reshape(3,3),model.geom_size[a],
        data.geom_xpos[b],data.geom_xmat[b].reshape(3,3),model.geom_size[b])]
    separation=float(box_separation(*tensors))
    root=model.body('robot/base_link').id;r=data.xmat[root].reshape(3,3);yaw=np.arctan2(r[1,0],r[0,0])
    sites=[model.site('robot/'+s+'_sole').id for s in ('l','r')]
    rotation=data.site_xmat[sites].reshape(2,3,3)
    error=np.arctan2(-rotation[:,1,1],-rotation[:,0,1])-yaw
    error=np.arctan2(np.sin(error),np.cos(error))
    inward=np.maximum(error*np.array([-1.,1.]),0.)*180/np.pi
    delta=data.geom_xpos[a]-data.geom_xpos[b]
    return separation,inward,bool(-np.sin(yaw)*delta[0]+np.cos(yaw)*delta[1]<=0)
