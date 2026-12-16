"""Toe-edge clearance, scheduled-swing contact and persistent near-floor stalls.

All terms use simulated geometry/contact exclusively in rewards and diagnostics.
Stance support and the last 18% of swing (landing) are deliberately excluded.
"""
import math
import torch
from mjlab.managers.manager_base import ManagerTermBase
from mjlab.utils.lab_api.math import matrix_from_quat
from sunday_locomotion.control_mdp import gait_weight
from sunday_locomotion import mdp as base
from week7_locomotion.mdp import swing_targets

def toe_geometry(env):
    robot = env.scene["robot"]
    ids = robot.find_sites(("l_sole", "r_sole"), preserve_order=True)[0]
    data = robot.data
    r = matrix_from_quat(data.site_quat_w[:, ids])
    # Same verified sole half extents as archived whole-sole metric; toe is -Y.
    z = data.site_pos_w[:, ids, 2] - env.scene.env_origins[:, None, 2]
    toe = z - .09 * r[..., 2, 1] - .0525 * r[..., 2, 0].abs()
    heel = z + .09 * r[..., 2, 1] - .0525 * r[..., 2, 0].abs()
    return toe, heel

def swing_mask(env):
    stance, u, desired, _ = swing_targets(env)
    return (~stance) & (u > .08) & (u < .82), desired

def penalty_values(toe, heel, desired, mask, force, speed, active, reverse):
    leading = torch.where(reverse[:, None], heel, toe)
    # Earlier/later edges are shaped by the trajectory, capped at 20 mm.
    deficit = ((desired.clamp(max=.020) - leading) / .010).clamp(0, 4)
    clearance = (deficit.square() * mask).amax(dim=1) * active
    near_floor = torch.minimum(toe, heel) < .006
    contact = force.norm(dim=-1) > .03
    # force is normalized by robot weight; lateral resistance remains visible
    # even when a snagged toe's horizontal velocity has fallen to zero.
    resistance = (force[..., :2].norm(dim=-1) / .20).square().clamp(max=9)
    scrape = ((contact.float() + resistance) * mask * near_floor).amax(dim=1) * active
    stalled = mask & near_floor & (speed < .015) & (active[:, None] > .5)
    return clearance, scrape, stalled

def measurements(env):
    toe, heel = toe_geometry(env)
    mask, desired = swing_mask(env)
    robot = env.scene["robot"]
    ids = robot.find_sites(("l_sole", "r_sole"), preserve_order=True)[0]
    sensor = env.scene["feet_contact"]
    names = [n.split("/")[-1] for n in sensor.primary_names]
    order = [names.index("l_foot_link_1"), names.index("r_foot_link_1")]
    force = sensor.data.force[:, order] / (env.cfg.sunday_mass * 9.81)
    speed = robot.data.site_lin_vel_w[:, ids, :2].norm(dim=-1)
    active = gait_weight(env)
    reverse = env.command_manager.get_command("twist")[:, 0] < -.005
    return penalty_values(toe, heel, desired, mask, force, speed, active, reverse)

def ramp(env):
    return .15 + .85 * min(1.0, env.common_step_counter / (32 * 150))

def toe_clearance_cost(env):
    return measurements(env)[0] * ramp(env)

def swing_scrape_cost(env):
    return measurements(env)[1] * ramp(env)

def velocity_tracking_cost(env):
    command=env.command_manager.get_command("twist")[:,0]
    factor=torch.where(command<-.005,env.cfg.r27_reverse_scale,1.)
    return base.reward(env,"velocity_cost")*factor

def tracking_shortfall_values(actual_vx,command_vx):
    signed=actual_vx*torch.sign(command_vx)
    deficit=((.95*command_vx.abs()-signed)/.02).clamp(min=0,max=3)
    return deficit.square()*(command_vx.abs()>=.025)

def tracking_shortfall(env):
    command=env.command_manager.get_command("twist")[:,0]
    actual=env.scene["robot"].data.root_link_lin_vel_b[:,0]
    return tracking_shortfall_values(actual,command)*(env.episode_length_buf*env.step_dt>1.2)*gait_weight(env)

def straight_yaw_jitter_values(actual,command,reverse_yaw_scale=1.):
    scale=torch.where(command[:,0]<-.025,reverse_yaw_scale,1.)
    return (actual/.08).square().clamp(max=9)*(command[:,2].abs()<.02)*(command[:,0].abs()>.025)*scale

def straight_yaw_jitter(env):
    command=env.command_manager.get_command("twist")
    actual=env.scene["robot"].data.root_link_ang_vel_b[:,2]
    return straight_yaw_jitter_values(actual,command,env.cfg.r27_reverse_yaw_scale)*gait_weight(env)

class TurnRateWindow:
    """Signed mean yaw tracking after turn entry, allowing normal gait sway."""
    def __init__(self,num_envs,device):
        self.mean=torch.zeros(num_envs,device=device)
        self.age=torch.zeros_like(self.mean)
        self.direction=torch.zeros_like(self.mean)

    def reset(self,env_ids=None):
        ids=slice(None) if env_ids is None else env_ids
        self.mean[ids]=0.;self.age[ids]=0.;self.direction[ids]=0.

    def update(self,actual,command,dt):
        pure=(command[:,:2].norm(dim=1)<.025)&(command[:,2].abs()>.05)
        direction=torch.where(pure,command[:,2].sign(),0.)
        entered=pure&(direction!=self.direction)
        smoothed=self.mean+(1.-math.exp(-dt/.35))*(actual-self.mean)
        self.mean=torch.where(entered,actual,torch.where(pure,smoothed,0.))
        self.age=torch.where(entered,dt,torch.where(pure,self.age+dt,0.))
        self.direction=direction
        deficit=((.95*command[:,2].abs()-self.mean*direction)/.03).clamp(min=0,max=3)
        return deficit.square()*pure*(self.age>1.2)

class TurnTrackingCost(ManagerTermBase):
    def __init__(self,cfg,env):
        super().__init__(env)
        self.window=TurnRateWindow(env.num_envs,env.device)

    def reset(self,env_ids=None):self.window.reset(env_ids)

    def __call__(self,env):
        actual=env.scene["robot"].data.root_link_ang_vel_b[:,2]
        command=env.command_manager.get_command("twist")
        return self.window.update(actual,command,env.step_dt)*gait_weight(env)

class StraightPathWindow:
    """Cross-track and observable heading errors on a straight command segment."""
    def __init__(self,num_envs,device):
        self.origin=torch.zeros(num_envs,2,device=device)
        self.normal=torch.zeros_like(self.origin)
        self.direction=torch.zeros(num_envs,device=device)
        self.age=torch.zeros_like(self.direction)

    def reset(self,env_ids=None):
        ids=slice(None) if env_ids is None else env_ids
        self.origin[ids]=0.;self.normal[ids]=0.;self.direction[ids]=0.;self.age[ids]=0.

    def update(self,position,heading_error,command,target_yaw,dt):
        straight=(command[:,0].abs()>.025)&(command[:,1].abs()<.005)&(command[:,2].abs()<.02)
        direction=torch.where(straight,command[:,0].sign(),0.)
        entered=straight&(direction!=self.direction)
        normal=torch.stack([-target_yaw.sin(),target_yaw.cos()],dim=1)
        self.origin=torch.where(entered[:,None],position,self.origin)
        self.normal=torch.where(entered[:,None],normal,self.normal)
        self.age=torch.where(entered,dt,torch.where(straight,self.age+dt,0.))
        self.direction=direction
        cross_track=((position-self.origin)*self.normal).sum(dim=1)
        cost=(cross_track/.06).square().clamp(max=9)+(heading_error/.05).square().clamp(max=9)
        return cost*straight*(self.age>.8)

class StraightPathCost(ManagerTermBase):
    def __init__(self,cfg,env):
        super().__init__(env)
        self.window=StraightPathWindow(env.num_envs,env.device)

    def reset(self,env_ids=None):self.window.reset(env_ids)

    def __call__(self,env):
        heading=base.heading(env)
        return self.window.update(env.scene["robot"].data.root_link_pos_w[:,:2],
            torch.atan2(heading[:,0],heading[:,1]),env.command_manager.get_command("twist"),
            env.command_manager.get_term("twist").target_yaw,env.step_dt)*gait_weight(env)

class SwingStallCost(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(env)
        self.ticks = torch.zeros(env.num_envs, 2, device=env.device)

    def reset(self, env_ids=None):
        self.ticks[slice(None) if env_ids is None else env_ids] = 0

    def __call__(self, env):
        stalled = measurements(env)[2]
        self.ticks = torch.where(stalled, self.ticks + env.step_dt, 0.0)
        return ((self.ticks - .06).clamp(min=0) / .12).square().clamp(max=4).amax(dim=1) * ramp(env)


class ReverseSpeedWindow:
    """Positive return for signed mean reverse tracking; slow/fast both cost."""
    def __init__(self,n,device):
        self.mean=torch.zeros(n,device=device);self.age=torch.zeros_like(self.mean)
        self.active=torch.zeros(n,device=device,dtype=torch.bool)
    def reset(self,ids=None):
        ids=slice(None) if ids is None else ids
        self.mean[ids]=0.;self.age[ids]=0.;self.active[ids]=False
    def update(self,actual_vx,command,dt):
        reverse=(command[:,0]<-.025)&(command[:,1:].abs().sum(1)<.02)
        entered=reverse&~self.active
        filtered=self.mean+(1.-math.exp(-dt/.7))*(-actual_vx-self.mean)
        self.mean=torch.where(reverse,torch.where(entered,-actual_vx,filtered),0.)
        self.age=torch.where(entered,dt,torch.where(reverse,self.age+dt,0.));self.active=reverse
        error=command[:,0].abs()-self.mean
        return (1./(1.+(error/.008).square()))*reverse*(self.age>1.2)


class ReverseSpeedQuality(ManagerTermBase):
    def __init__(self,cfg,env):
        super().__init__(env);self.window=ReverseSpeedWindow(env.num_envs,env.device)
    def reset(self,env_ids=None):self.window.reset(env_ids)
    def __call__(self,env):
        return self.window.update(env.scene['robot'].data.root_link_lin_vel_b[:,0],env.command_manager.get_command('twist'),env.step_dt)


class StraightMotionQualityWindow:
    """Command progress, path quality and absolute reverse yaw; no idle payment."""
    def __init__(self,n,device):
        self.origin=torch.zeros(n,2,device=device);self.normal=torch.zeros_like(self.origin)
        self.direction=torch.zeros(n,device=device);self.age=torch.zeros_like(self.direction)
        self.speed=torch.zeros_like(self.direction);self.lateral=torch.zeros_like(self.direction)
        self.absolute_yaw=torch.zeros_like(self.direction)

    def reset(self,ids=None):
        ids=slice(None) if ids is None else ids
        for value in (self.origin,self.normal,self.direction,self.age,self.speed,self.lateral,self.absolute_yaw):value[ids]=0.

    def update(self,position,velocity,yaw,heading_error,command,target_yaw,dt):
        straight=(command[:,0].abs()>.025)&(command[:,1].abs()<.005)&(command[:,2].abs()<.02)
        direction=torch.where(straight,command[:,0].sign(),0.)
        entered=straight&(direction!=self.direction)
        self.origin=torch.where(entered[:,None],position,self.origin)
        self.normal=torch.where(entered[:,None],torch.stack([-target_yaw.sin(),target_yaw.cos()],1),self.normal)
        self.age=torch.where(entered,dt,torch.where(straight,self.age+dt,0.))
        signed=velocity[:,0]*direction
        self.speed=torch.where(straight,torch.where(entered,signed,self.speed+(1-math.exp(-dt/.7))*(signed-self.speed)),0.)
        # Two seconds suppress normal gait sway before measuring sustained bias.
        self.lateral=torch.where(straight,torch.where(entered,torch.zeros_like(self.lateral),self.lateral+(1-math.exp(-dt/2.))*(velocity[:,1]-self.lateral)),0.)
        absolute=yaw.abs()
        self.absolute_yaw=torch.where(straight,torch.where(entered,absolute,self.absolute_yaw+(1-math.exp(-dt/.35))*(absolute-self.absolute_yaw)),0.)
        self.direction=direction
        progress=(self.speed/(.95*command[:,0].abs().clamp(min=.025))).clamp(0,1)
        cross_track=((position-self.origin)*self.normal).sum(1)
        path=1./(1.+(cross_track/.08).square()+(heading_error/.06).square()+(self.lateral/.006).square())
        reverse_yaw=1./(1.+(self.absolute_yaw/.05).square())
        return (path*progress*straight*(self.age>.8),
                reverse_yaw*progress*(direction<0)*(self.age>1.2))


class StraightMotionQuality(ManagerTermBase):
    def __init__(self,cfg,env):
        super().__init__(env);self.window=StraightMotionQualityWindow(env.num_envs,env.device)
    def reset(self,env_ids=None):self.window.reset(env_ids)
    def __call__(self,env):
        robot=env.scene['robot'].data;heading=base.heading(env)
        path,reverse_yaw=self.window.update(robot.root_link_pos_w[:,:2],robot.root_link_lin_vel_b[:,:2],
            robot.root_link_ang_vel_b[:,2],torch.atan2(heading[:,0],heading[:,1]),env.command_manager.get_command('twist'),
            env.command_manager.get_term('twist').target_yaw,env.step_dt)
        return (6.*path+4.*reverse_yaw)*gait_weight(env)

