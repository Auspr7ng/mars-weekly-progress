"""R27 overlays the selected R26 Round4 reward and unchanged physical limits."""
from dataclasses import dataclass, fields
from copy import deepcopy
import torch
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor.contact_sensor import ContactSensorCfg,ContactMatch
from week7_locomotion.env_cfg import Week7EnvCfg, make_env as baseline_env, agent_cfg as baseline_agent
from week7_locomotion.mdp import Week7Twist, Week7TwistCfg, ArmReference, ArmReferenceCfg
from week7_locomotion.mdp import HeldArmAction, HeldArmActionCfg
from .interface import TERMS, advance_arm_stick
from . import observations, rewards

@dataclass(kw_only=True)
class R27EnvCfg(Week7EnvCfg):
    r27_stage: str = "held"
    r27_forward_cap: float = .12
    r27_robustness: float = 0.
    r27_toe_scale: float = 1.
    r27_reverse_scale: float = 1.
    r27_reward_profile:str="v1"
    r27_noise_profile:str="v1"
    r27_nominal_fraction:float=0.
    r27_noise_ramp_iterations:int=0
    r27_stability_scale:float=1.
    r27_reverse_yaw_scale:float=1.
    r27_turn_tracking_scale:float=0.
    r27_straight_path_scale:float=0.
    r27_long_straight_fraction:float=0.
    r27_foot_alignment_scale:float=0.
    r27_foot_gap_scale:float=0.
    r27_foot_sweep_scale:float=0.
    r27_foot_mean_scale:float=0.
    r27_foot_turn_scale:float=1.
    r27_foot_focus_fraction:float=0.
    r27_moving_foot_focus:bool=False
    r27_trunk_upright_scale:float=0.
    r27_trunk_reward_profile:str='quadratic_v12'
    r27_reverse_speed_quality_scale:float=0.
    r27_straight_motion_quality_scale:float=0.
    r27_training_safety_scale:float=0.
    r27_training_safety_profile:str='foot_orientation_v18'
    r27_moving_arm_rehearsal_fraction:float=0.

@dataclass(kw_only=True)
class ActionCfg(HeldArmActionCfg):
    def build(self, env):
        return DelayedAction(self, env)

class DelayedAction(HeldArmAction):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.previous_applied = torch.zeros_like(self._raw)
        self.lag = torch.zeros(self.num_envs,1,device=self.device,dtype=torch.bool)

    def reset(self,env_ids=None):
        super().reset(env_ids)
        ids=slice(None) if env_ids is None else env_ids
        self.previous_applied[ids]=0
        self.lag[ids]=torch.rand_like(self.lag[ids],dtype=torch.float32)<(.5 if self._env.cfg.r27_robustness else 0.)
        self.lag[:int(self.num_envs*self._env.cfg.r27_nominal_fraction)]=False

    def process_actions(self,actions):
        applied=torch.where(self.lag,self.previous_applied,actions)
        super().process_actions(applied)
        self.previous_applied.copy_(actions)
        # Preserve previous raw software output even when actuation is delayed.
        self._raw.copy_(actions.clamp(-1,1))
        if hasattr(self._env,"r27_finger_targets"):
            ids,targets=self._env.r27_finger_targets
            self.targets[:,ids]=targets

@dataclass(kw_only=True)
class TwistCfg(Week7TwistCfg):
    def build(self, env):
        return BoundedTwist(self, env)

class BoundedTwist(Week7Twist):
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        from .foot_focus import FootFocusCycle
        self.foot_focus=FootFocusCycle(self.num_envs,self.device)

    def _resample_command(self, env_ids):
        count=len(env_ids)
        draw=torch.rand(count,device=self.device)
        self.target[env_ids]=0
        cap=self._env.cfg.r27_forward_cap
        forward=torch.empty(count,device=self.device).uniform_(.03,cap)
        reverse=-torch.empty(count,device=self.device).uniform_(.03,.06)
        # 15% stop, 40% forward, 25% reverse, 20% pure turns; both yaw signs.
        speed=torch.where(draw<.55,forward,reverse)
        self.target[env_ids,0]=torch.where((draw>=.15)&(draw<.80),speed,0.)
        yaw=torch.empty(count,device=self.device).uniform_(.08,.25)
        yaw*=torch.where(torch.rand(count,device=self.device)<.5,-1.,1.)
        turning=(draw>=.80)|((draw>=.45)&(draw<.55))
        self.target[env_ids,2]=torch.where(turning,yaw,0.)
        fraction=getattr(self._env.cfg,"r27_long_straight_fraction",0.)
        if fraction and self.override is None:
            long=torch.rand(count,device=self.device)<fraction
            ids=env_ids[long]
            speed=torch.where(torch.rand(len(ids),device=self.device)<.5,min(.06,cap),cap)
            self.target[ids]=0.;self.target[ids,0]=speed
            self.time_left[ids]=torch.empty(len(ids),device=self.device).uniform_(18.,24.)
        if getattr(self._env.cfg,'r27_foot_mean_scale',0.) and self.override is None:
            # Keep long straight rehearsal; add both signs of low/high pure
            # turns among the remaining short command rows.
            focus=(self.time_left[env_ids]<18.)&(torch.rand(count,device=self.device)<.28)
            ids=env_ids[focus]
            rate=torch.where(torch.rand(len(ids),device=self.device)<.5,.12,.20)
            rate*=torch.where(torch.rand(len(ids),device=self.device)<.5,-1.,1.)
            self.target[ids]=0.;self.target[ids,2]=rate
            self.time_left[ids]=torch.empty(len(ids),device=self.device).uniform_(4.,7.)
        focused_posture=getattr(self._env.cfg,'r27_trunk_reward_profile','quadratic_v12')=='focused_positive_v14'
        if focused_posture and self.override is None:
            # Retain long-forward rows; about15% of remaining short proposals
            # rehearse20-second standing with normally slewed arm requests.
            stand=(self.time_left[env_ids]<18.)&(torch.rand(count,device=self.device)<.15)
            ids=env_ids[stand];self.target[ids]=0.
            self.time_left[ids]=torch.empty(len(ids),device=self.device).uniform_(18.,24.)
        focus=getattr(self._env.cfg,'r27_foot_focus_fraction',0.)
        if focus and self.override is None:
            self.foot_focus.resample(env_ids,self._env.episode_length_buf[env_ids]==0,
                self.target,self.time_left,focus,cap,posture_focus=focused_posture)
        if getattr(self._env.cfg,'r27_straight_motion_quality_scale',0.) and self.override is None:
            critical=env_ids[full_lift_rehearsal_rows(self._env.cfg,env_ids)]
            if len(critical):
                self.target[critical]=0.;self.target[critical,0]=min(.12,cap)
                self.time_left[critical]=torch.empty(len(critical),device=self.device).uniform_(20.,24.)
                self.foot_focus.mask[critical]=False


def full_lift_rehearsal_rows(cfg,ids):
    """Spread a15percent stress cohort across both clean/noisy training rows."""
    return (ids%20<3) if getattr(cfg,'r27_straight_motion_quality_scale',0.) else torch.zeros_like(ids,dtype=torch.bool)

def rehearse_arm_endpoints(term,env_ids):
    # Endpoint coverage is a reset-only training distribution change. It must
    # never teleport arms when a moving-arm request is resampled in an episode.
    focus=getattr(term._env.cfg,'r27_foot_focus_fraction',0.)
    if not (term._env.cfg.r27_long_straight_fraction or focus or getattr(term._env.cfg,'r27_straight_motion_quality_scale',0.)) or term.override is not None:return
    if not bool((term._env.episode_length_buf[env_ids]==0).all()):return
    selected=torch.rand(len(env_ids),device=term.device)<.5
    critical=full_lift_rehearsal_rows(term._env.cfg,env_ids)
    selected|=critical
    cycle=term._env.command_manager.get_term('twist').foot_focus if focus else None
    if focus:selected|=cycle.mask[env_ids]
    ids=env_ids[selected]
    if not len(ids):return
    from week7_locomotion.mdp import arm_pose_bank
    from week7_locomotion.symmetry import mirror_arm_offsets
    modes=torch.randint(7,(len(ids),),device=term.device)
    if focus:modes=torch.where(cycle.mask[ids],cycle.pose[ids],modes)
    critical_selected=full_lift_rehearsal_rows(term._env.cfg,ids)
    modes=torch.where(critical_selected,4,modes)
    offsets=arm_pose_bank(term.device)[modes]
    reflected=torch.rand(len(ids),1,device=term.device)<.5
    reflected&=~critical_selected[:,None]
    offsets=torch.where(reflected,mirror_arm_offsets(offsets),offsets)
    home=term.robot.data.default_joint_pos[ids][:,term.ids]
    limits=term.robot.data.soft_joint_pos_limits[ids][:,term.ids]
    desired=(home+offsets).clamp(min=limits[...,0],max=limits[...,1])
    term.targets[ids]=desired;term.offsets[ids]=desired-home;term.pose_index[ids]=modes
    term.robot.write_joint_state_to_sim(desired,torch.zeros_like(desired),term.ids,ids)

class EndpointArms(ArmReference):
    def _resample_command(self,env_ids):
        # Stress rows hold FullLift between resets; physical writes stay reset-only.
        critical=full_lift_rehearsal_rows(self._env.cfg,env_ids)
        if self.override is None:
            env_ids=env_ids[~critical|(self._env.episode_length_buf[env_ids]==0)]
            if not len(env_ids):return
        super()._resample_command(env_ids)
        rehearse_arm_endpoints(self,env_ids)

@dataclass(kw_only=True)
class EndpointArmsCfg(ArmReferenceCfg):
    def build(self,env):return EndpointArms(self,env)

@dataclass(kw_only=True)
class MovingArmsCfg(ArmReferenceCfg):
    def build(self, env):
        return MovingArms(self, env)

class MovingArms(ArmReference):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.request = self.offsets.clone()

    def _resample_command(self, env_ids):
        # Native held-pose reset is permitted only at an episode boundary.
        if bool((self._env.episode_length_buf[env_ids] == 0).all()):
            super()._resample_command(env_ids)
            rehearse_arm_endpoints(self,env_ids)
            self.request[env_ids] = self.offsets[env_ids]
        elif self.override is None:
            if self._env.cfg.r27_stage=='held':
                from .arm_rehearsal import moving_rows
                env_ids=env_ids[moving_rows(env_ids,self._env.cfg.r27_moving_arm_rehearsal_fraction)]
                if not len(env_ids):return
            # Explicit ten-joint requests include asymmetric poses in training.
            from week7_locomotion.mdp import arm_pose_bank
            self.request[env_ids] = arm_pose_bank(self.device)[torch.randint(7, (len(env_ids),), device=self.device)]

    def _update_command(self):
        fraction=getattr(self._env.cfg,'r27_moving_arm_rehearsal_fraction',0.)
        if self._env.cfg.r27_stage != "moving" and not fraction:
            return
        home = self.robot.data.default_joint_pos[:, self.ids]
        limits = self.robot.data.soft_joint_pos_limits[:, self.ids]
        request=self.request
        if self._env.cfg.r27_moving_foot_focus:
            from .foot_focus import moving_focus_requests
            from week7_locomotion.mdp import arm_pose_bank
            request=moving_focus_requests(request,self._env.command_manager.get_term('twist').foot_focus,arm_pose_bank(self.device))
        critical=full_lift_rehearsal_rows(self._env.cfg,torch.arange(len(request),device=self.device))
        if bool(critical.any()) and self.override is None:
            from week7_locomotion.mdp import arm_pose_bank
            request=request.clone();request[critical]=arm_pose_bank(self.device)[4]
        if self._env.cfg.r27_stage=='held':
            from .arm_rehearsal import moving_rows
            mask=moving_rows(torch.arange(len(request),device=self.device),fraction)
            request=torch.where(mask[:,None],request,self.offsets)
        desired = (home + request).clamp(min=limits[..., 0], max=limits[..., 1])
        self.targets += (desired - self.targets).clamp(-.65 * self._env.step_dt, .65 * self._env.step_dt)
        self.offsets = self.targets - home

def make_env(num_envs=256, seed=2747, play=False, stage="held", forward_cap=.12, robustness=0.,toe_scale=1.,reverse_scale=1.,reward_profile="v1",noise_profile="v1",nominal_fraction=0.,noise_ramp_iterations=0,stability_scale=1.,teacher=False,reverse_yaw_scale=1.,turn_tracking_scale=0.,straight_path_scale=0.,long_straight_fraction=0.,foot_alignment_scale=0.,foot_gap_scale=0.,foot_sweep_scale=0.,foot_mean_scale=0.,foot_turn_scale=1.,foot_focus_fraction=0.,moving_foot_focus=False,trunk_upright_scale=0.,trunk_reward_profile='quadratic_v12',reverse_speed_quality_scale=0.,straight_motion_quality_scale=0.,training_safety_scale=0.,training_safety_profile='foot_orientation_v18',moving_arm_rehearsal_fraction=0.):
    if stage not in ("held", "moving") or not .03 <= forward_cap <= .20:
        raise ValueError("Invalid R27 stage or forward cap")
    base = baseline_env(num_envs, seed, play=play, training_round=4, progress_override=1.0)
    cfg = R27EnvCfg(**{f.name: getattr(base, f.name) for f in fields(base)})
    cfg.sunday_revision = 27
    cfg.r27_stage, cfg.r27_forward_cap = stage, forward_cap
    if not 0<=moving_arm_rehearsal_fraction<=.75:raise ValueError('Moving arm rehearsal fraction must be0..0.75')
    if moving_arm_rehearsal_fraction and (play or stage!='held'):raise ValueError('Mixed arm rehearsal is for held-stage training only')
    cfg.r27_moving_arm_rehearsal_fraction=moving_arm_rehearsal_fraction
    cfg.r27_robustness=robustness
    if reward_profile not in ("v1","tracking_v2") or noise_profile not in ("v1","mixture_v2"):
        raise ValueError("Unknown reward/noise profile")
    if not 0<=nominal_fraction<=.5 or noise_ramp_iterations<0:raise ValueError("Invalid rehearsal/curriculum")
    if nominal_fraction and noise_profile!="mixture_v2":raise ValueError("Rehearsal requires mixture_v2")
    cfg.r27_reward_profile,cfg.r27_noise_profile=reward_profile,noise_profile
    cfg.r27_nominal_fraction,cfg.r27_noise_ramp_iterations=nominal_fraction,noise_ramp_iterations
    if not 1.<=stability_scale<=3.:raise ValueError("Stability scale must be 1..3")
    cfg.r27_stability_scale=stability_scale
    if not 1.<=reverse_yaw_scale<=3.:raise ValueError("Reverse yaw scale must be 1..3")
    cfg.r27_reverse_yaw_scale=reverse_yaw_scale
    if not 0<=reverse_speed_quality_scale<=20:raise ValueError('Reverse speed quality scale must be0..20')
    cfg.r27_reverse_speed_quality_scale=reverse_speed_quality_scale
    if reverse_speed_quality_scale:
        cfg.rewards['reverse_speed_quality']=RewardTermCfg(func=rewards.ReverseSpeedQuality,weight=reverse_speed_quality_scale)
    if not 0.<=turn_tracking_scale<=3.:raise ValueError("Turn tracking scale must be 0..3")
    cfg.r27_turn_tracking_scale=turn_tracking_scale
    if not 0.<=straight_path_scale<=3.:raise ValueError("Straight path scale must be 0..3")
    cfg.r27_straight_path_scale=straight_path_scale
    if not 0<=straight_motion_quality_scale<=2:raise ValueError('Straight motion quality scale must be0..2')
    cfg.r27_straight_motion_quality_scale=straight_motion_quality_scale
    if straight_motion_quality_scale:
        cfg.rewards['straight_motion_quality']=RewardTermCfg(func=rewards.StraightMotionQuality,weight=straight_motion_quality_scale)
    if not 0<=training_safety_scale<=2:raise ValueError('Training safety scale must be0..2')
    if play and training_safety_scale:raise ValueError('Training-only safety termination is not a play/evaluation gate')
    cfg.r27_training_safety_scale=training_safety_scale
    from .training_safety import PROFILES
    if training_safety_profile not in PROFILES:raise ValueError('Unknown training safety profile')
    if training_safety_profile!='foot_orientation_v18' and not training_safety_scale:raise ValueError('Early safety profile requires training safety costs')
    cfg.r27_training_safety_profile=training_safety_profile
    if training_safety_scale:
        from . import training_safety
        cfg.terminations['training_safety']=TerminationTermCfg(func=training_safety.failure,time_out=False)
        cfg.rewards['training_safety_terminal']=RewardTermCfg(func=training_safety.penalty_rate,weight=-40.*training_safety_scale)
    if not 0.<=long_straight_fraction<=.5:raise ValueError("Long straight rehearsal fraction must be 0..0.5")
    cfg.r27_long_straight_fraction=long_straight_fraction
    from . import foot_safety
    for name,value in (("foot_alignment_scale",foot_alignment_scale),("foot_gap_scale",foot_gap_scale),("foot_sweep_scale",foot_sweep_scale),("foot_mean_scale",foot_mean_scale)):
        if not 0<=value<=4:raise ValueError(name+" must be0..4")
        setattr(cfg,"r27_"+name,value)
    if not 1<=foot_turn_scale<=4:raise ValueError('Foot turn scale must be1..4')
    cfg.r27_foot_turn_scale=foot_turn_scale
    if not 0<=foot_focus_fraction<=.35:raise ValueError('Foot focus fraction must be0..0.35')
    if foot_focus_fraction and (not foot_mean_scale or not foot_gap_scale):raise ValueError('Foot focus requires mean-angle and gap rewards')
    cfg.r27_foot_focus_fraction=foot_focus_fraction
    if moving_foot_focus and (stage!='moving' or not foot_focus_fraction):raise ValueError('Moving foot focus requires moving stage and focused episodes')
    cfg.r27_moving_foot_focus=bool(moving_foot_focus)
    if not 0<=trunk_upright_scale<=4:raise ValueError('Trunk upright scale must be0..4')
    cfg.r27_trunk_upright_scale=trunk_upright_scale
    if trunk_reward_profile not in ('quadratic_v12','bounded_positive_v13','focused_positive_v14'):raise ValueError('Unknown trunk reward profile')
    cfg.r27_trunk_reward_profile=trunk_reward_profile
    if trunk_upright_scale:
        from .posture import center_cost,rearward_cost,center_quality,rearward_quality,FocusedQuality
        if trunk_reward_profile=='focused_positive_v14':
            cfg.rewards['torso_focused_quality']=RewardTermCfg(func=FocusedQuality,weight=trunk_upright_scale)
        elif trunk_reward_profile=='bounded_positive_v13':
            cfg.rewards['torso_pitch_quality']=RewardTermCfg(func=center_quality,weight=8.*trunk_upright_scale)
            cfg.rewards['torso_rearward_quality']=RewardTermCfg(func=rearward_quality,weight=2.*trunk_upright_scale)
        else:
            cfg.rewards['torso_pitch_center']=RewardTermCfg(func=center_cost,weight=-trunk_upright_scale)
            cfg.rewards['torso_rearward']=RewardTermCfg(func=rearward_cost,weight=-2.*trunk_upright_scale)
    cfg.scene.sensors=(*cfg.scene.sensors,ContactSensorCfg(name='r27_foot_pair',
        primary=ContactMatch(mode='body',pattern='l_foot_link_1',entity='robot'),
        secondary=ContactMatch(mode='body',pattern='r_foot_link_1',entity='robot'),
        fields=('found','force','dist'),reduce='netforce',history_length=10))
    if foot_alignment_scale:
        cfg.rewards['toe_in_cost']=RewardTermCfg(func=foot_safety.inward_cost,weight=-6.*foot_alignment_scale)
        cfg.rewards['foot_heading_cost'].weight=-5.*foot_alignment_scale
    if foot_gap_scale:cfg.rewards['foot_pair_gap']=RewardTermCfg(func=foot_safety.gap_cost,weight=-3.*foot_gap_scale)
    if foot_sweep_scale:
        cfg.rewards['foot_pair_sweep']=RewardTermCfg(func=foot_safety.sweep_cost,weight=-2.5*foot_sweep_scale)
        cfg.rewards['foot_pair_collision']=RewardTermCfg(func=foot_safety.collision_cost,weight=-12.*foot_sweep_scale)
    if foot_mean_scale:
        cfg.rewards['foot_mean_inward']=RewardTermCfg(func=foot_safety.MeanInwardCost,weight=-foot_mean_scale)
    if foot_focus_fraction:
        cfg.rewards['foot_gap_guard']=RewardTermCfg(func=foot_safety.GapGuardCost,weight=-2.*foot_gap_scale)
    if not .25<=toe_scale<=3. or not 1.<=reverse_scale<=3.:raise ValueError("Reward scale outside bounded search")
    cfg.r27_toe_scale,cfg.r27_reverse_scale=toe_scale,reverse_scale
    cfg.actions["residual"]=ActionCfg(entity_name="robot",joint_names=cfg.actions["residual"].joint_names)
    cfg.commands["twist"] = TwistCfg(stage="control", resampling_time_range=(3., 8.))
    if long_straight_fraction or foot_focus_fraction or straight_motion_quality_scale:
        cfg.commands["arms"]=EndpointArmsCfg(resampling_time_range=cfg.commands["arms"].resampling_time_range)
        # The existing term subtracts planned gait sway before estimating
        # sustained lateral bias; strengthen that early drift signal.
        if long_straight_fraction or foot_focus_fraction:cfg.rewards["lateral_bias"].weight*=3.
    if stage == "moving" or moving_arm_rehearsal_fraction:
        cfg.commands["arms"] = MovingArmsCfg(resampling_time_range=(2., 5.))
    # Fresh configs isolate critic's privileged observations from actor changes.
    cfg.observations["actor"].terms = {name: ObservationTermCfg(func=observations.term, params={"name": name}) for name in TERMS}
    cfg.rewards["toe_edge_clearance"] = RewardTermCfg(func=rewards.toe_clearance_cost, weight=-1.5)
    cfg.rewards["swing_scrape"] = RewardTermCfg(func=rewards.swing_scrape_cost, weight=-2.0)
    cfg.rewards["swing_stall"] = RewardTermCfg(func=rewards.SwingStallCost, weight=-1.0)
    for name in ("toe_edge_clearance","swing_scrape","swing_stall"):
        cfg.rewards[name].weight*=toe_scale
    cfg.rewards["velocity_cost"].func=rewards.velocity_tracking_cost
    cfg.rewards["velocity_cost"].params={}
    if reward_profile=="tracking_v2":
        cfg.rewards["tracking_shortfall"]=RewardTermCfg(func=rewards.tracking_shortfall,weight=-2.)
        cfg.rewards["straight_yaw_jitter"]=RewardTermCfg(func=rewards.straight_yaw_jitter,weight=-.8)
        cfg.rewards["action_rate"].weight=-.08
        cfg.rewards["quality_stop_cost"].weight=-2.25
        cfg.rewards["quality_stop_feet"].weight=-2.25
        for name in ("straight_yaw_jitter","quality_stop_cost","quality_stop_feet","action_rate"):
            cfg.rewards[name].weight*=stability_scale
    if turn_tracking_scale:
        cfg.rewards["turn_tracking_shortfall"]=RewardTermCfg(func=rewards.TurnTrackingCost,weight=-2.*turn_tracking_scale)
    if straight_path_scale:
        cfg.rewards["straight_path_drift"]=RewardTermCfg(func=rewards.StraightPathCost,weight=-straight_path_scale)
    if teacher:
        cfg.observations["teacher"]=deepcopy(cfg.observations["actor"])
        cfg.observations["teacher"].enable_corruption=False
    from .robustness import apply
    apply(cfg,robustness)
    return cfg

def agent_cfg():
    cfg = baseline_agent(4)
    # R26's 510-dimensional symmetry transform must never see 445 inputs.
    cfg.algorithm.symmetry_cfg = None
    cfg.algorithm.learning_rate = 5e-5
    return cfg

