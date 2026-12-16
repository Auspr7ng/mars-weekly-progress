"""Provisional bounded robustness ranges, inspired by the supplied robust05 note.

The archive does not contain training sources/ranges. These are explicit new
simulation assumptions, not a reproduction or measured hardware distributions.
"""
import math
from mjlab.envs import mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import UniformNoiseCfg, NoiseModelWithAdditiveBiasCfg
from mjlab.utils.noise import ConstantNoiseCfg
from .sensor_noise import RehearsalSensorNoiseCfg

def randomized_ids(env,env_ids):
    import torch
    if env_ids is None:env_ids=torch.arange(env.num_envs,device=env.device)
    return env_ids[env_ids>=int(env.num_envs*env.cfg.r27_nominal_fraction)]

def density(env,env_ids,**kwargs):
    ids=randomized_ids(env,env_ids)
    if len(ids):mdp.dr.pseudo_inertia(env,ids,**kwargs)

def friction(env,env_ids,**kwargs):
    ids=randomized_ids(env,env_ids)
    if len(ids):mdp.dr.geom_friction(env,ids,**kwargs)

def servo_gains(env,env_ids,**kwargs):
    ids=randomized_ids(env,env_ids)
    if len(ids):mdp.dr.pd_gains(env,ids,**kwargs)

def push(env,env_ids,**kwargs):
    ids=randomized_ids(env,env_ids)
    if len(ids):mdp.push_by_setting_velocity(env,ids,**kwargs)

for wrapper,original in ((density,mdp.dr.pseudo_inertia),(friction,mdp.dr.geom_friction),(servo_gains,mdp.dr.pd_gains)):
    wrapper.model_fields=original.model_fields
    wrapper.recompute=getattr(original,"recompute",0)

def ranges(level):
    if not 0 <= level <= 1:
        raise ValueError("Robustness must be between 0 and 1")
    return dict(level=level, gyro_noise_rad_s=.03*level, gyro_bias_rad_s=.02*level,
                gravity_noise=.04*level, joint_pos_noise_rad=.01*level,
                joint_pos_bias_rad=.005*level, joint_vel_noise_rad_s=.4*level,
                sensor_delay_steps=[0,1] if level else [0,0],
                action_delay_steps=[0,1] if level else [0,0],
                mass_inertia_density_scale=[1-.10*level,1+.10*level],
                foot_friction_scale=[1-.20*level,1+.20*level],
                servo_kp_kd_scale=[1-.20*level,1+.20*level],
                push_delta_v_m_s=.08*level, push_interval_s=[5.,9.],
                assumed_not_measured=True)

def apply(cfg, level):
    r=ranges(level)
    if not level:return
    noise={"gyro":(.25*r["gyro_noise_rad_s"],.25*r["gyro_bias_rad_s"]),
           "gravity":(r["gravity_noise"],0),
           "joint_pos":(r["joint_pos_noise_rad"],r["joint_pos_bias_rad"]),
           "joint_vel":(.05*r["joint_vel_noise_rad_s"],0)}
    for name,(amplitude,bias) in noise.items():
        term=cfg.observations["actor"].terms[name]
        random=UniformNoiseCfg(n_min=-amplitude,n_max=amplitude)
        if cfg.r27_noise_profile=="mixture_v2":
            term.noise=RehearsalSensorNoiseCfg(noise_cfg=random,
                bias_noise_cfg=UniformNoiseCfg(n_min=-bias,n_max=bias,operation="abs") if bias else ConstantNoiseCfg(bias=0.,operation="abs"),
                nominal_fraction=cfg.r27_nominal_fraction,ramp_steps=cfg.r27_noise_ramp_iterations*32)
        else:
            term.noise=(NoiseModelWithAdditiveBiasCfg(noise_cfg=random,
                bias_noise_cfg=UniformNoiseCfg(n_min=-bias,n_max=bias)) if bias else random)
            term.delay_max_lag=1
            term.delay_hold_prob=.9
    cfg.events["r27_density"]=EventTermCfg(func=mdp.dr.pseudo_inertia,mode="startup",
        params={"alpha_range":tuple(.5*math.log(v) for v in r["mass_inertia_density_scale"]),
                "asset_cfg":SceneEntityCfg("robot",body_names=("base_link",))})
    cfg.events["r27_friction"]=EventTermCfg(func=mdp.dr.geom_friction,mode="startup",
        params={"ranges":tuple(r["foot_friction_scale"]),"operation":"scale",
                "asset_cfg":SceneEntityCfg("robot",geom_names=(".*foot.*",))})
    cfg.events["r27_servo_gains"]=EventTermCfg(func=mdp.dr.pd_gains,mode="startup",
        params={"kp_range":tuple(r["servo_kp_kd_scale"]),"kd_range":tuple(r["servo_kp_kd_scale"])})
    cfg.events["r27_push"]=EventTermCfg(func=mdp.push_by_setting_velocity,mode="interval",
        interval_range_s=(5.,9.),params={"velocity_range":{"x":(-r["push_delta_v_m_s"],r["push_delta_v_m_s"]),
                                                                     "y":(-r["push_delta_v_m_s"],r["push_delta_v_m_s"])}})
    if cfg.r27_noise_profile=="mixture_v2":
        for name,func in (("r27_density",density),("r27_friction",friction),("r27_servo_gains",servo_gains),("r27_push",push)):
            cfg.events[name].func=func

