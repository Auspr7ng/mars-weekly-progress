"""Bounded R27 simulation PPO, explicit R26 migration, atomic status/checkpoints."""
import bootstrap
bootstrap.configure_warp()

import argparse
from dataclasses import asdict
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import time
from zoneinfo import ZoneInfo
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.os import dump_yaml
from atomic_io import replace_with_retry, write_json
from r27.interface import TASK_VERSION, REWARD_VERSION, contract
from r27.env_cfg import make_env, agent_cfg
from r27.transfer import transfer

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def timestamp():
    return datetime.now(ZoneInfo("America/Indianapolis")).isoformat()

class StopTraining(Exception):
    pass

class LocalRunner(MjlabOnPolicyRunner):
    def save(self, path, infos=None):
        if hasattr(self,'verify_frozen_actor'):self.verify_frozen_actor()
        final = Path(path)
        staging = final.with_suffix(".saving")
        super().save(str(staging), infos)
        replace_with_retry(staging, final)
        self.last_checkpoint = str(final.resolve())

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--envs", type=int, default=512)
    p.add_argument("--iterations", type=int, default=800)
    p.add_argument("--seed", type=int, default=2747)
    p.add_argument("--stage", choices=("held", "moving"), default="held")
    p.add_argument("--forward-cap", type=float, default=.12)
    p.add_argument("--robustness",type=float,default=.5)
    p.add_argument("--toe-scale",type=float,default=1.)
    p.add_argument("--reverse-scale",type=float,default=1.)
    p.add_argument("--reward-profile",choices=("v1","tracking_v2"),default="v1")
    p.add_argument("--noise-profile",choices=("v1","mixture_v2"),default="v1")
    p.add_argument("--nominal-fraction",type=float,default=0.)
    p.add_argument("--noise-ramp-iterations",type=int,default=0)
    p.add_argument("--learning-rate",type=float,default=5e-5)
    p.add_argument("--lr-schedule",choices=("adaptive","fixed"),default="adaptive")
    p.add_argument("--stability-scale",type=float,default=1.)
    p.add_argument("--reverse-yaw-scale",type=float,default=1.)
    p.add_argument("--turn-tracking-scale",type=float,default=0.)
    p.add_argument("--straight-path-scale",type=float,default=0.)
    p.add_argument("--long-straight-fraction",type=float,default=0.)
    p.add_argument("--foot-alignment-scale",type=float,default=0.)
    p.add_argument("--foot-gap-scale",type=float,default=0.)
    p.add_argument("--foot-sweep-scale",type=float,default=0.)
    p.add_argument("--foot-mean-scale",type=float,default=0.)
    p.add_argument("--foot-turn-scale",type=float,default=1.)
    p.add_argument("--foot-focus-fraction",type=float,default=0.)
    p.add_argument("--moving-foot-focus",action="store_true")
    p.add_argument("--trunk-upright-scale",type=float,default=0.)
    p.add_argument("--trunk-reward-profile",choices=('quadratic_v12','bounded_positive_v13','focused_positive_v14'),default='quadratic_v12')
    p.add_argument("--denoise-coef",type=float,default=0.)
    p.add_argument("--denoise-from",type=Path)
    p.add_argument('--denoise-projection',choices=('uniform','foot_tangent_v15','clipped_foot_v19b'),default='uniform')
    p.add_argument('--denoise-nullspace-scale',type=float,default=1.)
    p.add_argument('--actor-update-scope',choices=('full','head_only_v16','last_block_v17','all_features_v18','foot_nullspace_v19'),default='full')
    p.add_argument('--reverse-speed-quality-scale',type=float,default=0.)
    p.add_argument('--straight-motion-quality-scale',type=float,default=0.)
    p.add_argument('--training-safety-scale',type=float,default=0.)
    p.add_argument('--training-safety-profile',choices=('foot_orientation_v18','early_all_failures_v18b'),default='foot_orientation_v18')
    p.add_argument('--moving-arm-rehearsal-fraction',type=float,default=0.)
    p.add_argument('--critic-learning-rate-ratio',type=float,default=1.)
    p.add_argument("--actor-bundle",type=Path,default=bootstrap.WEEK/"reference/robust05")
    initialization = p.add_mutually_exclusive_group()
    initialization.add_argument("--resume", type=Path)
    initialization.add_argument("--init-from", type=Path,
        default=None, help="445-input R27 checkpoint; fresh optimizer and local reward ramp")
    args = p.parse_args()
    if not 1 <= args.envs <= 1024 or not 1 <= args.iterations <= 10000:
        p.error("envs 1..1024 and iterations 1..10000 required")
    run = args.run_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    if (run / "run.json").exists():
        raise ValueError("Use a new run directory, including when resuming")
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    baseline = bootstrap.WEEK7 / "policies/r26_round4_checkpoint600"
    parent = args.resume or args.init_from or baseline / "model_600.pt"
    source_spec = json.loads((parent.parent / "run.json").read_text())
    expected = json.loads((baseline / "actor_contract.json").read_text())
    if not (args.resume or args.init_from) and sha(parent) != expected["source_checkpoint_sha256"]:
        raise ValueError("Selected R26 parent hash mismatch")
    dynamics = bootstrap.BASE / "policies/joystick_walking_r25_300/dynamics"
    for filename, key in (("sunday_a1_locomotion.xml", "model_sha256"), ("arm_home.json", "nominal_sha256")):
        if sha(dynamics / filename) != expected[key]:
            raise ValueError("Frozen physical model/Home hash mismatch")
    if (args.resume or args.init_from) and source_spec["task_version"] != TASK_VERSION:
        raise ValueError("R27 resume/init requires an R27 checkpoint")
    if args.resume and (source_spec["stage"] != args.stage or source_spec["forward_cap_m_s"] != args.forward_cap or source_spec.get("robustness",0)!=args.robustness or source_spec.get("toe_scale",1)!=args.toe_scale or source_spec.get("reverse_scale",1)!=args.reverse_scale):
        raise ValueError("Use --init-from when changing stage or command cap")
    if args.resume:
        for name,default in (("reward_profile","v1"),("noise_profile","v1"),("nominal_fraction",0.),("noise_ramp_iterations",0),("learning_rate",5e-5),("lr_schedule","adaptive"),("stability_scale",1.),("denoise_coef",0.),("reverse_yaw_scale",1.),("turn_tracking_scale",0.),("straight_path_scale",0.),("long_straight_fraction",0.),("foot_alignment_scale",0.),("foot_gap_scale",0.),("foot_sweep_scale",0.),("foot_mean_scale",0.),("foot_turn_scale",1.),("foot_focus_fraction",0.),("moving_foot_focus",False),("trunk_upright_scale",0.)):
            if source_spec.get(name,default)!=getattr(args,name):raise ValueError("Use --init-from when changing "+name)
    if not 0<=args.denoise_coef<=1. or (args.denoise_coef and args.denoise_from is None):p.error("denoise coefficient 0..1 and explicit teacher required")
    feature_adaptation=args.actor_update_scope in ('last_block_v17','all_features_v18')
    clipped_consistency=args.denoise_projection=='clipped_foot_v19b'
    arm_history_weight=(1. if clipped_consistency else .1) if feature_adaptation else 0.
    if feature_adaptation and not args.denoise_coef:p.error('Feature adaptation requires a frozen teacher')
    if not 0<=args.denoise_nullspace_scale<=1:p.error('Denoise nullspace scale must be0..1')
    if args.denoise_projection!='uniform' and not args.denoise_coef:p.error('Projected denoising requires a teacher coefficient')
    if args.denoise_projection=='uniform' and args.denoise_nullspace_scale!=1:p.error('Uniform denoising requires nullspace scale1')
    if clipped_consistency and args.actor_update_scope not in ('head_only_v16','last_block_v17'):p.error('Clipped foot consistency requires head-only or last-block updates')
    if args.resume and (source_spec.get('denoise_projection','uniform')!=args.denoise_projection or source_spec.get('denoise_nullspace_scale',1.)!=args.denoise_nullspace_scale):raise ValueError('Use --init-from when changing the gait prior')
    if args.resume and (source_spec.get('actor_update_scope','full')!=args.actor_update_scope or source_spec.get('reverse_speed_quality_scale',0.)!=args.reverse_speed_quality_scale):raise ValueError('Use --init-from when changing actor scope or reverse quality')
    if args.resume and source_spec.get('straight_motion_quality_scale',0.)!=args.straight_motion_quality_scale:raise ValueError('Use --init-from when changing straight quality')
    if args.resume and source_spec.get('training_safety_scale',0.)!=args.training_safety_scale:raise ValueError('Use --init-from when changing training safety')
    if args.resume and source_spec.get('training_safety_profile','foot_orientation_v18')!=args.training_safety_profile:raise ValueError('Use --init-from when changing training safety profile')
    if args.resume and source_spec.get('moving_arm_rehearsal_fraction',0.)!=args.moving_arm_rehearsal_fraction:raise ValueError('Use --init-from when changing arm rehearsal')
    if args.resume and source_spec.get('critic_learning_rate_ratio',1.)!=args.critic_learning_rate_ratio:raise ValueError('Use --init-from when changing optimizer groups')
    if not 1<=args.critic_learning_rate_ratio<=30 or (args.critic_learning_rate_ratio!=1 and args.lr_schedule!='fixed'):p.error('Critic ratio1..30 requires fixed schedule when separate')
    if args.resume and source_spec.get('trunk_reward_profile','quadratic_v12')!=args.trunk_reward_profile:raise ValueError('Use --init-from when changing trunk reward profile')
    if args.denoise_from:
        teacher_spec=json.loads((args.denoise_from.parent/"run.json").read_text())
        if teacher_spec["task_version"]!=TASK_VERSION:raise ValueError("Teacher must use the same 445-input actor")
        if any(teacher_spec.get(key)!=expected[key] for key in ("model_sha256","nominal_sha256")):raise ValueError("Teacher model/Home mismatch")
        if args.resume and source_spec.get("denoise_teacher_sha256")!=sha(args.denoise_from):raise ValueError("Cannot change teacher during resume")
    if not 1e-6<=args.learning_rate<=1e-3:p.error("learning-rate must be 1e-6..1e-3")
    cfg = make_env(args.envs, args.seed, stage=args.stage, forward_cap=args.forward_cap,robustness=args.robustness,toe_scale=args.toe_scale,reverse_scale=args.reverse_scale,
        reward_profile=args.reward_profile,noise_profile=args.noise_profile,nominal_fraction=args.nominal_fraction,noise_ramp_iterations=args.noise_ramp_iterations,
        stability_scale=args.stability_scale,teacher=args.denoise_coef>0 and args.denoise_projection!='clipped_foot_v19b',reverse_yaw_scale=args.reverse_yaw_scale,turn_tracking_scale=args.turn_tracking_scale,
        straight_path_scale=args.straight_path_scale,long_straight_fraction=args.long_straight_fraction,
        foot_alignment_scale=args.foot_alignment_scale,foot_gap_scale=args.foot_gap_scale,foot_sweep_scale=args.foot_sweep_scale,
        foot_mean_scale=args.foot_mean_scale,foot_turn_scale=args.foot_turn_scale,foot_focus_fraction=args.foot_focus_fraction,moving_foot_focus=args.moving_foot_focus,trunk_upright_scale=args.trunk_upright_scale,trunk_reward_profile=args.trunk_reward_profile,reverse_speed_quality_scale=args.reverse_speed_quality_scale,straight_motion_quality_scale=args.straight_motion_quality_scale,training_safety_scale=args.training_safety_scale,training_safety_profile=args.training_safety_profile,moving_arm_rehearsal_fraction=args.moving_arm_rehearsal_fraction)
    acfg = agent_cfg()
    acfg.algorithm.learning_rate=args.learning_rate
    acfg.algorithm.schedule=args.lr_schedule
    acfg.seed, acfg.max_iterations = args.seed, args.iterations
    git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=bootstrap.WEEK, text=True).strip()
    reward_version=REWARD_VERSION
    if args.reward_profile=="tracking_v2":reward_version="r27.tracking_stop_rehearsal.v2"
    if args.denoise_coef:reward_version="r27.tracking_stop_denoise.v3"
    if args.reverse_yaw_scale>1:reward_version="r27.reverse_yaw_denoise.v4"
    if args.turn_tracking_scale:reward_version="r27.turn_window_denoise.v5"
    if args.straight_path_scale:reward_version="r27.straight_path_turn_denoise.v6"
    if args.long_straight_fraction:reward_version="r27.long_straight_endpoint.v7"
    require_foot=any((args.foot_alignment_scale,args.foot_gap_scale,args.foot_sweep_scale,args.foot_mean_scale))
    if require_foot:reward_version="r27.foot_clearance_toe_in.v8"
    if args.foot_mean_scale:reward_version="r27.foot_mean_turn_startup.v9"
    if args.foot_focus_fraction:reward_version="r27.foot_failure_rehearsal_guard.v10"
    if args.moving_foot_focus:reward_version="r27.moving_home_turn_rehearsal.v11"
    if args.trunk_upright_scale:reward_version="r27.torso_rearward_correction.v12"
    if args.trunk_upright_scale and args.trunk_reward_profile=='bounded_positive_v13':reward_version='r27.torso_positive_upright.v13'
    if args.trunk_upright_scale and args.trunk_reward_profile=='focused_positive_v14':reward_version='r27.torso_focused_upright.v14'
    if args.denoise_projection=='foot_tangent_v15':reward_version='r27.motion_preserving_torso.v15'
    if args.actor_update_scope=='head_only_v16' or args.reverse_speed_quality_scale:reward_version='r27.reverse_margin_head_adaptation.v16'
    if args.actor_update_scope=='last_block_v17' or args.straight_motion_quality_scale:reward_version='r27.straight_quality_feature_adaptation.v17'
    if args.actor_update_scope=='all_features_v18' or args.training_safety_scale:reward_version='r27.terminal_safety_all_feature.v18'
    if args.training_safety_profile=='early_all_failures_v18b':reward_version='r27.early_all_failure_terminal.v18b'
    if args.moving_arm_rehearsal_fraction:reward_version='r27.joint_arm_rehearsal.v18c'
    if args.actor_update_scope=='foot_nullspace_v19':reward_version='r27.projected_foot_head_update.v19'
    if args.denoise_projection=='clipped_foot_v19b':reward_version='r27.clipped_foot_consistency.v19b'
    if clipped_consistency and feature_adaptation:reward_version='r27.clipped_foot_feature_update.v20'
    from r27.posture import CONTRACT as TORSO_CONTRACT
    from r27.foot_safety import CONTRACT as FOOT_CONTRACT
    spec = dict(task_version=TASK_VERSION, revision=27, training_round=1,
        reward_version=reward_version,run_name=run.name,stage=args.stage,
        actor_inputs=445, critic_inputs=108, actor_outputs=22, applied_leg_outputs=12,
        history_length=5, num_envs=args.envs, iterations_requested=args.iterations,
        seed=args.seed, forward_cap_m_s=args.forward_cap, swing_target_m=.045,
        parent_checkpoint=str(parent.resolve()), parent_checkpoint_sha256=sha(parent),
        model_sha256=expected["model_sha256"], nominal_sha256=expected["nominal_sha256"],
        git_commit=git_commit, started=timestamp(), simulation_only=True, accepted=False,
        hardware_release=False, physical_limits_changed=False, resume=bool(args.resume),
        sensor_model="Nominal provisional 4096-tick encoders, 20ms finite difference, EMA alpha=.3, clip=10rad/s; ideal body gyro/gravity/relative yaw",
        robustness=args.robustness,
        toe_scale=args.toe_scale,reverse_scale=args.reverse_scale,
        reward_profile=args.reward_profile,noise_profile=args.noise_profile,nominal_fraction=args.nominal_fraction,
        noise_ramp_iterations=args.noise_ramp_iterations,learning_rate=args.learning_rate,
        lr_schedule=args.lr_schedule,
        stability_scale=args.stability_scale,denoise_coef=args.denoise_coef,
        denoise_projection=args.denoise_projection,denoise_nullspace_scale=args.denoise_nullspace_scale,
        actor_update_scope=args.actor_update_scope,reverse_speed_quality_scale=args.reverse_speed_quality_scale,
        straight_motion_quality_scale=args.straight_motion_quality_scale,
        denoise_arm_history_weight=arm_history_weight,training_safety_scale=args.training_safety_scale,training_safety_profile=args.training_safety_profile,moving_arm_rehearsal_fraction=args.moving_arm_rehearsal_fraction,
        critic_learning_rate_ratio=args.critic_learning_rate_ratio,
        reverse_yaw_scale=args.reverse_yaw_scale,
        turn_tracking_scale=args.turn_tracking_scale,
        straight_path_scale=args.straight_path_scale,
        long_straight_fraction=args.long_straight_fraction,
        foot_alignment_scale=args.foot_alignment_scale,foot_gap_scale=args.foot_gap_scale,foot_sweep_scale=args.foot_sweep_scale,
        foot_mean_scale=args.foot_mean_scale,foot_turn_scale=args.foot_turn_scale,
        foot_focus_fraction=args.foot_focus_fraction,
        moving_foot_focus=args.moving_foot_focus,
        trunk_upright_scale=args.trunk_upright_scale,trunk_upright_contract=TORSO_CONTRACT if args.trunk_upright_scale else None,
        trunk_reward_profile=args.trunk_reward_profile,
        foot_focus_training=dict(episode_fraction=args.foot_focus_fraction,pose_probabilities=dict(home=.6,lift_spread=.2,spread=.1,asymmetric=.1),
            commands=['right','stop','forward','stop','right','stop','reverse','stop','left','stop'],
            randomized_start_stages=[0,2,6],motion_duration_s=[4.,7.],stop_duration_s=[2.,4.],
            turn_mean_target_deg=.75,stop_mean_target_deg=1.,gap_guard_margin_m=.024,gap_guard_decay_s=.3,
            arm_pose_changes='Only at reset; moving stage subsequently uses normal slewed requests',
            long_rehearsal='Existing long-command proposal remains on non-focused episodes') if args.foot_focus_fraction else None,
        foot_mean_training=dict(ema_seconds=.4,target_deg=1.5,normalization_deg=2.,warmup_s=1.2,idle_scale=1.5,
            startup_gap_target_m=.035,startup_seconds=1.2,extra_turn_fraction_of_nonlong_rows=.28,turn_rate_endpoints=[.12,.20]) if args.foot_mean_scale else None,
        foot_safety_contract=FOOT_CONTRACT if require_foot else None,
        long_straight_distribution=dict(fraction=args.long_straight_fraction,duration_s=[18.,24.],speeds_m_s=[min(.06,args.forward_cap),args.forward_cap],
            reset_only_arm_endpoint_fraction=.5,all_seven_poses=True,includes_mirrored_asymmetric=True) if args.long_straight_fraction else None,
        denoise_teacher=str(args.denoise_from.resolve()) if args.denoise_from else None,
        denoise_teacher_sha256=sha(args.denoise_from) if args.denoise_from else None,
        denoise_teacher_input=('same_noisy_actor_history' if args.denoise_projection=='clipped_foot_v19b' else 'clean_observable_history') if args.denoise_coef else None,
        denoise_scope="Training-only ideal 445 observable channels; frozen teacher; leg-only auxiliary loss normalized by .05 action units; no PPO sample augmentation" if args.denoise_coef else None,
        actor_initialization_bundle=str(args.actor_bundle.resolve()) if not(args.resume or args.init_from) else None,
        actor_initialization_sha256=sha(args.actor_bundle/"actor.npz") if not(args.resume or args.init_from) else None,
        scope_decision="User explicitly requested simulation only; real-log parity and laboratory calibration deferred, not claimed complete",
        reward_changes={"toe_edge_clearance": -1.5, "swing_scrape": -2., "swing_stall": -1.},
        reward_ramp_updates=150, dependencies={n:importlib.metadata.version(n) for n in
            ("torch", "mujoco", "mujoco-warp", "warp-lang", "rsl-rl-lib")})
    from r27.robustness import ranges
    if args.trunk_reward_profile=='focused_positive_v14':
        spec['torso_focus_training']=dict(command_reward_factors=dict(right=4.,left=2.,stop=1.5,other=1.),
            turn_bonus_requires='Signed actual yaw EMA(.35s), scaled continuously to95% of command; standing in place cannot earn extra turn multiplier',
            long_stop_fraction_of_nonlong_proposals=.15,long_stop_duration_s=[18.,24.],limits_unchanged=True)
        if spec['foot_focus_training']:
            spec['foot_focus_training'].update(pose_probabilities=dict(home=.3,lift=.1,spread=.1,lift_spread=.1,full_lift=.2,full_spread=.1,asymmetric=.1),
                randomized_start_stages=[0,1,2,3,6,9],startup_stop_duration_s=[4.,6.])
        if spec['foot_mean_training']:spec['foot_mean_training'].update(stop_target_deg=.75,stop_warmup_s=.35,idle_scale=3.)
    if args.reverse_speed_quality_scale:spec['reverse_speed_quality']=dict(weight=args.reverse_speed_quality_scale,normalization_m_s=.008,signed_speed_ema_s=.7,target_fraction=1.,warmup_s=1.2,positive_bounded=True,symmetric_under_and_overspeed=True)
    if args.straight_motion_quality_scale:
        spec['straight_motion_quality']=dict(scale=args.straight_motion_quality_scale,path_weight=6.,reverse_absolute_yaw_weight=4.,
            cross_track_scale_m=.08,heading_scale_rad=.06,lateral_mean_scale_m_s=.006,lateral_ema_s=2.,
            yaw_scale_rad_s=.05,absolute_yaw_ema_s=.35,progress_ema_s=.7,progress_target_fraction=.95,
            path_warmup_s=.8,reverse_yaw_warmup_s=1.2,no_idle_payment=True,positive_bounded=True)
    if feature_adaptation:
        spec['denoise_scope']=('Training-only same-noisy445 teacher; clipped-leg loss scaled.01, raw-arm-history loss weight1 scaled.05; no PPO augmentation' if clipped_consistency else 'Training-only clean445-channel teacher; leg loss plus0.1-weight nonactuating raw-arm-history loss; normalized by.05 action units; no PPO augmentation')
        spec['denoise_teacher_confidence']=dict(source='Latest same-noisy observable gravity' if clipped_consistency else 'Latest clean observable gravity',full_weight_tilt_deg=4.,zero_weight_tilt_deg=10.,applies_to='Leg auxiliary loss only; no release allowance')
    if args.training_safety_scale:
        from r27.training_safety import contract as training_contract
        spec['training_safety']=training_contract(args.training_safety_scale,args.training_safety_profile)
    if args.straight_motion_quality_scale:
        spec['full_lift_straight_rehearsal']=dict(environment_fraction=.15,mask='env_id modulo20 less than3',pose='full_lift',
            command_m_s=[min(.12,args.forward_cap),0.,0.],duration_s=[20.,24.],reset_only_physical_pose=True,
            held_and_moving_stages=True,other_rows='Existing seven-pose/motion/foot-focus training',physics_limits_unchanged=True)
    spec["domain_randomization"]=ranges(args.robustness)
    spec["domain_randomization"].update(profile=args.noise_profile,nominal_fraction=args.nominal_fraction,
        sensor_amplitude_ramp_updates=args.noise_ramp_iterations,
        bias_reset="independent bounded resample" if args.noise_profile=="mixture_v2" else "legacy additive reset")
    spec["reward_changes"].update({name:cfg.rewards[name].weight for name in
        ("velocity_cost","action_rate","quality_stop_cost","quality_stop_feet","tracking_shortfall","straight_yaw_jitter","turn_tracking_shortfall","straight_path_drift","lateral_bias",
         "toe_in_cost","foot_heading_cost","quality_foot_separation","foot_pair_gap","foot_pair_sweep","foot_pair_collision","foot_mean_inward","foot_gap_guard","torso_pitch_center","torso_rearward","torso_pitch_quality","torso_rearward_quality","torso_focused_quality","reverse_speed_quality","straight_motion_quality","training_safety_terminal") if name in cfg.rewards})
    # Preserve all task sources used by this run, including the unchanged imports.
    for label, root in (("week10", bootstrap.WEEK / "code"), ("week7", bootstrap.WEEK7 / "code"),
                        ("week4", bootstrap.BASE / "code/src/sunday_locomotion")):
        for f in root.rglob("*.py"):
            out = run / "source" / label / f.relative_to(root)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(f.read_bytes())
    spec["source_hashes"] = {str(f.relative_to(run / "source")): sha(f) for f in (run / "source").rglob("*.py")}
    (run / "dynamics").mkdir()
    for name in ("sunday_a1_locomotion.xml", "arm_home.json"):
        (run / "dynamics" / name).write_bytes((dynamics / name).read_bytes())
    write_json(run / "run.json", spec)
    dump_yaml(run / "env.yaml", asdict(cfg))
    dump_yaml(run / "agent.yaml", asdict(acfg))
    status = dict(state="initializing", pid=os.getpid(), run_dir=str(run), run_name=run.name,
                  training_round=1, iterations_requested=args.iterations, started=timestamp(), updated=timestamp())
    write_json(run / "status.json", status)
    env = None
    try:
        env = ManagerBasedRlEnv(cfg, device="cuda:0")
        wrapper = RslRlVecEnvWrapper(env, clip_actions=1.)
        if args.training_safety_scale:env.reset(seed=args.seed)
        obs = wrapper.get_observations()
        assert obs["actor"].shape[-1] == 445 and obs["critic"].shape[-1] == 108
        if args.denoise_coef and args.denoise_projection!='clipped_foot_v19b' and obs["teacher"].shape[-1]!=445:raise ValueError("Invalid clean teacher observation history")
        if args.training_safety_scale:
            from r27 import training_safety,foot_safety
            initial=training_safety.failure(env)
            spec['training_safety_initial_state']=dict(unsafe_environments=int(initial.sum()),minimum_gap_m=float(foot_safety.gap(env).min()))
            write_json(run/'run.json',spec)
            if bool(initial.any()):raise ValueError('Unsafe initial geometry: do not train on unavoidable reset failures')
        names = env.action_manager.get_term("residual").names
        actor_contract=contract(names)
        actor_contract["reward_version"]=spec["reward_version"]
        write_json(run / "actor_contract.json", actor_contract)
        runner = LocalRunner(wrapper, asdict(acfg), str(run), device="cuda:0")
        from r27.optimizer_groups import configure as configure_optimizer_groups
        configure_optimizer_groups(runner,args.critic_learning_rate_ratio)
        if args.resume:
            runner.load(str(parent))
            runner.current_learning_iteration += 1
        elif args.init_from:
            runner.load(str(parent), load_cfg={"actor": True, "critic": True})
            runner.current_learning_iteration = 0
            # Continuation of an established gait must retain its full toe
            # shaping instead of weakening it during another150-update ramp.
            env.common_step_counter = 32*150 if args.actor_update_scope!='full' else 0
            if args.reward_profile=="tracking_v2":
                for network in (runner.alg.actor,runner.alg.critic):
                    network.obs_normalizer.count.clamp_(max=200_000)
                write_json(run/"initialization.json",dict(source=str(parent),optimizer_reset=True,normalizer_count_cap=200_000,
                    toe_shaping_full_from_start=args.actor_update_scope!='full'))
        else:
            migration = transfer(runner, parent, list(env.scene["robot"].joint_names), list(names),args.actor_bundle)
            write_json(run / "initialization.json", migration)
        if args.denoise_coef:
            from r27.denoise import install
            projection_metadata=install(runner,args.denoise_from,args.denoise_coef,args.denoise_projection,args.denoise_nullspace_scale,
                arm_weight=arm_history_weight,upright_confidence=feature_adaptation)
            if projection_metadata is not None:
                path=run/'denoise_projection.json'
                path.write_text(json.dumps(projection_metadata,indent=2)+'\n',encoding='utf-8',newline='\n')
                spec['denoise_projection_sha256']=sha(path)
                write_json(run/'run.json',spec)
        if args.actor_update_scope!='full':
            from r27.update_scope import install as install_scope
            reference=None
            if args.resume and args.actor_update_scope=='foot_nullspace_v19':
                previous_scope=parent.parent/'actor_update_scope.json'
                if sha(previous_scope)!=source_spec['actor_update_scope_sha256']:raise ValueError('Projected resume metadata hash mismatch')
                reference=json.loads(previous_scope.read_text(encoding='utf-8'))
            guard=install_scope(runner.alg.actor,env.action_manager.get_term('residual').leg_columns,args.actor_update_scope,env=env,reference=reference)
            if args.actor_update_scope=='foot_nullspace_v19':runner.alg.optimizer.register_step_post_hook(guard.after_step)
            runner.verify_frozen_actor=guard.verify
            path=run/'actor_update_scope.json';path.write_text(json.dumps(guard.metadata,indent=2)+'\n',encoding='utf-8',newline='\n')
            spec['actor_update_scope_sha256']=sha(path);write_json(run/'run.json',spec)
        if args.noise_profile=="mixture_v2":
            # Simulator/RNG state is not resumed, but the noise curriculum must
            # retain its absolute progress across 100-update process segments.
            from r27.sensor_noise import RehearsalSensorNoise
            for group in env.observation_manager._group_obs_class_instances.values():
                for noise in group.values():
                    if isinstance(noise,RehearsalSensorNoise):noise.calls=int(env.common_step_counter)
        runner.save(str(run / "model_initial.pt"))
        first = runner.current_learning_iteration
        status["first_iteration"] = first
        original_log = runner.logger.log
        start = time.perf_counter()
        def tracked_log(*a, **kw):
            original_log(*a, **kw)
            losses = {k:float(v) for k,v in kw["loss_dict"].items()}
            if args.denoise_coef and "symmetry" in losses:losses["denoise"]=losses.pop("symmetry")
            if not all(math.isfinite(v) for v in losses.values()):
                raise FloatingPointError("Nonfinite PPO loss")
            completed = runner.current_learning_iteration - first + 1
            status.update(state="running", iteration=runner.current_learning_iteration,
                iterations_completed=completed, transitions=completed * args.envs * 32,
                elapsed_s=time.perf_counter()-start, checkpoint=runner.last_checkpoint,
                curriculum=dict(stage=args.stage, forward_cap_m_s=args.forward_cap,
                    swing_target_m=.045, toe_reward_ramp=min(1., env.common_step_counter/(32*150)),
                    noise_profile=args.noise_profile,nominal_fraction=args.nominal_fraction,
                    sensor_noise_amplitude_fraction=.5+.5*min(1.,env.common_step_counter/(32*args.noise_ramp_iterations)) if args.noise_ramp_iterations else 1.),
                losses=losses, mean_reward=statistics.mean(runner.logger.rewbuffer) if runner.logger.rewbuffer else None,
                effective_learning_rate=runner.alg.learning_rate,
                optimizer_group_learning_rates=[group['lr'] for group in runner.alg.optimizer.param_groups],
                mean_episode_length_steps=statistics.mean(runner.logger.lenbuffer) if runner.logger.lenbuffer else None,
                updated=timestamp())
            if args.foot_focus_fraction:
                cycle=env.command_manager.get_term('twist').foot_focus
                status['foot_focus_rehearsal']=dict(environments=int(cycle.mask.sum()),
                    noisy_environments=int(cycle.mask[int(args.envs*args.nominal_fraction):].sum()),
                    pose_counts=torch.bincount(cycle.pose[cycle.mask],minlength=7).tolist(),
                    command_stage_visits=cycle.visits.tolist())
            if args.straight_motion_quality_scale:
                from r27.env_cfg import full_lift_rehearsal_rows
                critical=full_lift_rehearsal_rows(cfg,torch.arange(args.envs,device=env.device))
                twist=env.command_manager.get_term('twist')
                status['full_lift_straight_rehearsal']=dict(environments=int(critical.sum()),
                    noisy_environments=int(critical[int(args.envs*args.nominal_fraction):].sum()),
                    target_forward_min_m_s=float(twist.target[critical,0].min()) if bool(critical.any()) else None,
                    target_forward_max_m_s=float(twist.target[critical,0].max()) if bool(critical.any()) else None)
            if args.moving_arm_rehearsal_fraction:
                from r27.arm_rehearsal import moving_rows
                cohort=moving_rows(torch.arange(args.envs,device=env.device),args.moving_arm_rehearsal_fraction)
                status['mixed_arm_rehearsal']=dict(moving_environments=int(cohort.sum()),held_environments=int((~cohort).sum()),
                    noisy_moving_environments=int(cohort[int(args.envs*args.nominal_fraction):].sum()),slew_rad_s=.65)
            if args.trunk_reward_profile=='focused_positive_v14':
                from r27.posture import pitch_degrees,focus_factor
                pitch=pitch_degrees(env);command=env.command_manager.get_command('twist');factor=focus_factor(command)
                status['torso_training_snapshot']=dict(mean_pitch_deg=float(pitch.mean()),
                    rearward_p90_deg=float(torch.quantile((-pitch).clamp(min=0),.9)),
                    right_turn_rows=int((factor==4.).sum()),left_turn_rows=int((factor==2.).sum()),stop_rows=int((factor==1.5).sum()),
                    diagnostic_only=True)
            write_json(run / "status.json", status)
            with (run / "metrics.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(status, allow_nan=False) + "\n")
            if (run / "STOP").exists():
                runner.save(str(run / f"model_{runner.current_learning_iteration}_stopped.pt"))
                status["checkpoint"] = runner.last_checkpoint
                raise StopTraining()
        runner.logger.log = tracked_log
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
        status.update(state="completed", checkpoint=runner.last_checkpoint,
                      gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/1024**2, updated=timestamp())
    except (StopTraining, KeyboardInterrupt):
        status.update(state="stopped", updated=timestamp())
    except BaseException as exc:
        status.update(state="failed", error=repr(exc), updated=timestamp())
        raise
    finally:
        write_json(run / "status.json", status)
        if env is not None:
            env.close()
    print("R27_TRAINING_STATUS " + json.dumps(status), flush=True)

if __name__ == "__main__":
    main()

