"""First-episode torso-pitch diagnostics for standing and all motion commands."""
import bootstrap
bootstrap.configure_warp()
import argparse,json
from dataclasses import asdict
from pathlib import Path
import torch
from tensordict import TensorDict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner,RslRlVecEnvWrapper
from r27.env_cfg import make_env,agent_cfg
from r27.posture import Monitor,CONTRACT as TORSO_CONTRACT
from r27.foot_safety import Monitor as FootMonitor,CONTRACT as FOOT_CONTRACT
from sunday_locomotion.mdp import sole_geometry
from week7_locomotion.mdp import arm_pose_bank
from evaluate import POSE_NAMES

COMMANDS=dict(stop=[0.,0.,0.],forward_slow=[.06,0.,0.],forward=[.12,0.,0.],reverse=[-.04,0.,0.],
    left=[0.,0.,.12],right=[0.,0.,-.12])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('checkpoint',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seconds',type=float,default=12.)
    p.add_argument('--trials',type=int,default=2);p.add_argument('--seed',type=int,default=22742)
    p.add_argument('--commands',nargs='+',choices=tuple(COMMANDS),default=list(COMMANDS))
    p.add_argument('--robustness',type=float,default=0.);p.add_argument('--moving-arms',action='store_true')
    p.add_argument('--noise-profile',choices=('mixture_v2',),default='mixture_v2')
    p.add_argument('--require-foot-safety',action='store_true');p.add_argument('--require-trunk-upright',action='store_true')
    p.add_argument('--action-diagnostics',action='store_true',help='Read-only action/torque saturation statistics; never release evidence')
    args=p.parse_args()
    if not 3<=args.seconds<=30 or not 1<=args.trials<=16:p.error('seconds3..30 and trials1..16 required')
    torch.set_num_threads(4);spec=json.loads((args.checkpoint.parent/'run.json').read_text())
    groups=[];cmd=[];refs=[];bank=arm_pose_bank()
    for pose,name in enumerate(POSE_NAMES):
        for mode in args.commands:
            start=len(cmd)
            for _ in range(args.trials):cmd.append(COMMANDS[mode]);refs.append(bank[pose].tolist())
            groups.append((name,mode,start,len(cmd)))
    n=len(cmd);cfg=make_env(n,args.seed,stage='moving' if args.moving_arms else 'held',
        forward_cap=spec['forward_cap_m_s'],robustness=args.robustness,noise_profile='mixture_v2')
    cfg.week7_randomize_phase=True;cfg.episode_length_s=args.seconds+1.;cfg.rewards={};cfg.terminations.pop('boundary',None)
    cfg.observations['actor'].enable_corruption=args.robustness>0
    env=ManagerBasedRlEnv(cfg,device='cuda:0')
    try:
        wrapper=RslRlVecEnvWrapper(env,clip_actions=1.)
        runner=MjlabOnPolicyRunner(wrapper,asdict(agent_cfg()),log_dir=None,device='cuda:0');runner.load(str(args.checkpoint), load_cfg={"actor": True, "critic": True})
        actor=runner.get_inference_policy(device='cuda:0');env.command_manager.get_term('twist').override=cmd
        env.command_manager.get_term('arms').override=refs
        obs,_=env.reset(seed=args.seed);alive=torch.ones(n,device=env.device,dtype=torch.bool)
        monitor=Monitor(n,env.device);feet=FootMonitor(n,env.device)
        speed_sum=torch.zeros(n,device=env.device);count=torch.zeros_like(speed_sum)
        yaw_sum=torch.zeros_like(speed_sum);clearance_sum=torch.zeros_like(speed_sum)
        if args.action_diagnostics:
            term=env.action_manager.get_term('residual');legs=term.leg_columns
            leg_names=[term.names[i] for i in legs.tolist()]
            torque_ids=[list(env.scene['robot'].actuator_names).index(name) for name in leg_names]
            sums={key:torch.zeros(n,12,device=env.device) for key in ('raw','saturation','position','target','torque_saturation')}
        with torch.inference_mode():
            for step in range(round(args.seconds/env.step_dt)):
                if args.moving_arms and step%100==0:
                    arms=env.command_manager.get_term('arms')
                    for index,(_,_,start,stop) in enumerate(groups):arms.request[start:stop]=bank[(index+step//100)%7].to(env.device)
                raw=actor(TensorDict(obs,batch_size=[n]));action=raw.clamp(-1,1)
                obs,_,terminated,truncated,_=env.step(action);alive&=~(terminated|truncated)
                settled=step*env.step_dt>=1.4;monitor.observe(env,alive,settled);feet.observe(env,alive,settled)
                valid=alive&settled;speed_sum+=env.scene['robot'].data.root_link_lin_vel_b[:,:2].norm(dim=1)*valid;count+=valid
                yaw_sum+=env.scene['robot'].data.root_link_ang_vel_b[:,2].abs()*valid
                clearance_sum+=sole_geometry(env)[1].clamp(min=0).amax(dim=1)*valid
                if args.action_diagnostics:
                    values=dict(raw=raw[:,legs],saturation=(raw[:,legs].abs()>=.98).float(),
                        position=env.scene['robot'].data.joint_pos[:,term.leg_ids],target=term.targets[:,term.leg_ids],
                        torque_saturation=(env.scene['robot'].data.actuator_force[:,torque_ids].abs()>=.95*term.torque_limits[torque_ids]).float())
                    for key,value in values.items():sums[key]+=value*valid[:,None]
        motion_pass=alive&(count>0)
        for _,mode,start,stop in groups:
            if mode=='stop':motion_pass[start:stop]&=(speed_sum[start:stop]/count[start:stop].clamp(min=1)<=.025)&(yaw_sum[start:stop]/count[start:stop].clamp(min=1)<=.08)&(clearance_sum[start:stop]/count[start:stop].clamp(min=1)<=.010)
        passed=motion_pass.clone()
        if args.require_foot_safety:passed&=feet.passed
        if args.require_trunk_upright:passed&=monitor.passed
        cases=[dict(pose=pose,mode=mode,trials=stop-start,survived=int(alive[start:stop].sum()),
            pass_count=int(passed[start:stop].sum()),motion_pass_count=int(motion_pass[start:stop].sum()),
            torso=monitor.case(start,stop),foot_safety=feet.case(start,stop),
            mean_planar_speed_m_s=(speed_sum[start:stop]/count[start:stop].clamp(min=1)).tolist()) for pose,mode,start,stop in groups]
        if args.action_diagnostics:
            for case,(_,_,start,stop) in zip(cases,groups):
                total=count[start:stop].sum().clamp(min=1)
                case['action_diagnostics']=[dict(name=name,**{key:float(value[start:stop,j].sum()/total) for key,value in sums.items()}) for j,name in enumerate(leg_names)]
        report=dict(checkpoint=str(args.checkpoint.resolve()),seconds=args.seconds,seed=args.seed,robustness=args.robustness,
            noise_profile='mixture_v2',moving_arms=args.moving_arms,sign='Positive forward; negative rearward sagittal root pitch in degrees',cases=cases,
            foot_safety_required=args.require_foot_safety,foot_safety_contract=FOOT_CONTRACT,
            trunk_upright_required=args.require_trunk_upright,trunk_upright_contract=TORSO_CONTRACT,
            total_trials=n,all_gates_passes=int(passed.sum()),diagnostic_only=not args.require_trunk_upright or args.action_diagnostics)
        args.output.parent.mkdir(exist_ok=True,parents=True);args.output.write_text(json.dumps(report,indent=2)+'\n')
        print('POSTURE_DIAGNOSTICS '+str(args.output),flush=True)
    finally:env.close()

if __name__=='__main__':main()
