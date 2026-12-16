"""GPU parity of the 445-input observation history and target ownership."""
import bootstrap
bootstrap.configure_warp()
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from r27.env_cfg import make_env
from r27.interface import TERMS, ReferenceHistory, contract
from r27.rewards import measurements, toe_geometry
from atomic_io import write_json
from week7_locomotion.mdp import arm_pose_bank

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=bootstrap.WEEK/"results/environment_check.json")
    args=p.parse_args()
    torch.set_num_threads(4)
    env=ManagerBasedRlEnv(make_env(7, play=True),device="cuda:0")
    try:
        arms=env.command_manager.get_term("arms")
        arms.override=arm_pose_bank("cuda:0")
        twist=env.command_manager.get_term("twist")
        twist.override=[.06,0.,0.]
        obs,_=env.reset(seed=2747)
        histories=[ReferenceHistory() for _ in range(7)]
        max_error={k:0. for k in TERMS}
        def compare(obs, reset=False):
            values=env._r27_encoder.values
            predicted=np.stack([histories[i].push({k:v[i].cpu().numpy() for k,v in values.items()},reset=reset) for i in range(7)])
            actual=obs["actor"].cpu().numpy()
            offset=0
            for name,size in TERMS.items():
                max_error[name]=max(max_error[name],float(np.abs(actual[:,offset:offset+5*size]-predicted[:,offset:offset+5*size]).max()))
                offset+=5*size
        compare(obs,reset=True)
        action=env.action_manager.get_term("residual")
        checks=dict(actor_shape=tuple(obs["actor"].shape)==(7,445),critic_shape=tuple(obs["critic"].shape)==(7,108),
                    only_22_encoder_channels=len(action.ids)==22,
                    no_body_velocity_term="velocity_feedback" not in env.cfg.observations["actor"].terms,
                    twelve_leg_outputs=len(action.leg_columns)==12)
        actions=torch.zeros(7,22,device=env.device)
        actions[:,[i for i,n in enumerate(action.names) if n not in [action.names[j] for j in action.leg_columns.tolist()]]]=1.
        action.process_actions(actions)
        checks["external_arm_ownership"]=bool(torch.equal(action.targets[:,arms.ids],arms.targets))
        checks["finite_toe_geometry"]=all(bool(torch.isfinite(v).all()) for v in toe_geometry(env))
        checks["finite_toe_costs"]=all(bool(torch.isfinite(v).all()) for v in measurements(env))
        finite=True
        for _ in range(16):
            obs,reward,_,_,_=env.step(torch.zeros_like(actions))
            compare(obs)
            finite &= bool(torch.isfinite(obs["actor"]).all() and torch.isfinite(reward).all())
        checks["finite_physics"]=finite
        checks["term_by_term_history_parity"]=max(max_error.values())<1e-6
        selected=torch.tensor([1,6],device=env.device)
        retained=torch.tensor([0,2,3,4,5],device=env.device)
        previous_velocity=env._r27_encoder.velocity[retained].clone()
        obs,_=env.reset(env_ids=selected)
        checks["subset_reset_encoder_velocity_zero"]=bool((env._r27_encoder.velocity[selected]==0).all())
        checks["subset_reset_preserves_other_encoder_filters"]=bool(torch.equal(env._r27_encoder.velocity[retained],previous_velocity))
        checks["subset_reset_held_pose"]=bool(torch.allclose(arms.offsets[selected],arms.override[selected]))
        twist.override=None
        twist._resample_command(torch.arange(7,device=env.device))
        checks["low_speed_cap"]=bool((twist.target[:,0]<=.120001).all())
        (bootstrap.WEEK/"config").mkdir(exist_ok=True)
        args.output.parent.mkdir(parents=True,exist_ok=True)
        write_json(bootstrap.WEEK/"config/actor_contract.json",contract(action.names))
        report=dict(checks=checks,passed=all(checks.values()),term_max_abs_errors=max_error,
                    scope="Simulation/NumPy replay history parity; no real-log or hardware parity claimed")
        write_json(args.output,report)
        print("R27_ENVIRONMENT_CHECK "+json.dumps(report),flush=True)
        if not report["passed"]: raise SystemExit(1)
    finally:
        env.close()

if __name__=="__main__":main()
