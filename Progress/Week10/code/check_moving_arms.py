"""Check dynamic arm target ownership, slew and absence of in-episode teleporting."""
import bootstrap
bootstrap.configure_warp()
import json
import torch
from mjlab.envs import ManagerBasedRlEnv
from atomic_io import write_json
from r27.env_cfg import make_env
from week7_locomotion.mdp import arm_pose_bank

def main():
    torch.set_num_threads(2)
    env=ManagerBasedRlEnv(make_env(7,play=True,stage="moving"),device="cuda:0")
    try:
        arms=env.command_manager.get_term("arms")
        arms.override=arm_pose_bank(env.device)
        env.command_manager.get_term("twist").override=[0.,0.,0.]
        obs,_=env.reset(seed=3747)
        before=env.scene["robot"].data.joint_pos.clone()
        previous=arms.targets.clone()
        env.episode_length_buf[:]=10
        arms.override=None
        arms._resample_command(torch.arange(7,device=env.device))
        arms.request[:]=arm_pose_bank(env.device).roll(1,dims=0)
        arms._update_command()
        checks={"resample_does_not_teleport_joints":bool(torch.equal(before,env.scene["robot"].data.joint_pos)),
                "target_slew_at_most_065_rad_s":bool(((arms.targets-previous).abs()<=.65*env.step_dt+1e-6).all()),
                "target_actually_changes":bool((arms.targets-previous).abs().max()>0)}
        for _ in range(8):
            obs,reward,_,_,_=env.step(torch.zeros(7,22,device=env.device))
        checks["finite_dynamic_arm_observations"]=bool(torch.isfinite(obs["actor"]).all())
        checks["current_references_in_history"]=bool(torch.allclose(obs["actor"][:,-10:],arms.offsets,atol=1e-6))
        limits=env.scene["robot"].data.soft_joint_pos_limits[:,arms.ids]
        checks["targets_inside_original_soft_limits"]=bool(((arms.targets>=limits[...,0])&(arms.targets<=limits[...,1])).all())
        report=dict(checks=checks,passed=all(checks.values()),scope="Dynamic target wiring only; no moving-arm gait acceptance")
        out=bootstrap.WEEK/"results/moving_arms_startup_check.json"
        out.parent.mkdir(parents=True,exist_ok=True)
        write_json(out,report)
        print("R27_MOVING_ARM_CHECK "+json.dumps(report),flush=True)
        if not report["passed"]:raise SystemExit(1)
    finally:env.close()

if __name__=="__main__":main()
