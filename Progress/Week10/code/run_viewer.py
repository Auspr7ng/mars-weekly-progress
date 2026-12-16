"""Week5/6-style R27 Viser with native MuJoCo, Xbox and browser controls."""
import bootstrap
bootstrap.configure_warp()
import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import socket
import sys
import webbrowser
import numpy as np

# Reuse the established input reader and tactile display, with R27 observations.
WEEK6=bootstrap.WEEK.parent/"Week6"
sys.path.extend([str(WEEK6/"code"),str(WEEK6/".deps"),str(bootstrap.WEEK.parent/"Week5/.deps")])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--port",type=int,default=8090)
    p.add_argument("--duration",type=float,default=0.)
    p.add_argument("--no-browser",action="store_true")
    p.add_argument("--launch-id",help="Local readiness correlation for the launcher")
    args=p.parse_args()
    if not 1024<=args.port<=65535 or args.duration<0:p.error("Invalid port/duration")
    checkpoint=args.checkpoint
    if checkpoint is None:
        from r27.artifacts import selected_checkpoint
        checkpoint=selected_checkpoint(bootstrap.WEEK)
        if checkpoint is None:
            print("R27 is still training. No policy has passed all required simulation checks yet. Open Training Monitor for progress.",flush=True)
            return
    spec=json.loads((checkpoint.parent/"run.json").read_text())
    from r27.interface import TASK_VERSION
    if spec["task_version"]!=TASK_VERSION:raise ValueError("Expected a 445-input R27 checkpoint")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1",args.port))==0:raise RuntimeError(f"Port {args.port} is already in use")
    from controller import Controller
    import native_input
    native_input.WEEK=bootstrap.WEEK
    from week4_mapping import map_left_stick
    from r27.interface import advance_arm_stick
    import upper_body
    from week7_locomotion.curriculum import ARM_NAMES

    class SharedUpperBody(upper_body.UpperBody):
        def apply(self,targets,names,state,dt):
            offsets=np.array([self.positions[n]-self.home[n] for n in ARM_NAMES],dtype=np.float32)
            updated=advance_arm_stick(offsets,state.get("rx",0),state.get("ry",0),dt,
                enabled=state.get("upper_enabled",False),home=state.get("home",False) or self.returning)
            super().apply(targets,names,state,dt)
            for n,value in zip(ARM_NAMES,updated):
                lo,hi=self.bounds[n]
                self.positions[n]=float(np.clip(self.home[n]+value,lo,hi))
                targets[names.index(n)]=self.positions[n]
            self.lift,self.spread=float(updated[0]),float(updated[1])
    upper_body.UpperBody=SharedUpperBody
    # Keep both input paths inside the low-speed command envelope we validate.
    limits=dict(forward_limit=min(.12,spec['forward_cap_m_s']),backward_limit=.04,yaw_limit=.12)
    control=Controller(limits=limits,
                       require_lb=False,mapper=map_left_stick)
    reader=native_input.NativeInput(control)
    env=ui=None
    try:
        reader.start()
        import mujoco,torch
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import MjlabOnPolicyRunner,RslRlVecEnvWrapper
        from r27.env_cfg import make_env,agent_cfg
        from week3_tactile.flexitac import FourFingerFlexiTac
        from week3_tactile.feet_tactile import FootTactileEngine
        from viewer import Viewer
        from simulation_player import run_native_web
        torch.set_num_threads(2)
        cfg=make_env(1,play=True,forward_cap=spec["forward_cap_m_s"])
        cfg.rewards={}
        cfg.auto_reset=False
        cfg.episode_length_s=3600.
        env=ManagerBasedRlEnv(cfg,device="cuda:0")
        wrapper=RslRlVecEnvWrapper(env,clip_actions=1.)
        runner=MjlabOnPolicyRunner(wrapper,asdict(agent_cfg()),log_dir=None,device="cuda:0")
        runner.load(str(checkpoint), load_cfg={"actor": True, "critic": True})
        env.command_manager.get_term("twist").override=[0.,0.,0.]
        env.command_manager.get_term("arms").override=[0.]*10
        env.reset(seed=2747)
        model=env.sim.mj_model
        data=mujoco.MjData(model)
        data.qpos[:]=env.sim.data.qpos[0].cpu().numpy()
        data.qvel[:]=env.sim.data.qvel[0].cpu().numpy()
        mujoco.mj_forward(model,data)
        hands=FourFingerFlexiTac(model,prefix="robot/")
        feet=FootTactileEngine(model,prefix="robot/")
        home=json.loads((checkpoint.parent/"dynamics/arm_home.json").read_text())["joint_pos"]
        upper=upper_body.ArmTeleop(model,data,home)
        ui=Viewer(model,data,control,reader,args.port,upper)
        # Browser controls also work when an Xbox controller is not connected.
        mode=ui.server.gui.add_dropdown("Control source",options=("Xbox","Browser panel"),initial_value="Xbox")
        vx=ui.server.gui.add_slider("Forward / reverse (m/s)",min=-limits['backward_limit'],max=limits['forward_limit'],step=.005,initial_value=0.)
        wz=ui.server.gui.add_slider("Turn (rad/s)",min=-limits['yaw_limit'],max=limits['yaw_limit'],step=.01,initial_value=0.)
        pose=ui.server.gui.add_dropdown("Held arm pose",options=("Home","Lift","Spread","Lift and spread","Full lift","Full spread","Asymmetric"),initial_value="Home")
        from week7_locomotion.mdp import arm_pose_bank
        poses=arm_pose_bank().numpy()
        original_command=ui.arrow.command
        original_apply=upper.apply
        def command(data):
            ui.arrow.performance["control_source"]=mode.value
            if mode.value=="Xbox":return original_command(data)
            ui.arrow.performance["gamepad"]=control.sample()
            ui.arrow.performance["input_backend"]="browser_panel"
            requested=np.array([vx.value,0.,wz.value]) if ui.server.get_clients() else np.zeros(3)
            ui.arrow.last_command=requested
            return requested.tolist()
        ui.arrow.command=command
        def apply_targets(targets,names,state,dt):
            if mode.value=="Xbox":return original_apply(targets,names,state,dt)
            wanted=poses[list(pose.options).index(pose.value)]
            for name,offset in zip(ARM_NAMES,wanted):
                i=names.index(name)
                previous=upper.upper.positions[name]
                lo,hi=upper.upper.bounds[name]
                value=np.clip(home[name]+float(offset),lo,hi)
                value=previous+np.clip(value-previous,-.65*dt,.65*dt)
                upper.upper.positions[name]=float(value)
                targets[i]=value
            upper.upper.lift=float(wanted[0]);upper.upper.spread=float(wanted[1])
            upper.active=True
        upper.apply=apply_targets
        @ui.server.gui.add_button("Center browser commands").on_click
        def center(_):vx.value=0.;wz.value=0.
        ui.center_browser=lambda: center(None)
        original_stop=ui.arrow.stop
        def stop():
            center(None)
            original_stop()
        ui.arrow.stop=stop
        ui.server.gui.add_markdown(f"Simulation · forward ≤{limits['forward_limit']:.2f}m/s · reverse ≤{limits['backward_limit']:.2f}m/s · turn ≤{limits['yaw_limit']:.2f}rad/s")
        url=f"http://127.0.0.1:{args.port}/"
        (bootstrap.WEEK/"results").mkdir(exist_ok=True)
        from atomic_io import write_json
        write_json(bootstrap.WEEK/"results/server_info.json",dict(pid=os.getpid(),url=url,
            checkpoint=str(checkpoint.resolve()),task_version=TASK_VERSION,physics_backend="native_mujoco",
            actor_device="cpu",simulation_only=True,launch_id=args.launch_id,command_limits=limits))
        print("R27_VISER_READY "+url,flush=True)
        if not args.no_browser:webbrowser.open(url)
        run_native_web(model,data,env,runner.get_inference_policy(device="cpu"),ui,hands,feet,
                       checkpoint.name,args.duration,upper)
    finally:
        if ui is not None:ui.close()
        if env is not None:env.close()
        reader.close()

if __name__=="__main__":main()
