"""Meaningful interface, migration and toe-snag reward regression checks."""
import bootstrap
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from types import SimpleNamespace
from r27.interface import TERMS, ReferenceHistory, frame_values, advance_arm_stick, migration_columns
from r27.rewards import penalty_values
from r27.transfer import migrate_actor
from r27.env_cfg import BoundedTwist,make_env,rehearse_arm_endpoints
from r27.robustness import ranges
from r27.rewards import tracking_shortfall_values
from r27.rewards import straight_yaw_jitter_values
from r27.rewards import TurnRateWindow,StraightPathWindow
from r27.sensor_noise import RehearsalSensorNoiseCfg,RehearsalSensorNoise
from mjlab.utils.noise import ConstantNoiseCfg,UniformNoiseCfg
from r27.selection import aggregate,worst_metrics,candidate_rank,needs_audit
from r27.recovery import resume_plan
from r27.denoise import DenoiseAuxiliary
from tensordict import TensorDict

class R27Tests(unittest.TestCase):
    def test_focused_posture_adds_long_standing_and_preserves_long_forward_and_turns(self):
        torch.manual_seed(3192);n=10000
        fake=SimpleNamespace(device='cpu',target=torch.zeros(n,3),time_left=torch.full((n,),5.),override=None,
            _env=SimpleNamespace(cfg=SimpleNamespace(r27_forward_cap=.12,r27_long_straight_fraction=.3,r27_trunk_reward_profile='focused_positive_v14')))
        BoundedTwist._resample_command(fake,torch.arange(n))
        long=fake.time_left>=18;stand=long&(fake.target.abs().sum(1)==0);forward=long&(fake.target[:,0]>0)
        self.assertGreater(int(stand.sum()),800)
        self.assertAlmostEqual(float(forward.float().mean()),.3,delta=.02)
        self.assertGreater(int((fake.target[:,0]<0).sum()),1000)
        self.assertGreater(int((fake.target[:,2]>.05).sum()),500)
        self.assertGreater(int((fake.target[:,2]<-.05).sum()),500)

    def test_long_rehearsal_has_both_speed_endpoints_and_keeps_switching_commands(self):
        torch.manual_seed(3172)
        fake=SimpleNamespace(device='cpu',target=torch.zeros(10000,3),time_left=torch.full((10000,),5.),override=None,
            _env=SimpleNamespace(cfg=SimpleNamespace(r27_forward_cap=.12,r27_long_straight_fraction=.3)))
        BoundedTwist._resample_command(fake,torch.arange(10000))
        long=fake.time_left>=18
        self.assertAlmostEqual(float(long.float().mean()),.3,delta=.02)
        self.assertLessEqual(float(fake.time_left.max()),24.)
        self.assertTrue(bool(((fake.target[long,0]==.06)|(fake.target[long,0]==.12)).all()))
        self.assertTrue(bool((fake.target[long,1:]==0).all()))
        self.assertGreater(float((fake.target[:,0]<0).float().mean()),.15)
        self.assertGreater(float((fake.target[:,2].abs()>.05).float().mean()),.1)
        old=make_env(1)
        new=make_env(1,long_straight_fraction=.3)
        self.assertEqual(new.rewards['lateral_bias'].weight,3*old.rewards['lateral_bias'].weight)

    def test_arm_endpoint_rehearsal_covers_all_poses_and_never_teleports_mid_episode(self):
        torch.manual_seed(3173)
        n=1000;writes=[]
        term=SimpleNamespace(device='cpu',override=None,ids=torch.arange(10),targets=torch.zeros(n,10),
            offsets=torch.zeros(n,10),pose_index=torch.full((n,),-1),
            _env=SimpleNamespace(cfg=SimpleNamespace(r27_long_straight_fraction=.3),episode_length_buf=torch.ones(n)),
            robot=SimpleNamespace(data=SimpleNamespace(default_joint_pos=torch.zeros(n,10),
                soft_joint_pos_limits=torch.tensor([-1.,1.]).repeat(n,10,1)),
                write_joint_state_to_sim=lambda *args:writes.append(args)))
        rehearse_arm_endpoints(term,torch.arange(n));self.assertEqual(writes,[])
        term._env.episode_length_buf.zero_()
        rehearse_arm_endpoints(term,torch.arange(n))
        self.assertEqual(len(writes),1)
        chosen=term.pose_index>=0
        self.assertTrue(.4<float(chosen.float().mean())<.6)
        self.assertEqual(set(term.pose_index[chosen].tolist()),set(range(7)))
        self.assertLessEqual(float(term.targets.abs().max()),1.)
        self.assertGreater(int((term.offsets[chosen].abs().max(dim=1).values>=.65).sum()),50)

    def test_equal_pass_counts_select_lower_drift_before_tiny_yaw_or_scrape_difference(self):
        nominal=dict(walking_fraction=1.,survival_fraction=1.,transition_fraction=1.,reverse_fraction=1.,
            forward_fraction=1.,turn_fraction=1.,stop_fraction=1.,scrape_fraction=0.,stall_fraction=0.,
            reverse_worst_pose_abs_yaw_rad_s=.03,reverse_worst_trial_abs_yaw_rad_s=.04,max_lateral_drift_m=.10)
        robust={**nominal,'walking_fraction':55/56,'reverse_worst_trial_abs_yaw_rad_s':.0637,'max_lateral_drift_m':.2057}
        old=dict(checkpoint='old.pt',stage='held',nominal=nominal,robust=robust)
        better={**old,'checkpoint':'better.pt','robust':{**robust,'reverse_worst_trial_abs_yaw_rad_s':.0656,
            'scrape_fraction':.000037,'max_lateral_drift_m':.1847}}
        self.assertGreater(candidate_rank(better),candidate_rank(old))

    def test_straight_path_rotates_with_command_and_resets_on_reverse_turn_and_episode(self):
        window=StraightPathWindow(2,"cpu")
        command=torch.tensor([[.12,0.,0.],[.12,0.,0.]])
        yaw=torch.tensor([0.,torch.pi/2])
        error=torch.full((2,),.02)
        for i in range(60):
            distance=i*.002
            side=i*.001
            position=torch.tensor([[distance,side],[-side,distance]])
            cost=window.update(position,error,command,yaw,.02)
        self.assertGreater(float(cost[0]),0.)
        torch.testing.assert_close(cost[0],cost[1])
        age=window.age[1].clone()
        window.reset(torch.tensor([0]))
        self.assertEqual(float(window.age[0]),0.)
        self.assertEqual(float(window.age[1]),float(age))
        command[:,0]=-.04
        torch.testing.assert_close(window.update(position,error,command,yaw,.02),torch.zeros(2))
        command[:]=torch.tensor([0.,0.,.12])
        torch.testing.assert_close(window.update(position,error,command,yaw,.02),torch.zeros(2))
        self.assertEqual(float(window.age.sum()),0.)

    def test_straight_path_detects_drift_with_correct_heading_and_preserves_old_rewards(self):
        window=StraightPathWindow(1,"cpu")
        command=torch.tensor([[.12,0.,0.]])
        for _ in range(50):window.update(torch.zeros(1,2),torch.zeros(1),command,torch.zeros(1),.02)
        self.assertGreater(float(window.update(torch.tensor([[.2,.08]]),torch.zeros(1),command,torch.zeros(1),.02)),1.)
        old=make_env(1,reward_profile="tracking_v2",turn_tracking_scale=1.,reverse_yaw_scale=2.5)
        new=make_env(1,reward_profile="tracking_v2",turn_tracking_scale=1.,reverse_yaw_scale=2.5,straight_path_scale=1.)
        self.assertNotIn('straight_path_drift',old.rewards)
        self.assertEqual(new.rewards['straight_path_drift'].weight,-1.)
        for name in old.rewards:self.assertEqual(old.rewards[name].weight,new.rewards[name].weight)

    def test_failed_long_audit_downgrades_candidate_and_cannot_end_new_training_segment(self):
        nominal=dict(walking_fraction=1.,survival_fraction=1.,transition_fraction=1.,reverse_fraction=1.,
            forward_fraction=1.,turn_fraction=1.,stop_fraction=1.,scrape_fraction=0.,stall_fraction=0.,
            reverse_worst_pose_abs_yaw_rad_s=.03,reverse_worst_trial_abs_yaw_rad_s=.04,max_lateral_drift_m=.10)
        robust={**nominal,'reverse_worst_trial_abs_yaw_rad_s':.07,'max_lateral_drift_m':.12}
        old=dict(checkpoint='old.pt',stage='held',nominal=nominal,robust=robust)
        new=dict(checkpoint='new.pt',stage='held',nominal=nominal,robust={**robust,'reverse_worst_trial_abs_yaw_rad_s':.075})
        self.assertGreater(candidate_rank(old),candidate_rank(new))
        old['validation_audits']=[dict(robustness=1.,metrics={**robust,'walking_fraction':.946,'max_lateral_drift_m':.203})]
        audited={('old.pt','held')}
        self.assertLess(candidate_rank(old),candidate_rank(new))
        self.assertFalse(needs_audit(old,audited))
        self.assertTrue(needs_audit(new,audited))
        new['native_passed']=False
        self.assertLess(candidate_rank(new),candidate_rank(old))
        fallen={**old,'nominal':{**nominal,'survival_fraction':.5},'native_passed':True}
        self.assertGreater(candidate_rank(new),candidate_rank(fallen))

    def test_turn_window_uses_signed_rate_preserves_straight_and_stop_and_resets(self):
        window=TurnRateWindow(5,"cpu")
        command=torch.tensor([[0.,0.,.12],[0.,0.,-.12],[.06,0.,0.],[0.,0.,0.],[0.,0.,-.12]])
        actual=torch.tensor([.12,-.09,.2,.2,.12])
        self.assertEqual(float(window.update(actual,command,.02).sum()),0.)
        for _ in range(70):cost=window.update(actual,command,.02)
        self.assertEqual(float(cost[0]),0.)
        self.assertGreater(float(cost[1]),0.)
        self.assertGreater(float(cost[4]),float(cost[1]))
        torch.testing.assert_close(cost[2:4],torch.zeros(2))
        other_mean=window.mean[1].clone()
        window.reset(torch.tensor([0]))
        self.assertEqual(float(window.age[0]),0.)
        self.assertEqual(float(window.direction[0]),0.)
        self.assertEqual(float(window.mean[1]),float(other_mean))
        command[1,2]=.12
        self.assertEqual(float(window.update(actual,command,.02)[1]),0.)
        self.assertAlmostEqual(float(window.age[1]),.02,places=6)

    def test_turn_window_allows_fast_gait_sway_and_old_reward_remains_available(self):
        import math
        window=TurnRateWindow(1,"cpu")
        command=torch.tensor([[0.,0.,.12]])
        costs=[]
        for i in range(150):
            actual=torch.tensor([.12+.16*math.sin(2*math.pi*5*i*.02)])
            cost=float(window.update(actual,command,.02))
            if i>=100:costs.append(cost)
        self.assertLess(max(costs),.15)
        old=make_env(1,reward_profile="tracking_v2")
        new=make_env(1,reward_profile="tracking_v2",turn_tracking_scale=1.)
        self.assertNotIn("turn_tracking_shortfall",old.rewards)
        self.assertEqual(new.rewards['turn_tracking_shortfall'].weight,-2.)
        for name in ('velocity_cost','quality_stop_cost','straight_yaw_jitter'):
            self.assertEqual(old.rewards[name].weight,new.rewards[name].weight)

    def test_single_reverse_yaw_failure_is_not_hidden_by_pose_average(self):
        case=dict(trials=4,pass_count=3,mean_absolute_yaw_rad_s=.067,
                  trial_results=[dict(mean_absolute_yaw_rad_s=x) for x in (.063,.050,.090,.068)])
        names=("reverse","forward","turn_left","turn_right","initial_stop")
        transitions=dict(all_segment_passes=3,total_trials=4,segments=[dict(name=n,cases=[case]) for n in names])
        forward=dict(cases=[dict(trials=4,walking_fraction=1.,survival_fraction=1.,
            scheduled_swing_scrape_fraction=0.,scheduled_swing_stall_fraction=0.)])
        metrics=aggregate(forward,transitions)
        self.assertLess(metrics["reverse_worst_pose_abs_yaw_rad_s"],.08)
        self.assertEqual(metrics["reverse_worst_trial_abs_yaw_rad_s"],.090)
        good={**metrics,"reverse_worst_trial_abs_yaw_rad_s":.04}
        self.assertEqual(worst_metrics(good,[dict(metrics=metrics)])["reverse_worst_trial_abs_yaw_rad_s"],.090)

    def test_external_exit_resume_keeps_target_settings_and_rejects_stop(self):
        with TemporaryDirectory() as temp:
            run=Path(temp)/"segment";run.mkdir()
            (run/"status.json").write_text(json.dumps(dict(state="running",first_iteration=500)))
            for name in ("model_525.pt","model_550.pt","model_575.saving","model_initial.pt"):
                (run/name).write_bytes(b"checkpoint")
            args=["--run-dir",str(run),"--resume","parent.pt","--iterations","100",
                  "--reverse-yaw-scale","2.5","--denoise-from","teacher.pt"]
            plan=resume_plan(args,1)
            self.assertEqual(plan["remaining_updates"],49)
            self.assertEqual(plan["target_iteration"],599)
            self.assertTrue(plan["checkpoint"].endswith("model_550.pt"))
            self.assertEqual(plan["arguments"][-4:],args[-4:])
            self.assertFalse(plan["completed"])
            self.assertIsNone(resume_plan(args,1,campaign_stopped=True))
            (run/"STOP").touch()
            self.assertIsNone(resume_plan(args,1))

    def test_initial_segment_recovery_restores_optimizer_and_never_retries_failed_ppo(self):
        with TemporaryDirectory() as temp:
            run=Path(temp)/"segment";run.mkdir()
            status=run/"status.json"
            status.write_text(json.dumps(dict(state="running",first_iteration=0)))
            (run/"model_25.pt").write_bytes(b"checkpoint")
            args=["--run-dir",str(run),"--init-from","parent.pt","--iterations","100"]
            plan=resume_plan(args,1)
            self.assertEqual(plan["remaining_updates"],74)
            self.assertIn("--resume",plan["arguments"])
            self.assertNotIn("--init-from",plan["arguments"])
            status.write_text(json.dumps(dict(state="failed",first_iteration=0)))
            self.assertIsNone(resume_plan(args,1))

    def test_reverse_yaw_weight_does_not_penalize_commanded_turn_or_change_forward(self):
        command=torch.tensor([[.04,0.,0.],[-.04,0.,0.],[0.,0.,.12],[0.,0.,0.]])
        omega=torch.full((4,),.10)
        old=straight_yaw_jitter_values(omega,command,1.)
        new=straight_yaw_jitter_values(omega,command,2.)
        self.assertEqual(float(new[0]),float(old[0]))
        self.assertEqual(float(new[1]),2*float(old[1]))
        torch.testing.assert_close(new[2:],torch.zeros(2))
    def test_denoise_auxiliary_freezes_teacher_and_ignores_arm_outputs(self):
        class ConstantActor(torch.nn.Module):
            def __init__(self,values):
                super().__init__();self.values=torch.nn.Parameter(values)
            def forward(self,obs):return self.values.expand(obs.batch_size[0],-1)
        student=ConstantActor(torch.cat([torch.full((10,),100.),torch.zeros(12)]))
        teacher=ConstantActor(torch.zeros(22))
        aux=DenoiseAuxiliary(teacher,torch.arange(10,22),.2)
        obs=TensorDict({'actor':torch.zeros(2,445),'teacher':torch.zeros(2,445)},batch_size=[2])
        batch=SimpleNamespace(observations=obs)
        self.assertEqual(float(aux.compute_loss(student,batch,2)),0.)
        with torch.no_grad():student.values[10]=.1
        loss=aux.compute_loss(student,batch,2)
        loss.backward()
        self.assertGreater(float(student.values.grad[10]),0.)
        self.assertTrue(bool((student.values.grad[:10]==0).all()))
        self.assertIsNone(teacher.values.grad)
        self.assertFalse(teacher.values.requires_grad)
        self.assertEqual(obs.batch_size[0],2)
    def test_recovery_bias_is_bounded_and_nominal_rows_remain_clean(self):
        cfg=RehearsalSensorNoiseCfg(noise_cfg=ConstantNoiseCfg(bias=0.),
            bias_noise_cfg=UniformNoiseCfg(n_min=-.01,n_max=.01,operation="abs"),nominal_fraction=.25)
        model=RehearsalSensorNoise(cfg,40,"cpu")
        x=torch.ones(40,3)
        for _ in range(200):
            model.reset()
            y=model(x)
            torch.testing.assert_close(y[:10],x[:10],rtol=0,atol=0)
            self.assertLessEqual(float((y[10:]-x[10:]).abs().max()),.010001)
        self.assertTrue(bool((y[10:]!=x[10:]).any()))

    def test_tracking_floor_handles_forward_reverse_and_stop(self):
        command=torch.tensor([.06,-.04,.06,-.04,0.])
        actual=torch.tensor([.04,-.02,.06,-.04,0.])
        cost=tracking_shortfall_values(actual,command)
        self.assertGreater(float(cost[0]),0.)
        self.assertGreater(float(cost[1]),0.)
        torch.testing.assert_close(cost[2:],torch.zeros(3))

    def test_failed_robust_audit_controls_next_training_decision(self):
        good=dict(walking_fraction=1.,reverse_fraction=1.,transition_fraction=1.,scrape_fraction=0.,stall_fraction=0.,score=6.)
        bad={**good,"reverse_fraction":.1,"transition_fraction":0.}
        worst=worst_metrics(good,[dict(metrics=bad)])
        self.assertEqual(worst["reverse_fraction"],.1)
        self.assertEqual(worst["transition_fraction"],0.)
    def test_all_direction_command_sampling_and_explicit_noise_ranges(self):
        torch.manual_seed(2747)
        fake=SimpleNamespace(device="cpu",target=torch.zeros(10000,3),
            _env=SimpleNamespace(cfg=SimpleNamespace(r27_forward_cap=.12)))
        BoundedTwist._resample_command(fake,torch.arange(10000))
        self.assertGreater(float((fake.target[:,0]<0).float().mean()),.22)
        self.assertGreater(int((fake.target[:,2]>.05).sum()),1000)
        self.assertGreater(int((fake.target[:,2]<-.05).sum()),1000)
        self.assertLessEqual(float(fake.target[:,0].max()),.120001)
        r=ranges(.5)
        self.assertEqual(r["mass_inertia_density_scale"],[.95,1.05])
        self.assertEqual(r["sensor_delay_steps"],[0,1])
        cfg=make_env(1,robustness=.5)
        self.assertIsNotNone(cfg.observations["actor"].terms["gyro"].noise)
        self.assertIsNone(cfg.observations["critic"].terms["arm_reference"].noise)
        self.assertEqual(cfg.observations["actor"].terms["command"].delay_max_lag,0)
        self.assertIn("r27_servo_gains",cfg.events)
    def test_term_major_history_and_episode_reset(self):
        history = ReferenceHistory()
        for t in range(7):
            values = {k:np.arange(v, dtype=np.float32) + t*100 + i*1000 for i,(k,v) in enumerate(TERMS.items())}
            obs = history.push(values)
        self.assertEqual(obs.shape, (445,))
        offset = 0
        for k, size in TERMS.items():
            term = obs[offset:offset+size*5].reshape(5, size)
            np.testing.assert_array_equal(term[-1], values[k])
            np.testing.assert_array_equal(term[0], values[k]-400)
            offset += 5*size
        obs = history.push(values, reset=True)
        np.testing.assert_array_equal(obs[:15].reshape(5,3), np.repeat(values["gyro"][None],5,axis=0))
        values["gyro"][0] = np.nan
        with self.assertRaises(ValueError):
            history.push(values)

    def test_numpy_torch_shared_scaling(self):
        arrays = [np.linspace(-1,1,n,dtype=np.float32) for n in TERMS.values()]
        a = frame_values(*arrays)
        b = frame_values(*(torch.tensor(v) for v in arrays))
        for k in TERMS:
            np.testing.assert_array_equal(a[k], b[k].numpy())

    def test_toe_scraping_stall_not_rewarded_as_support(self):
        toe = torch.tensor([[0.,0.], [.03,.03], [0.,0.]])
        mask = torch.tensor([[True,False],[True,False],[False,False]])
        force = torch.zeros(3,2,3)
        force[0,0] = torch.tensor([.2,0.,.1])
        force[2,0] = force[0,0]
        c,s,stall = penalty_values(toe,toe,torch.full_like(toe,.02),mask,force,
            torch.zeros_like(toe),torch.ones(3),torch.zeros(3,dtype=torch.bool))
        self.assertGreater(float(c[0]), float(c[1]))
        self.assertGreater(float(s[0]),0.)
        self.assertTrue(stall[0,0])
        self.assertFalse(stall[1].any())
        self.assertEqual(float(c[2]+s[2]),0.)
        self.assertFalse(stall[2].any())

    def test_reverse_uses_heel_clearance_and_stopped_gate(self):
        toe,heel = torch.tensor([[.03,.03]]),torch.zeros(1,2)
        args=(toe,heel,torch.full((1,2),.02),torch.ones(1,2,dtype=torch.bool),
              torch.zeros(1,2,3),torch.ones(1,2),torch.ones(1))
        self.assertGreater(float(penalty_values(*args,torch.tensor([True]))[0]),
                           float(penalty_values(*args,torch.tensor([False]))[0]))
        stopped = list(args); stopped[-1] = torch.zeros(1)
        c,s,stall = penalty_values(*stopped,torch.tensor([True]))
        self.assertEqual(float(c+s),0.)
        self.assertFalse(stall.any())

    def test_stick_neutral_disconnect_home_and_direction(self):
        q = np.zeros(10,dtype=np.float32)
        q = advance_arm_stick(q,1.,-1.,.02)
        self.assertGreater(q[0],0); self.assertEqual(q[5],-q[0]); self.assertGreater(q[1],0)
        np.testing.assert_array_equal(q,advance_arm_stick(q,0,0,.02))
        np.testing.assert_array_equal(q,advance_arm_stick(q,1,1,.02,enabled=False))
        np.testing.assert_array_equal(np.zeros(10),advance_arm_stick(q,0,0,.02,home=True))

    def test_migration_removes_exact_channels_and_maps_normalizer(self):
        old = [f"joint{i}" for i in range(27)]
        retained = old[::2] + old[1::2][:8]
        indices = migration_columns(old,retained)
        self.assertEqual(len(indices),445)
        self.assertTrue(set(range(445,460)).isdisjoint(indices))
        self.assertEqual(indices[-50:],list(range(460,510)))
        src={"mlp.0.weight":torch.arange(510.)[None],
             **{f"obs_normalizer.{k}":torch.arange(510.)[None] for k in ("_mean","_std","_var")}}
        new = migrate_actor(src,indices)
        torch.testing.assert_close(new["mlp.0.weight"],src["mlp.0.weight"][:,indices])
        torch.testing.assert_close(new["obs_normalizer._mean"],src["obs_normalizer._mean"][:,indices])

if __name__ == "__main__":
    unittest.main()
