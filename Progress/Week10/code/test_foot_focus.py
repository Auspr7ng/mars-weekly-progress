"""Exercise focused physical rehearsal, short margin events and strict selection."""
import bootstrap
import unittest
from types import SimpleNamespace
import torch
from r27.foot_focus import FootFocusCycle,moving_focus_requests
from r27.env_cfg import rehearse_arm_endpoints,make_env,MovingArms
from week7_locomotion.mdp import arm_pose_bank
from r27.foot_safety import GapGuardWindow,InwardMeanWindow,CONTRACT
from r27.selection import candidate_rank


class FootFocusTests(unittest.TestCase):
    def test_startup_inward_reward_acts_before_the_acceptance_window_without_early_turn_penalty(self):
        angles=torch.full((2,2),3.5);commands=torch.tensor([[0.,0.,0.],[0.,0.,-.12]])
        old=InwardMeanWindow(2,'cpu');new=InwardMeanWindow(2,'cpu')
        for _ in range(25):
            baseline=old.update(angles,commands,.02)
            focused=new.update(angles,commands,.02,stop_warmup_s=.35,stop_scale=3.)
        self.assertEqual(baseline.tolist(),[0.,0.])
        self.assertGreater(float(focused[0]),0.);self.assertEqual(float(focused[1]),0.)
        self.assertEqual(CONTRACT['maximum_mean_inward_deg'],3.)

    def test_posture_rehearsal_covers_seven_poses_and_startup_stop_without_touching_other_rows(self):
        torch.manual_seed(1457);n=10000;ids=torch.arange(n)
        cycle=FootFocusCycle(n,'cpu');target=torch.tensor([.12,0.,0.]).repeat(n,1);holds=torch.full((n,),20.)
        cycle.resample(ids,torch.ones(n,dtype=torch.bool),target,holds,.3,.12,posture_focus=True)
        self.assertEqual(set(cycle.pose[cycle.mask].tolist()),set(range(7)))
        self.assertAlmostEqual(float((cycle.pose[cycle.mask]==4).float().mean()),.2,delta=.025)
        starting_stop=cycle.mask&(cycle.stage%2==1)
        self.assertGreater(int(starting_stop.sum()),1000)
        self.assertTrue(bool(((holds[starting_stop]>=4)&(holds[starting_stop]<6)).all()))
        self.assertTrue(bool((target[starting_stop]==0).all()))
        torch.testing.assert_close(target[~cycle.mask],torch.tensor([.12,0.,0.]).repeat(int((~cycle.mask).sum()),1))
        poses=cycle.pose.clone();cycle.resample(ids,torch.zeros(n,dtype=torch.bool),target,holds,.3,.12,posture_focus=True)
        torch.testing.assert_close(cycle.pose,poses)
        # Resetting only a subset must preserve all other cohort/pose state.
        saved=cycle.pose[1:].clone();cycle.resample(ids[:1],torch.ones(1,dtype=torch.bool),target,holds,.3,.12,posture_focus=True)
        torch.testing.assert_close(cycle.pose[1:],saved)

    def test_moving_home_return_coincides_with_right_turn_and_keeps_slew_limit(self):
        cycle=FootFocusCycle(3,'cpu');cycle.mask[:2]=True;cycle.stage[:]=torch.tensor([4,3,4])
        request=torch.full((3,10),.2);saved=request.clone();bank=arm_pose_bank()
        targeted=moving_focus_requests(request,cycle,bank)
        torch.testing.assert_close(targeted[0],bank[0]);torch.testing.assert_close(targeted[1],bank[1])
        torch.testing.assert_close(targeted[2],request[2]);torch.testing.assert_close(request,saved)
        fake=SimpleNamespace(device='cpu',ids=torch.arange(10),request=request,targets=bank[1].repeat(3,1),offsets=torch.zeros(3,10),
            robot=SimpleNamespace(data=SimpleNamespace(default_joint_pos=torch.zeros(3,10),soft_joint_pos_limits=torch.tensor([-1.,1.]).repeat(3,10,1))),
            _env=SimpleNamespace(cfg=SimpleNamespace(r27_stage='moving',r27_moving_foot_focus=True),step_dt=.02,
                command_manager=SimpleNamespace(get_term=lambda _:SimpleNamespace(foot_focus=cycle))))
        before=fake.targets.clone();MovingArms._update_command(fake)
        self.assertLessEqual(float((fake.targets-before).abs().max()),.65*.02+1e-7)
        for _ in range(80):MovingArms._update_command(fake)
        torch.testing.assert_close(fake.targets[0],torch.zeros(10))
        torch.testing.assert_close(fake.targets[1],bank[1])
        with self.assertRaises(ValueError):make_env(1,moving_foot_focus=True)

    def test_rehearsal_retains_other_commands_and_cycles_without_resampling_arms(self):
        torch.manual_seed(1451);n=10000;ids=torch.arange(n)
        cycle=FootFocusCycle(n,'cpu');target=torch.tensor([.12,0.,0.]).repeat(n,1)
        holds=torch.full((n,),20.)
        cycle.resample(ids,torch.ones(n,dtype=torch.bool),target,holds,.3,.12)
        self.assertAlmostEqual(float(cycle.mask.float().mean()),.3,delta=.02)
        self.assertAlmostEqual(float((cycle.pose[cycle.mask]==0).float().mean()),.6,delta=.025)
        torch.testing.assert_close(target[~cycle.mask],torch.tensor([.12,0.,0.]).repeat(int((~cycle.mask).sum()),1))
        self.assertTrue(bool((holds[~cycle.mask]==20).all()))
        pose=cycle.pose.clone();mask=cycle.mask.clone();seen=[]
        for _ in range(10):
            cycle.resample(ids,torch.zeros(n,dtype=torch.bool),target,holds,.3,.12)
            seen.append(target[cycle.mask].clone())
        torch.testing.assert_close(pose,cycle.pose);torch.testing.assert_close(mask,cycle.mask)
        commands=torch.cat(seen)
        self.assertTrue(bool((commands[:,2]<0).any()&(commands[:,2]>0).any()&(commands[:,0]<0).any()&(commands[:,0]>0).any()))
        self.assertTrue(bool((commands.abs().sum(1)==0).any()))
        self.assertTrue(bool((cycle.visits>0).all()))
        unchanged=cycle.pose[1:].clone()
        cycle.resample(ids[:1],torch.ones(1,dtype=torch.bool),target,holds,.3,.12)
        torch.testing.assert_close(cycle.pose[1:],unchanged)

    def test_focused_arm_targets_are_physical_home_only_at_episode_reset(self):
        n=64;writes=[];cycle=FootFocusCycle(n,'cpu');cycle.mask[:]=True
        fake=SimpleNamespace(device='cpu',override=None,ids=torch.arange(10),targets=torch.ones(n,10),
            offsets=torch.ones(n,10),pose_index=torch.full((n,),-1),
            _env=SimpleNamespace(cfg=SimpleNamespace(r27_long_straight_fraction=.3,r27_foot_focus_fraction=.3),
                episode_length_buf=torch.zeros(n),command_manager=SimpleNamespace(get_term=lambda _:SimpleNamespace(foot_focus=cycle))),
            robot=SimpleNamespace(data=SimpleNamespace(default_joint_pos=torch.zeros(n,10),soft_joint_pos_limits=torch.tensor([-1.,1.]).repeat(n,10,1)),
                write_joint_state_to_sim=lambda *args:writes.append(args)))
        rehearse_arm_endpoints(fake,torch.arange(n))
        self.assertEqual(len(writes),1);self.assertTrue(bool((fake.targets==0).all()))
        fake._env.episode_length_buf[:]=1
        rehearse_arm_endpoints(fake,torch.arange(n));self.assertEqual(len(writes),1)
        self.assertNotIn('foot_gap_guard',make_env(1).rewards)
        self.assertIn('foot_gap_guard',make_env(1,foot_mean_scale=1,foot_gap_scale=1,foot_focus_fraction=.3).rewards)

    def test_brief_gap_shortfall_persists_and_resets_without_changing_acceptance(self):
        window=GapGuardWindow(2,'cpu')
        event=window.update(torch.tensor([.019,.030]),.02).clone()
        recovered=window.update(torch.tensor([.030,.030]),.02)
        self.assertGreater(float(recovered[0]),1.)
        self.assertLess(float(recovered[0]),float(event[0]));self.assertEqual(float(recovered[1]),0.)
        window.reset(torch.tensor([0]));self.assertEqual(float(window.cost.sum()),0.)
        angles=torch.tensor([[1.,2.],[1.,2.]]);commands=torch.tensor([[0.,0.,-.12],[0.,0.,-.12]])
        mean=InwardMeanWindow(2,'cpu')
        for _ in range(70):cost=mean.update(angles,commands,.02,3.,torch.tensor([[.75],[1.5]]))
        self.assertGreater(float(cost[0]),float(cost[1]));self.assertEqual(CONTRACT['minimum_gap_m'],.020)

    def test_worse_gap_and_angle_cannot_win_on_number_of_borderline_passes(self):
        base=dict(walking_fraction=1.,survival_fraction=1.,transition_fraction=1.,reverse_fraction=1.,forward_fraction=1.,
            turn_fraction=1.,stop_fraction=1.,scrape_fraction=0.,stall_fraction=0.,reverse_worst_pose_abs_yaw_rad_s=.04,
            reverse_worst_trial_abs_yaw_rad_s=.07,max_lateral_drift_m=.12,foot_safety_required=True,
            foot_maximum_inward_deg=5.,foot_contact_steps=0,foot_crossing_steps=0)
        old={**base,'foot_safety_fraction':26/28,'foot_minimum_gap_m':.0193,'foot_worst_mean_inward_deg':3.86}
        improved={**base,'foot_safety_fraction':24/28,'foot_minimum_gap_m':.0203,'foot_worst_mean_inward_deg':3.60}
        self.assertGreater(candidate_rank(dict(nominal=improved,robust=improved)),candidate_rank(dict(nominal=old,robust=old)))


if __name__=='__main__':unittest.main()
