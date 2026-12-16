"""Foot geometry, substep contact and non-diluted acceptance regressions."""
import bootstrap
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from r27.foot_safety import Monitor,gate,CONTRACT,InwardMeanWindow,gap_cost
from r27.recovery import reduced_learning_rate
from sunday_locomotion.clearance_mdp import box_separation
from r27.selection import aggregate,passes,candidate_rank

class FootSafetyTests(unittest.TestCase):
    def test_mean_angle_cost_focuses_turns_and_resets_each_motion_transition(self):
        window=InwardMeanWindow(4,'cpu')
        angles=torch.tensor([[1.,5.],[1.,5.],[1.,5.],[1.,1.]])
        commands=torch.tensor([[.06,0.,0.],[0.,0.,-.12],[0.,0.,0.],[0.,0.,.12]])
        self.assertEqual(float(window.update(angles,commands,.02,2.).sum()),0.)
        for _ in range(70):cost=window.update(angles,commands,.02,2.)
        self.assertAlmostEqual(float(cost[1]),2*float(cost[0]),places=5)
        self.assertAlmostEqual(float(cost[2]),1.5*float(cost[0]),places=5)
        self.assertEqual(float(cost[3]),0.)
        window.reset(torch.tensor([0]));self.assertEqual(float(window.age[0]),0.)
        self.assertGreater(float(window.age[1]),1.2)
        commands[1]=torch.tensor([0.,0.,0.])
        self.assertEqual(float(window.update(angles,commands,.02,2.)[1]),0.)

    def test_startup_margin_is_training_only_and_low_learning_rate_never_increases(self):
        fake=SimpleNamespace(cfg=SimpleNamespace(r27_foot_mean_scale=1.),episode_length_buf=torch.tensor([20,80]),step_dt=.02)
        with patch('r27.foot_safety.gap',return_value=torch.tensor([.025,.025])):cost=gap_cost(fake)
        self.assertGreater(float(cost[0]),float(cost[1]))
        self.assertEqual(CONTRACT['minimum_gap_m'],.020)
        self.assertAlmostEqual(reduced_learning_rate(8e-6,True),5.6e-6)
        self.assertLessEqual(reduced_learning_rate(2e-6,True),2e-6)

    def test_oriented_box_edges_not_center_distance_define_margin(self):
        rot=torch.eye(3);half=torch.tensor([.09,.05,.005])
        gap=box_separation(torch.tensor([0.,.08,0.]),rot,half,torch.tensor([0.,-.08,0.]),rot,half)
        self.assertAlmostEqual(float(gap),.06,places=6)
        turned=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        closer=box_separation(torch.tensor([0.,.08,0.]),turned,half,torch.tensor([0.,-.08,0.]),rot,half)
        self.assertLess(float(closer),float(gap))

    def test_one_bad_foot_or_one_collision_cannot_be_averaged_away(self):
        gap=torch.tensor([.03,.019,.03,.03,.03])
        mean=torch.tensor([[1.,2.],[1.,2.],[1.,3.1],[1.,2.],[1.,2.]])
        peak=torch.tensor([6.,6.,6.,8.1,6.])
        contacts=torch.tensor([0,0,0,0,1])
        self.assertEqual(gate(gap,mean,peak,contacts,torch.zeros(5),torch.ones(5)).tolist(),[True,False,False,False,False])

    def test_contact_during_earlier_physics_substep_is_retained(self):
        half=torch.tensor([.09,.05,.005]);contact=SimpleNamespace(found=torch.zeros(1,1),force_history=torch.zeros(1,1,10,3),dist_history=torch.zeros(1,1,10))
        contact.force_history[0,0,6,2]=.2
        env=SimpleNamespace(num_envs=1,device='cpu',_r27_foot_boxes=(0,1,half,half),
            sim=SimpleNamespace(data=SimpleNamespace(geom_xpos=torch.tensor([[[0.,.1,0.],[0.,-.1,0.]]]),geom_xmat=torch.eye(3).repeat(1,2,1,1))),
            scene={'robot':SimpleNamespace(data=SimpleNamespace(root_link_quat_w=torch.tensor([[1.,0.,0.,0.]]))),'r27_foot_pair':SimpleNamespace(data=contact)})
        monitor=Monitor(1,'cpu')
        with patch('r27.foot_safety.foot_heading_error',return_value=torch.zeros(1,2)):
            monitor.observe(env,torch.tensor([True]),True)
        self.assertEqual(int(monitor.contacts[0]),1)
        self.assertFalse(bool(monitor.passed[0]))

    def test_new_foot_gates_do_not_hide_working_motion_and_drive_selection(self):
        safe=dict(contract=CONTRACT['version'],trials=4,pass_count=4,minimum_gap_m=.03,worst_trial_mean_inward_deg=2.,maximum_inward_deg=6.,contact_steps=0,crossing_steps=0)
        case=dict(trials=4,walking_fraction=1.,survival_fraction=1.,scheduled_swing_scrape_fraction=0.,scheduled_swing_stall_fraction=0.,foot_safety=safe)
        forward=dict(cases=[case],foot_safety_required=True,foot_safety_contract=CONTRACT)
        c=dict(trials=4,pass_count=4,motion_pass_count=4,mean_absolute_yaw_rad_s=.04,foot_safety=safe)
        transitions=dict(total_trials=4,all_segment_passes=4,motion_all_segment_passes=4,foot_safety_all_segment_passes=4,
            foot_safety_required=True,foot_safety_contract=CONTRACT,segments=[dict(name=n,cases=[c]) for n in ('reverse','forward','turn_left','turn_right','initial_stop')])
        good=aggregate(forward,transitions);self.assertTrue(passes(good))
        bad={**good,'foot_safety_fraction':0.,'foot_minimum_gap_m':.013,'foot_worst_mean_inward_deg':5.1,'foot_maximum_inward_deg':11.6}
        self.assertFalse(passes(bad));self.assertEqual(bad['transition_fraction'],1.)
        better={**bad,'foot_worst_mean_inward_deg':4.1,'foot_minimum_gap_m':.019}
        self.assertGreater(candidate_rank(dict(nominal=better,robust=better)),candidate_rank(dict(nominal=bad,robust=bad)))

if __name__=='__main__':unittest.main()
