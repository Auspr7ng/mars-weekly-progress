"""Signed torso pitch, anti-compensation gates and standing proof coverage."""
import bootstrap
import unittest,math,copy
from types import SimpleNamespace
import torch
from r27.posture import pitch_from_rotation,costs,qualities,focus_factor,FocusedQuality,Monitor,CONTRACT
from r27.env_cfg import make_env
from r27.selection import aggregate,passes,candidate_rank,training_parent_allowed
from r27.foot_safety import CONTRACT as FOOT_CONTRACT


class PostureTests(unittest.TestCase):
    def test_focused_posture_prioritizes_right_turns_without_changing_targets_or_gates(self):
        commands=torch.tensor([[0.,0.,-.12],[0.,0.,.12],[0.,0.,0.],[.12,0.,0.],[-.04,0.,0.],[.06,0.,-.12]])
        self.assertEqual(focus_factor(commands).tolist(),[4.,2.,1.5,1.,1.,1.])
        self.assertEqual(focus_factor(commands,torch.zeros(6)).tolist(),[1.,1.,1.5,1.,1.,1.])
        self.assertEqual(focus_factor(commands,commands[:,2]).tolist(),[4.,2.,1.5,1.,1.,1.])
        self.assertEqual(focus_factor(commands,-commands[:,2]).tolist(),[1.,1.,1.5,1.,1.,1.])
        cfg=make_env(1,trunk_upright_scale=1.6,trunk_reward_profile='focused_positive_v14')
        self.assertEqual(cfg.rewards['torso_focused_quality'].func.__name__,'FocusedQuality')
        term=FocusedQuality(cfg=None,env=SimpleNamespace(num_envs=2,device='cpu'))
        term.yaw[:]=1.;term.direction[:]=-1.;term.reset(torch.tensor([0]))
        self.assertEqual(term.yaw.tolist(),[0.,1.]);self.assertEqual(term.direction.tolist(),[0.,-1.])
        self.assertEqual(CONTRACT['maximum_mean_rearward_deg'],2.)
        self.assertEqual(cfg.sunday_h0,make_env(1).sunday_h0)

    def test_positive_profile_rewards_upright_without_negative_per_step_posture_return(self):
        pitch=torch.tensor([-30.,-14.,-6.,-2.,0.,2.,6.,14.,30.])
        center,rear=qualities(pitch);total=8.*center+2.*rear
        self.assertTrue(bool((total>0).all()&(total<=10).all()))
        self.assertEqual(int(total.argmax()),4)
        self.assertGreater(float(total[2]),float(total[1]));self.assertGreater(float(total[3]),float(total[2]))
        self.assertGreater(float(total[5]),float(total[3]))
        cfg=make_env(1,trunk_upright_scale=1.25,trunk_reward_profile='bounded_positive_v13')
        self.assertNotIn('torso_pitch_center',cfg.rewards)
        self.assertEqual(cfg.rewards['torso_pitch_quality'].weight,10.)
        self.assertEqual(cfg.rewards['torso_rearward_quality'].weight,2.5)

    def test_pitch_sign_is_invariant_to_heading_and_rearward_penalty_has_no_flat_tail(self):
        for degrees in (-14.,-8.,0.,8.):
            a=math.radians(degrees);y=.83;r=.07
            ry=torch.tensor([[math.cos(a),0.,math.sin(a)],[0.,1.,0.],[-math.sin(a),0.,math.cos(a)]])
            rz=torch.tensor([[math.cos(y),-math.sin(y),0.],[math.sin(y),math.cos(y),0.],[0.,0.,1.]])
            rx=torch.tensor([[1.,0.,0.],[0.,math.cos(r),-math.sin(r)],[0.,math.sin(r),math.cos(r)]])
            self.assertAlmostEqual(float(pitch_from_rotation(rz@ry@rx)),degrees,places=4)
        center,rear=costs(torch.tensor([-14.,-10.,-4.,0.,4.]))
        self.assertGreater(float(rear[0]),float(rear[1]));self.assertGreater(float(rear[1]),float(rear[2]))
        self.assertEqual(float(rear[-1]),0.);self.assertEqual(float(center[3]),0.)

    def test_one_bad_rearward_peak_or_nonfinite_sample_cannot_be_averaged_away(self):
        m=Monitor(3,'cpu')
        for _ in range(100):m.observe_pitch(torch.tensor([0.,0.,0.]),torch.ones(3,dtype=torch.bool))
        m.observe_pitch(torch.tensor([-6.1,0.,float('nan')]),torch.ones(3,dtype=torch.bool))
        self.assertEqual(m.passed.tolist(),[False,True,False])
        self.assertEqual(m.case(0,3)['pass_count'],1)

    def test_standing_proof_is_mandatory_and_torso_failure_blocks_good_motion_and_feet(self):
        torso=dict(pass_count=1,worst_mean_rearward_deg=.5,worst_mean_absolute_pitch_deg=1.,peak_rearward_deg=3.,peak_forward_deg=3.)
        foot=dict(pass_count=1,minimum_gap_m=.03,worst_trial_mean_inward_deg=1.,maximum_inward_deg=4.,contact_steps=0,crossing_steps=0)
        f=dict(trunk_upright_required=True,trunk_upright_contract=CONTRACT,foot_safety_required=True,foot_safety_contract=FOOT_CONTRACT,
            cases=[dict(trials=1,walking_fraction=1.,survival_fraction=1.,scheduled_swing_scrape_fraction=0.,scheduled_swing_stall_fraction=0.,torso=torso,foot_safety=foot)])
        c=dict(trials=1,pass_count=1,motion_pass_count=1,mean_absolute_yaw_rad_s=.03,torso=torso,foot_safety=foot)
        t=dict(total_trials=1,motion_all_segment_passes=1,all_segment_passes=1,foot_safety_all_segment_passes=1,torso_all_segment_passes=1,
            trunk_upright_required=True,trunk_upright_contract=CONTRACT,foot_safety_required=True,foot_safety_contract=FOOT_CONTRACT,
            segments=[dict(name=n,cases=[c]) for n in ('forward','reverse','turn_left','turn_right','initial_stop')])
        standing=dict(seconds=20,trunk_upright_required=True,trunk_upright_contract=CONTRACT,foot_safety_required=True,foot_safety_contract=FOOT_CONTRACT,
            cases=[{**c,'mode':'stop'}])
        with self.assertRaises(ValueError):aggregate(f,t)
        good=aggregate(f,t,standing);self.assertTrue(passes(good))
        bad={**good,'torso_safety_fraction':0.,'torso_mean_rearward_deg':4.}
        self.assertFalse(passes(bad));self.assertEqual(bad['walking_fraction'],1.)
        self.assertGreater(candidate_rank(dict(nominal=good,robust=good)),candidate_rank(dict(nominal=bad,robust=bad)))
        compensating={**good,'torso_safety_fraction':0.,'torso_mean_absolute_pitch_deg':4.}
        self.assertFalse(passes(compensating))
        self.assertFalse(training_parent_allowed(bad));self.assertTrue(training_parent_allowed(bad,True))
        self.assertFalse(passes(bad))
        self.assertFalse(training_parent_allowed({**bad,'foot_contact_steps':1},True))
        self.assertFalse(training_parent_allowed({**bad,'foot_minimum_gap_m':.019},True))
        short=copy.deepcopy(standing);short['seconds']=12
        with self.assertRaises(ValueError):aggregate(f,t,short)

    def test_pitch_overlay_preserves_height_and_actor_schema(self):
        old=make_env(1);new=make_env(1,trunk_upright_scale=1.)
        self.assertEqual(old.sunday_h0,new.sunday_h0)
        self.assertEqual(list(old.observations['actor'].terms),list(new.observations['actor'].terms))
        for name in old.rewards:self.assertEqual(old.rewards[name].weight,new.rewards[name].weight)
        self.assertEqual(new.rewards['torso_pitch_center'].weight,-1.)
        self.assertEqual(new.rewards['torso_rearward'].weight,-2.)


if __name__=='__main__':unittest.main()
