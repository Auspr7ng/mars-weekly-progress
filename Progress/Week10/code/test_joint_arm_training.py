"""Regression checks for fixed-arm improvements masking moving-arm failures."""
import bootstrap
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from r27.arm_rehearsal import moving_rows
from r27.env_cfg import make_env,MovingArms,MovingArmsCfg
from r27.selection import candidate_rank,reverse_failure_fractions
from r27.recovery import next_reverse_scales
from week7_locomotion.mdp import ArmReference


class JointArmTrainingTests(unittest.TestCase):
    def test_cohorts_cover_both_noise_groups_and_reserve_held_fulllift(self):
        ids=torch.arange(512);mask=moving_rows(ids,.5)
        self.assertEqual(int(mask.sum()),259)
        self.assertGreater(int(mask[:128].sum()),0);self.assertGreater(int(mask[128:].sum()),0)
        self.assertFalse(bool((mask&(ids%20<3)).any()))

    def test_mixed_arm_targets_slew_without_moving_the_held_cohort(self):
        n=40;ids=torch.arange(n);cfg=SimpleNamespace(r27_stage='held',r27_moving_arm_rehearsal_fraction=.5,
            r27_moving_foot_focus=False,r27_straight_motion_quality_scale=0.)
        robot=SimpleNamespace(data=SimpleNamespace(default_joint_pos=torch.zeros(n,10),soft_joint_pos_limits=torch.tensor([-1.,1.]).expand(n,10,2)))
        env=SimpleNamespace(cfg=cfg,step_dt=.02)
        term=SimpleNamespace(_env=env,robot=robot,ids=torch.arange(10),request=torch.ones(n,10),
            targets=torch.zeros(n,10),offsets=torch.zeros(n,10),override=None,device='cpu')
        MovingArms._update_command(term)
        mask=moving_rows(ids,.5)
        torch.testing.assert_close(term.targets[mask],torch.full((20,10),.013))
        torch.testing.assert_close(term.targets[~mask],torch.zeros(20,10))
        # A new request never writes simulator joint positions in this path.
        self.assertFalse(hasattr(robot,'write_joint_state_to_sim'))

    def test_resampling_only_changes_moving_requests_without_joint_teleports(self):
        cfg=SimpleNamespace(r27_stage='held',r27_moving_arm_rehearsal_fraction=.5)
        term=SimpleNamespace(_env=SimpleNamespace(cfg=cfg,episode_length_buf=torch.ones(40)),
            request=torch.zeros(40,10),targets=torch.zeros(40,10),override=None,device='cpu')
        with patch.object(ArmReference,'_resample_command',side_effect=AssertionError('No reset joint writes in an episode')):
            MovingArms._resample_command(term,torch.arange(40))
        mask=moving_rows(torch.arange(40),.5)
        self.assertEqual(float(term.request[~mask].abs().max()),0.)
        self.assertGreater(float(term.request[mask].abs().max()),0.)
        self.assertEqual(float(term.targets.abs().max()),0.)

    def test_rehearsal_is_opt_in_training_and_formal_configuration_stays_unchanged(self):
        base=make_env(1);mixed=make_env(1,moving_arm_rehearsal_fraction=.5)
        self.assertNotIsInstance(base.commands['arms'],MovingArmsCfg)
        self.assertIsInstance(mixed.commands['arms'],MovingArmsCfg)
        self.assertEqual(base.r27_moving_arm_rehearsal_fraction,0.)
        self.assertEqual(base.sunday_h0,mixed.sunday_h0)
        self.assertEqual(list(base.observations['actor'].terms),list(mixed.observations['actor'].terms))
        for name in base.rewards:self.assertEqual(base.rewards[name].weight,mixed.rewards[name].weight)
        with self.assertRaises(ValueError):make_env(1,play=True,moving_arm_rehearsal_fraction=.5)
        with self.assertRaises(ValueError):make_env(1,stage='moving',moving_arm_rehearsal_fraction=.5)

    def test_moving_collision_or_gap_loss_cannot_promote_a_fixed_only_improvement(self):
        m=dict(walking_fraction=1.,survival_fraction=1.,transition_fraction=1.,reverse_fraction=1.,forward_fraction=1.,
            turn_fraction=1.,stop_fraction=1.,scrape_fraction=0.,stall_fraction=0.,foot_safety_required=True,
            foot_safety_fraction=1.,foot_minimum_gap_m=.024,foot_worst_mean_inward_deg=1.,foot_maximum_inward_deg=4.,foot_contact_steps=0,foot_crossing_steps=0)
        old=dict(nominal=m,robust={**m,'survival_fraction':55/56,'walking_fraction':55/56})
        unsafe=dict(nominal=m,robust=m,validation_audits=[dict(robustness=1.,metrics={**m,'foot_contact_steps':2,'foot_minimum_gap_m':-.001,'foot_safety_fraction':55/56})])
        self.assertGreater(candidate_rank(old),candidate_rank(unsafe))
        unsafe['validation_audits'][0]['metrics'].update(foot_contact_steps=0,foot_minimum_gap_m=.019)
        self.assertGreater(candidate_rank(old),candidate_rank(unsafe))

    def test_reverse_speed_and_yaw_failures_are_measured_independently(self):
        trials=[dict(survived=True,mean_forward_m_s=-.029,mean_absolute_yaw_rad_s=.07),
            dict(survived=True,mean_forward_m_s=-.04,mean_absolute_yaw_rad_s=.09),
            dict(survived=True,mean_forward_m_s=-.04,mean_absolute_yaw_rad_s=.07)]
        metrics=reverse_failure_fractions(dict(segments=[dict(name='reverse',requested_command=[-.04,0,0],cases=[dict(trial_results=trials)])]))
        self.assertEqual(metrics,dict(reverse_speed_fraction=2/3,reverse_yaw_fraction=2/3))
        evidence=dict(reverse_fraction=1/3,reverse_worst_trial_abs_yaw_rad_s=.09,**metrics)
        yaw,quality,reverse,speed=next_reverse_scales(evidence,2.,1.,2.,14.)
        self.assertGreater(yaw,2.);self.assertGreater(quality,1.);self.assertGreater(reverse,2.);self.assertGreater(speed,14.)


if __name__=='__main__':unittest.main()
