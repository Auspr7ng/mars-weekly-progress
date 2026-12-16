"""Check retained tangent directions, free adaptation and actual failed attempts."""
import bootstrap
import unittest
from types import SimpleNamespace
import torch
from tensordict import TensorDict
from r27.gait_prior import projector
from r27.denoise import DenoiseAuxiliary
from r27.recovery import learning_feedback,next_torso_scale


class GaitPriorTests(unittest.TestCase):
    def test_projection_retains_foot_constraints_and_leaves_six_directions_free(self):
        torch.manual_seed(744);rows=torch.randn(6,12);p=projector(rows)
        torch.testing.assert_close(p,p.T);torch.testing.assert_close(p@p,p,atol=1e-6,rtol=1e-6)
        delta=torch.randn(20,12)
        torch.testing.assert_close((delta@p)@rows.T,delta@rows.T,atol=5e-6,rtol=1e-5)
        torch.testing.assert_close((delta-delta@p)@rows.T,torch.zeros(20,6),atol=5e-6,rtol=0)
        self.assertEqual(round(float(p.trace())),6)
        with self.assertRaises(ValueError):projector(torch.zeros(6,12))

    def test_teacher_restricts_foot_directions_and_ignores_nonactuating_arms(self):
        class Constant(torch.nn.Module):
            def __init__(self,values):super().__init__();self.values=torch.nn.Parameter(values)
            def forward(self,obs):return self.values.expand(obs.batch_size[0],-1)
        teacher=Constant(torch.zeros(22));student=Constant(torch.zeros(22));p=torch.diag(torch.tensor([1.]*6+[0.]*6))
        aux=DenoiseAuxiliary(teacher,torch.arange(12),.02,p,.05)
        batch=SimpleNamespace(observations=TensorDict(dict(actor=torch.zeros(2,445),teacher=torch.zeros(2,445)),batch_size=[2]))
        with torch.no_grad():student.values[0]=.1;student.values[12:]=100
        protected=float(aux.compute_loss(student,batch,2))
        with torch.no_grad():student.values[0]=0;student.values[6]=.1
        free=float(aux.compute_loss(student,batch,2));self.assertAlmostEqual(protected/free,20.,places=4)
        aux.compute_loss(student,batch,2).backward()
        self.assertTrue(bool((student.values.grad[12:]==0).all()));self.assertIsNone(teacher.values.grad)

    def test_latest_reverse_failure_drives_tuning_even_when_retained_parent_passed_reverse(self):
        good=dict(walking_fraction=1.,transition_fraction=1.,reverse_fraction=1.,max_lateral_drift_m=.1)
        item=dict(nominal=good,robust={**good,'reverse_fraction':27/28,'transition_fraction':27/28})
        best=dict(nominal=good,robust=good,validation_audits=[dict(metrics={**good,'walking_fraction':55/56,'max_lateral_drift_m':.159})])
        m=learning_feedback(best,item,[])
        self.assertEqual(m['reverse_fraction'],27/28);self.assertEqual(m['walking_fraction'],55/56)
        self.assertEqual(m['max_lateral_drift_m'],.159)

    def test_motion_or_foot_regression_does_not_increase_posture_weight(self):
        good=dict(walking_fraction=1.,survival_fraction=1.,transition_fraction=1.,standing_motion_fraction=1.,
            foot_safety_fraction=1.,foot_minimum_gap_m=.025,foot_worst_mean_inward_deg=2.,foot_maximum_inward_deg=6.,foot_contact_steps=0,foot_crossing_steps=0,torso_safety_fraction=0.)
        self.assertEqual(next_torso_scale(1.6,good,0,True),2.)
        self.assertEqual(next_torso_scale(1.6,{**good,'transition_fraction':27/28},0,True),1.6)
        self.assertEqual(next_torso_scale(1.6,{**good,'foot_minimum_gap_m':.019},0,True),1.6)
        self.assertEqual(next_torso_scale(1.6,{**good,'foot_worst_mean_inward_deg':3.1},0,True),1.6)
        self.assertLess(next_torso_scale(1.6,good,2,True),1.6)


if __name__=='__main__':unittest.main()
