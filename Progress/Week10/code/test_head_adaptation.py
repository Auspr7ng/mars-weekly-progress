"""Constrain optimization while keeping the exact existing inference schema."""
import bootstrap
import unittest
import torch
from rsl_rl.modules.normalization import EmpiricalNormalization
from r27.update_scope import install
from r27.rewards import ReverseSpeedWindow
from r27.env_cfg import make_env


class ToyActor(torch.nn.Module):
    def __init__(self):
        super().__init__();self.obs_normalizer=EmpiricalNormalization(5)
        self.mlp=torch.nn.Sequential(torch.nn.Linear(5,8),torch.nn.ELU(),torch.nn.Linear(8,22))
        self.log_std=torch.nn.Parameter(torch.zeros(22))
    def forward(self,x):return self.mlp(self.obs_normalizer(x))


class HeadAdaptationTests(unittest.TestCase):
    def test_only_leg_head_rows_train_and_checkpoint_shape_stays_identical(self):
        torch.manual_seed(169);actor=ToyActor();x=torch.randn(12,5);before=actor(x).detach().clone();keys=set(actor.state_dict())
        guard=install(actor,torch.arange(10,22),'head_only_v16')
        torch.testing.assert_close(actor(x),before)
        opt=torch.optim.Adam(actor.parameters(),lr=.01)
        for _ in range(6):
            actor.train();actor.obs_normalizer.update(x+5)
            opt.zero_grad();loss=(actor(x)-torch.ones(12,22)).square().mean();loss.backward();opt.step();guard.verify()
        torch.testing.assert_close(actor(x)[:,:10],before[:,:10])
        self.assertGreater(float((actor(x)[:,10:]-before[:,10:]).abs().max()),.01)
        self.assertEqual(keys,set(actor.state_dict()));self.assertEqual(int(actor.obs_normalizer.count),0)
        self.assertIsNone(actor.log_std.grad);self.assertIsNone(actor.mlp[0].weight.grad)

    def test_guard_rejects_unexpected_frozen_state_change_and_full_scope_is_unchanged(self):
        actor=ToyActor();self.assertIsNone(install(actor,torch.arange(10,22),'full'))
        self.assertTrue(all(p.requires_grad for p in actor.parameters()))
        guard=install(actor,torch.arange(10,22),'head_only_v16')
        with torch.no_grad():actor.mlp[0].weight[0,0]+=.001
        with self.assertRaises(ValueError):guard.verify()

    def test_reverse_speed_reward_uses_signed_mean_and_does_not_pay_forward_or_turns(self):
        window=ReverseSpeedWindow(6,'cpu')
        command=torch.tensor([[-.04,0.,0.],[-.04,0.,0.],[.04,0.,0.],[0.,0.,.12],[0.,0.,0.],[-.04,0.,0.]])
        for _ in range(80):q=window.update(torch.tensor([-.030,-.040,.04,0.,0.,-.050]),command,.02)
        self.assertGreater(float(q[1]),.99);self.assertLess(float(q[0]),.4)
        self.assertEqual(q[2:5].tolist(),[0.,0.,0.]);self.assertTrue(bool(((q>=0)&(q<=1)).all()))
        self.assertAlmostEqual(float(q[0]),float(q[5]),places=5)
        window.reset(torch.tensor([1]));self.assertEqual(float(window.age[1]),0.)
        cfg=make_env(1,reverse_speed_quality_scale=12.)
        self.assertEqual(cfg.rewards['reverse_speed_quality'].weight,12.)
        self.assertNotIn('reverse_speed_quality',make_env(1).rewards)


if __name__=='__main__':unittest.main()
