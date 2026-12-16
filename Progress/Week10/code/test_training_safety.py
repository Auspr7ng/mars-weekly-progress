"""Train rare safety events as failures without altering evaluation gates."""
import bootstrap
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from rsl_rl.modules.normalization import EmpiricalNormalization
from r27 import training_safety
from r27.env_cfg import make_env
from r27.update_scope import install
from r27.optimizer_groups import configure


class Actor(torch.nn.Module):
    def __init__(self):
        super().__init__();self.obs_normalizer=EmpiricalNormalization(5)
        self.mlp=torch.nn.Sequential(torch.nn.Linear(5,8),torch.nn.ELU(),torch.nn.Linear(8,8),torch.nn.ELU(),torch.nn.Linear(8,22))
        self.log_std=torch.nn.Parameter(torch.zeros(22))
    def forward(self,x):return self.mlp(self.obs_normalizer(x))


class TrainingSafetyTests(unittest.TestCase):
    def test_one_unsafe_foot_or_settled_orientation_fails_the_episode(self):
        gap=torch.tensor([.020,.0199,.03,.03,.03,.03,.03,.03]);angle=torch.zeros(8,2);angle[6,0]=8.1
        contact=torch.zeros(8,dtype=torch.bool);contact[2]=True;cross=torch.zeros_like(contact);cross[3]=True
        pitch=torch.tensor([0.,0.,0.,0.,-6.01,8.01,0.,30.]);age=torch.full((8,),2.);age[7]=.2
        self.assertEqual(training_safety.failure_values(gap,angle,contact,cross,pitch,age).tolist(),[False,True,True,True,True,True,True,False])
        age[7]=1.4;self.assertTrue(bool(training_safety.failure_values(gap,angle,contact,cross,pitch,age)[7]))
        # There is no startup grace for foot separation/contact.
        age[:]=0.;self.assertTrue(bool(training_safety.failure_values(gap,angle,contact,cross,pitch,age)[1]))

    def test_nonfinite_geometry_or_one_bad_angle_cannot_be_ignored(self):
        gap=torch.tensor([float('nan'),.03]);angle=torch.zeros(2,2);angle[1,0]=float('nan')
        false=torch.zeros(2,dtype=torch.bool)
        self.assertEqual(training_safety.failure_values(gap,angle,false,false,torch.zeros(2),torch.ones(2)*2).tolist(),[True,True])

    def test_terminal_penalty_is40_after_manager_timestep_scaling(self):
        with patch.object(training_safety,'failure',return_value=torch.tensor([True,False])):
            for dt in (.01,.02):
                reward=training_safety.penalty_rate(SimpleNamespace(step_dt=dt,cfg=SimpleNamespace(r27_training_safety_profile='foot_orientation_v18')))*(-40.)*dt
                torch.testing.assert_close(reward,torch.tensor([-40.,0.]))

    def test_early_profile_catches_startup_orientation_without_changing_original_profile(self):
        gap=torch.ones(3)*.03;angles=torch.zeros(3,2);false=torch.zeros(3,dtype=torch.bool)
        pitch=torch.ones(3)*9.;age=torch.tensor([.19,.2,1.4])
        self.assertEqual(training_safety.failure_values(gap,angles,false,false,pitch,age).tolist(),[False,False,True])
        self.assertEqual(training_safety.failure_values(gap,angles,false,false,pitch,age,.2).tolist(),[False,True,True])
        cfg=make_env(1,training_safety_scale=1.5,training_safety_profile='early_all_failures_v18b')
        self.assertEqual(cfg.rewards['training_safety_terminal'].weight,-60.)
        self.assertEqual(training_safety.contract(1.5,'early_all_failures_v18b')['orientation_warmup_s'],.2)
        with self.assertRaises(ValueError):make_env(1,training_safety_profile='early_all_failures_v18b')

    def test_early_terminal_cost_includes_each_original_failure_once_and_excludes_timeouts(self):
        n=len(training_safety.BASE_FAILURES)+2
        terms={name:torch.arange(n)==i for i,name in enumerate(training_safety.BASE_FAILURES)}
        terms['time_out']=torch.arange(n)==n-2;terms['boundary']=torch.arange(n)==n-1
        for dt in (.01,.02):
            manager=SimpleNamespace(get_term=lambda name:terms[name])
            env=SimpleNamespace(step_dt=dt,cfg=SimpleNamespace(r27_training_safety_profile='early_all_failures_v18b'),termination_manager=manager)
            guard=torch.arange(n)==0
            with patch.object(training_safety,'failure',return_value=guard):
                reward=training_safety.penalty_rate(env)*(-60.)*dt
            torch.testing.assert_close(reward,torch.tensor([-60.]*5+[0.,0.]))

    def test_training_guard_is_opt_in_and_cannot_be_enabled_for_play(self):
        old=make_env(1);new=make_env(1,training_safety_scale=1.)
        self.assertNotIn('training_safety',old.terminations);self.assertNotIn('training_safety_terminal',old.rewards)
        self.assertFalse(new.terminations['training_safety'].time_out)
        self.assertEqual(new.rewards['training_safety_terminal'].weight,-40.)
        self.assertEqual(old.sunday_h0,new.sunday_h0)
        self.assertEqual(list(old.observations['actor'].terms),list(new.observations['actor'].terms))
        for name in old.rewards:self.assertEqual(old.rewards[name].weight,new.rewards[name].weight)
        with self.assertRaises(ValueError):make_env(1,play=True,training_safety_scale=1.)
        with self.assertRaises(ValueError):make_env(1,training_safety_scale=3.)

    def test_all_features_learn_while_normalizer_distribution_and_arm_head_weights_stay_fixed(self):
        torch.manual_seed(1807);actor=Actor();x=torch.randn(16,5)
        before={k:v.clone() for k,v in actor.state_dict().items()};initial=actor(x).detach().clone()
        guard=install(actor,torch.arange(10,22),'all_features_v18');torch.testing.assert_close(actor(x),initial)
        opt=torch.optim.Adam(actor.parameters(),lr=.01)
        for _ in range(6):
            actor.train();actor.obs_normalizer.update(x+3);opt.zero_grad();(actor(x)-1.).square().mean().backward();opt.step();guard.verify()
        self.assertGreater(float((actor.mlp[0].weight-before['mlp.0.weight']).abs().max()),.001)
        self.assertGreater(float((actor.mlp[2].weight-before['mlp.2.weight']).abs().max()),.001)
        torch.testing.assert_close(actor.mlp[4].weight[:10],before['mlp.4.weight'][:10],rtol=0,atol=0)
        self.assertIsNone(actor.log_std.grad);self.assertEqual(int(actor.obs_normalizer.count),0)
        self.assertEqual(set(before),set(actor.state_dict()));self.assertFalse(guard.metadata['frozen_feature_prefix'])
        self.assertEqual(guard.metadata['effective_trainable_parameters'],228)
        with torch.no_grad():actor.mlp[4].weight[0,0]+=.01
        with self.assertRaises(ValueError):guard.verify()

    def test_separate_critic_rate_and_optimizer_state_survive_resume(self):
        def runner(schedule='fixed'):
            actor=torch.nn.Linear(1,1,bias=False);critic=torch.nn.Linear(1,1,bias=False)
            with torch.no_grad():actor.weight.zero_();critic.weight.zero_()
            alg=SimpleNamespace(actor=actor,critic=critic,schedule=schedule,learning_rate=1e-4,
                optimizer=torch.optim.Adam([*actor.parameters(),*critic.parameters()],lr=1e-4))
            return SimpleNamespace(alg=alg)
        current=runner();configure(current,20);alg=current.alg
        ((alg.actor(torch.ones(1,1))-1).square()+(alg.critic(torch.ones(1,1))-1).square()).backward();alg.optimizer.step()
        self.assertAlmostEqual(float(alg.critic.weight/alg.actor.weight),20.,places=4)
        state=alg.optimizer.state_dict();restored=runner();configure(restored,20);restored.alg.optimizer.load_state_dict(state)
        self.assertEqual([p['lr'] for p in restored.alg.optimizer.param_groups],[1e-4,.002])
        with self.assertRaises(ValueError):configure(runner('adaptive'),20)


if __name__=='__main__':unittest.main()
