"""Guard feature adaptation and reward real straight motion under noise."""
import bootstrap
import math,unittest
import torch
from tensordict import TensorDict
from types import SimpleNamespace
from rsl_rl.modules.normalization import EmpiricalNormalization
from r27.update_scope import install
from r27.denoise import DenoiseAuxiliary,teacher_upright_confidence
from r27.rewards import StraightMotionQualityWindow
from r27.env_cfg import make_env,full_lift_rehearsal_rows,BoundedTwist,rehearse_arm_endpoints,MovingArms
from r27.foot_focus import FootFocusCycle
from week7_locomotion.mdp import arm_pose_bank


class DeepActor(torch.nn.Module):
    def __init__(self):
        super().__init__();self.obs_normalizer=EmpiricalNormalization(5)
        self.mlp=torch.nn.Sequential(torch.nn.Linear(5,8),torch.nn.ELU(),torch.nn.Linear(8,8),torch.nn.ELU(),torch.nn.Linear(8,22))
        self.log_std=torch.nn.Parameter(torch.zeros(22))
    def forward(self,x):return self.mlp(self.obs_normalizer(x))


class StraightFeatureTests(unittest.TestCase):
    def test_last_feature_layer_learns_while_prefix_normalizer_distribution_and_arm_weights_stay_fixed(self):
        torch.manual_seed(1722);actor=DeepActor();x=torch.randn(12,5)
        before=actor(x).detach().clone();state={k:v.clone() for k,v in actor.state_dict().items()}
        guard=install(actor,torch.arange(10,22),'last_block_v17')
        torch.testing.assert_close(actor(x),before)
        opt=torch.optim.Adam(actor.parameters(),lr=.01)
        for _ in range(6):
            actor.train();actor.obs_normalizer.update(x+4);opt.zero_grad()
            (actor(x)-1.).square().mean().backward();opt.step();guard.verify()
        torch.testing.assert_close(actor.mlp[0].weight,state['mlp.0.weight'],rtol=0,atol=0)
        torch.testing.assert_close(actor.mlp[4].weight[:10],state['mlp.4.weight'][:10],rtol=0,atol=0)
        self.assertGreater(float((actor.mlp[2].weight-state['mlp.2.weight']).abs().max()),.001)
        self.assertGreater(float((actor(x)-before).abs().max()),.01)
        self.assertEqual(set(state),set(actor.state_dict()));self.assertIsNone(actor.mlp[0].weight.grad)
        self.assertIsNone(actor.log_std.grad);self.assertEqual(int(actor.obs_normalizer.count),0)
        self.assertFalse(guard.metadata['arm_outputs_invariant'])
        with torch.no_grad():actor.mlp[0].weight[0,0]+=.01
        with self.assertRaises(ValueError):guard.verify()

    def test_arm_history_loss_is_opt_in_and_teacher_remains_frozen(self):
        class Constant(torch.nn.Module):
            def __init__(self,values):super().__init__();self.values=torch.nn.Parameter(values)
            def forward(self,obs):return self.values.expand(obs.batch_size[0],-1)
        teacher=Constant(torch.zeros(22));student=Constant(torch.tensor([.2]*10+[.1]*12))
        batch=SimpleNamespace(observations=TensorDict(dict(actor=torch.zeros(2,445),teacher=torch.zeros(2,445)),batch_size=[2]))
        legacy=DenoiseAuxiliary(teacher,torch.arange(10,22),.02)
        protected=DenoiseAuxiliary(teacher,torch.arange(10,22),.02,arm_weight=.1)
        self.assertAlmostEqual(float(legacy.compute_loss(student,batch,2)),4.,places=5)
        loss=protected.compute_loss(student,batch,2);self.assertAlmostEqual(float(loss),5.6,places=5)
        loss.backward();self.assertTrue(bool((student.values.grad[:10].abs()>0).all()));self.assertIsNone(teacher.values.grad)

    def test_quality_does_not_pay_stationary_opposite_direction_or_turn_commands(self):
        window=StraightMotionQualityWindow(5,'cpu')
        cmd=torch.tensor([[.06,0.,0.],[.06,0.,0.],[-.04,0.,0.],[0.,0.,.12],[0.,0.,0.]])
        velocity=torch.tensor([[.06,0.],[0.,0.],[.04,0.],[0.,0.],[0.,0.]])
        zeros=torch.zeros(5);position=torch.zeros(5,2)
        for _ in range(100):path,yaw=window.update(position,velocity,zeros,zeros,cmd,zeros,.02)
        self.assertGreater(float(path[0]),.99);self.assertEqual(path[1:].tolist(),[0.]*4);self.assertEqual(yaw.tolist(),[0.]*5)
        window.reset(torch.tensor([0]));self.assertEqual(float(window.age[0]),0.)

    def test_path_quality_keeps_a_signal_beyond_the_old180mm_cost_cap(self):
        window=StraightMotionQualityWindow(2,'cpu');command=torch.tensor([[.12,0.,0.]]).repeat(2,1)
        velocity=torch.tensor([[.12,0.]]).repeat(2,1);zeros=torch.zeros(2);position=torch.zeros(2,2)
        for _ in range(100):window.update(position,velocity,zeros,zeros,command,zeros,.02)
        position[:,1]=torch.tensor([.19,.30]);path,_=window.update(position,velocity,zeros,zeros,command,zeros,.02)
        self.assertGreater(float(path[0]),float(path[1]));self.assertGreater(float(path[1]),0.)

    def test_mean_lateral_quality_distinguishes_sustained_drift_from_normal_sway(self):
        window=StraightMotionQualityWindow(2,'cpu');command=torch.tensor([[.12,0.,0.]]).repeat(2,1)
        zeros=torch.zeros(2);position=torch.zeros(2,2)
        for step in range(600):
            velocity=torch.tensor([[.12,.04*math.sin(2*math.pi*1.5*step*.02)],[.12,.01]])
            path,_=window.update(position,velocity,zeros,zeros,command,zeros,.02)
        self.assertGreater(float(path[0]),.65);self.assertLess(float(path[1]),.3)

    def test_reverse_yaw_quality_uses_absolute_rate_and_resets_at_direction_switch(self):
        window=StraightMotionQualityWindow(3,'cpu');command=torch.tensor([[-.04,0.,0.]]).repeat(3,1)
        velocity=torch.tensor([[-.04,0.]]).repeat(3,1);position=torch.zeros(3,2);zeros=torch.zeros(3)
        for step in range(150):
            _,yaw=window.update(position,velocity,torch.tensor([.03,.12*(-1)**step,.12]),zeros,command,zeros,.02)
        self.assertGreater(float(yaw[0]),float(yaw[1]));self.assertAlmostEqual(float(yaw[1]),float(yaw[2]),places=6)
        command[:,0]=.06
        path,yaw=window.update(position,velocity,zeros,zeros,command,zeros,.02)
        self.assertEqual(path.tolist(),[0.]*3);self.assertEqual(yaw.tolist(),[0.]*3)

    def test_new_reward_is_opt_in_and_keeps_physics_and_observation_terms(self):
        old=make_env(1);new=make_env(1,straight_motion_quality_scale=1.)
        self.assertNotIn('straight_motion_quality',old.rewards)
        self.assertEqual(new.rewards['straight_motion_quality'].weight,1.)
        self.assertEqual(old.sunday_h0,new.sunday_h0)
        self.assertEqual(list(old.observations['actor'].terms),list(new.observations['actor'].terms))
        for name in old.rewards:self.assertEqual(old.rewards[name].weight,new.rewards[name].weight)
        with self.assertRaises(ValueError):make_env(1,straight_motion_quality_scale=3.)

    def test_bad_teacher_recovery_is_not_copied_after_large_tilt(self):
        clean=torch.zeros(3,445);clean[:,29]=-1.
        clean[1,27]=math.sin(math.radians(12));clean[1,29]=-math.cos(math.radians(12));clean[2,29]=1.
        self.assertEqual(teacher_upright_confidence(clean).tolist(),[1.,0.,0.])
        class Constant(torch.nn.Module):
            def __init__(self,values):super().__init__();self.values=torch.nn.Parameter(values)
            def forward(self,obs):return self.values.expand(obs.batch_size[0],-1)
        teacher=Constant(torch.zeros(22));student=Constant(torch.tensor([0.]*10+[.1]*12))
        batch=SimpleNamespace(observations=TensorDict(dict(actor=clean,teacher=clean),batch_size=[3]))
        aux=DenoiseAuxiliary(teacher,torch.arange(10,22),.02,upright_confidence=True)
        self.assertAlmostEqual(float(aux.compute_loss(student,batch,3)),4./3.,places=5)

    def test_full_lift_cohort_rehearses_fast_straight_without_removing_other_commands(self):
        torch.manual_seed(1731);n=2000;ids=torch.arange(n)
        cfg=SimpleNamespace(r27_forward_cap=.12,r27_straight_motion_quality_scale=1.,r27_long_straight_fraction=.4,
            r27_foot_mean_scale=4.,r27_foot_focus_fraction=.3,r27_trunk_reward_profile='focused_positive_v14')
        cycle=FootFocusCycle(n,'cpu');term=SimpleNamespace(device='cpu',override=None,target=torch.zeros(n,3),
            time_left=torch.full((n,),5.),foot_focus=cycle,_env=SimpleNamespace(cfg=cfg,episode_length_buf=torch.zeros(n)))
        BoundedTwist._resample_command(term,ids);critical=full_lift_rehearsal_rows(cfg,ids)
        self.assertEqual(int(critical.sum()),300);self.assertEqual(int(critical[500:].sum()),225)
        torch.testing.assert_close(term.target[critical],torch.tensor([.12,0.,0.]).repeat(300,1))
        self.assertTrue(bool(((term.time_left[critical]>=20)&(term.time_left[critical]<=24)).all()))
        self.assertFalse(bool(cycle.mask[critical].any()))
        general=term.target[~critical]
        self.assertTrue(bool((general[:,0]<0).any()&(general[:,2]>0).any()&(general[:,2]<0).any()))
        writes=[];robot=SimpleNamespace(data=SimpleNamespace(default_joint_pos=torch.zeros(n,10),soft_joint_pos_limits=torch.tensor([-1.,1.]).repeat(n,10,1)),write_joint_state_to_sim=lambda *args:writes.append(args))
        arms=SimpleNamespace(device='cpu',override=None,ids=torch.arange(10),targets=torch.zeros(n,10),offsets=torch.zeros(n,10),pose_index=torch.zeros(n,dtype=torch.long),
            robot=robot,_env=SimpleNamespace(cfg=cfg,episode_length_buf=torch.zeros(n),command_manager=SimpleNamespace(get_term=lambda _:term)))
        rehearse_arm_endpoints(arms,ids)
        torch.testing.assert_close(arms.offsets[critical],arm_pose_bank()[4].repeat(300,1))
        self.assertEqual(len(writes),1);arms._env.episode_length_buf[:]=1;rehearse_arm_endpoints(arms,ids);self.assertEqual(len(writes),1)

    def test_moving_full_lift_stress_targets_still_respect_arm_slew(self):
        n=20;bank=arm_pose_bank();cfg=SimpleNamespace(r27_stage='moving',r27_moving_foot_focus=False,r27_straight_motion_quality_scale=1.)
        term=SimpleNamespace(device='cpu',override=None,ids=torch.arange(10),request=bank[0].repeat(n,1),targets=bank[0].repeat(n,1),offsets=bank[0].repeat(n,1),
            robot=SimpleNamespace(data=SimpleNamespace(default_joint_pos=torch.zeros(n,10),soft_joint_pos_limits=torch.tensor([-1.,1.]).repeat(n,10,1))),_env=SimpleNamespace(cfg=cfg,step_dt=.02))
        previous=term.targets.clone();MovingArms._update_command(term)
        self.assertLessEqual(float((term.targets-previous).abs().max()),.65*.02+1e-7)
        for _ in range(120):MovingArms._update_command(term)
        torch.testing.assert_close(term.targets[:3],bank[4].repeat(3,1));torch.testing.assert_close(term.targets[3:],bank[0].repeat(n-3,1))


if __name__=='__main__':unittest.main()
