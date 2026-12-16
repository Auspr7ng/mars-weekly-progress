"""The real action clamp can destroy a raw-mean projection invariant."""
import bootstrap
import unittest
from types import SimpleNamespace
import torch
from tensordict import TensorDict
from r27.denoise import DenoiseAuxiliary
from r27.interface import TERMS,HISTORY


class ConstantActor(torch.nn.Module):
    def __init__(self,first,second):
        super().__init__();value=torch.zeros(22);value[0]=first;value[1]=second
        self.value=torch.nn.Parameter(value);self.seen=None
    def forward(self,obs):
        self.seen=obs['actor'].detach().clone();return self.value.expand(len(self.seen),-1)


class ClippedFootPriorTests(unittest.TestCase):
    def projection(self):
        p=torch.zeros(12,12);p[:2,:2]=.5
        for i in range(2,7):p[i,i]=1.
        return p

    def test_raw_nullspace_delta_can_leak_after_clamping_and_loss_detects_it(self):
        teacher=ConstantActor(1.2,.1);student=ConstantActor(1.3,0.)
        p=self.projection();raw=(student.value[:12]-teacher.value[:12])@p
        self.assertLess(float(raw.detach().abs().max()),1e-6)
        auxiliary=DenoiseAuxiliary(teacher,torch.arange(12),.05,p,0.,clipped_actions=True,same_noisy_input=True,delta_scale=.01)
        obs=TensorDict({'actor':torch.ones(2,445)},batch_size=[2])
        loss=auxiliary.compute_loss(student,SimpleNamespace(observations=obs),2)
        self.assertGreater(float(loss.detach()),1.)
        loss.backward();self.assertEqual(float(student.value.grad[0]),0.)
        self.assertNotEqual(float(student.value.grad[1]),0.)
        self.assertIsNone(teacher.value.grad)

    def test_identical_applied_actions_have_zero_loss_even_if_raw_saturation_differs(self):
        teacher=ConstantActor(1.2,.1);student=ConstantActor(1.8,.1)
        auxiliary=DenoiseAuxiliary(teacher,torch.arange(12),.05,self.projection(),.01,
            clipped_actions=True,same_noisy_input=True,delta_scale=.01)
        obs=TensorDict({'actor':torch.randn(3,445)},batch_size=[3]);state=torch.get_rng_state()
        loss=auxiliary.compute_loss(student,SimpleNamespace(observations=obs),3)
        self.assertEqual(float(loss.detach()),0.)
        torch.testing.assert_close(teacher.seen,obs['actor'],rtol=0,atol=0)
        self.assertTrue(torch.equal(torch.get_rng_state(),state))

    def test_clipped_prior_requires_same_input_and_projection(self):
        teacher=ConstantActor(1.2,.1)
        with self.assertRaises(ValueError):DenoiseAuxiliary(teacher,torch.arange(12),.05,clipped_actions=True,same_noisy_input=True)
        with self.assertRaises(ValueError):DenoiseAuxiliary(teacher,torch.arange(12),.05,self.projection(),clipped_actions=True)

    def upright_observations(self):
        x=torch.zeros(2,445);start=0
        for name,width in TERMS.items():
            if name=='gravity':break
            start+=HISTORY*width
        start+=(HISTORY-1)*3;x[:,start+2]=-1.
        return TensorDict({'actor':x},batch_size=[2]),start

    def test_feature_profile_matches_raw_arm_history_without_clean_group(self):
        teacher=ConstantActor(1.2,.1);student=ConstantActor(1.2,.1)
        with torch.no_grad():teacher.value[12]=1.2;student.value[12]=1.2
        auxiliary=DenoiseAuxiliary(teacher,torch.arange(12),.05,self.projection(),.01,arm_weight=1.,
            upright_confidence=True,clipped_actions=True,same_noisy_input=True,delta_scale=.01)
        obs,_=self.upright_observations();batch=SimpleNamespace(observations=obs)
        self.assertEqual(float(auxiliary.compute_loss(student,batch,2).detach()),0.)
        with torch.no_grad():student.value[12]=1.3
        loss=auxiliary.compute_loss(student,batch,2);self.assertGreater(float(loss.detach()),0.)
        loss.backward();self.assertNotEqual(float(student.value.grad[12]),0.)
        torch.testing.assert_close(teacher.seen,obs['actor'],rtol=0,atol=0)

    def test_leg_prior_fades_on_noisy_gravity_but_arm_history_prior_remains(self):
        teacher=ConstantActor(1.2,.1);student=ConstantActor(1.3,0.)
        auxiliary=DenoiseAuxiliary(teacher,torch.arange(12),.05,self.projection(),0.,arm_weight=1.,
            upright_confidence=True,clipped_actions=True,same_noisy_input=True,delta_scale=.01)
        obs,start=self.upright_observations();batch=SimpleNamespace(observations=obs)
        self.assertGreater(float(auxiliary.compute_loss(student,batch,2).detach()),1.)
        obs['actor'][:,start]=.4;obs['actor'][:,start+2]=-.9
        self.assertEqual(float(auxiliary.compute_loss(student,batch,2).detach()),0.)
        with torch.no_grad():student.value[12]=.1
        self.assertGreater(float(auxiliary.compute_loss(student,batch,2).detach()),0.)


if __name__=='__main__':unittest.main()
