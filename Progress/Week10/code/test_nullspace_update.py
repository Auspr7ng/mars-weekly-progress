"""Verify projected Adam updates, exact resume and plain-model inference."""
import bootstrap
import copy
import unittest
import torch
from test_training_safety import Actor
from r27.nullspace_update import FootNullspaceGuard
from r27.update_scope import install


class NullspaceUpdateTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1904)
        self.actor=Actor();self.legs=torch.arange(10,22)
        basis=torch.linalg.qr(torch.randn(12,6)).Q;self.p=basis@basis.T
        self.x=torch.randn(64,5)

    def guard(self,actor=None,reference=None):
        return FootNullspaceGuard(actor or self.actor,self.legs,self.p,dict(rank=6,scope='synthetic test geometry'),reference)

    def test_adam_preserves_projected_means_and_frozen_state_but_learns_other_directions(self):
        before={k:v.clone() for k,v in self.actor.state_dict().items()};means=self.actor(self.x).detach()
        guard=self.guard();optimizer=torch.optim.Adam(self.actor.parameters(),lr=.01)
        optimizer.register_step_post_hook(guard.after_step)
        for _ in range(20):
            optimizer.zero_grad();self.actor.obs_normalizer.update(self.x+3)
            (self.actor(self.x)[:,self.legs]-1.).square().mean().backward();optimizer.step();guard.verify()
            torch.testing.assert_close(self.actor(self.x)[:,self.legs]@self.p,means[:,self.legs]@self.p,rtol=0,atol=2e-6)
        self.assertGreater(float((self.actor(self.x)[:,self.legs]-means[:,self.legs]).abs().max()),.01)
        torch.testing.assert_close(self.actor(self.x)[:,:10],means[:,:10],rtol=0,atol=0)
        for name,value in self.actor.state_dict().items():
            if name not in ('mlp.4.weight','mlp.4.bias'):torch.testing.assert_close(value,before[name],rtol=0,atol=0)
        self.assertEqual(guard.metadata['effective_trainable_parameters'],54)
        self.assertFalse(guard.metadata['inference_postprocessing'])

    def test_projected_resume_reuses_original_anchor_and_has_no_inference_wrapper(self):
        guard=self.guard();optimizer=torch.optim.Adam(self.actor.parameters(),lr=.005)
        optimizer.register_step_post_hook(guard.after_step)
        for _ in range(3):
            optimizer.zero_grad();self.actor(self.x)[:,self.legs].square().mean().backward();optimizer.step()
        state=copy.deepcopy(self.actor.state_dict());reference=copy.deepcopy(guard.metadata)
        restored=Actor();restored.load_state_dict(state)
        torch.testing.assert_close(restored(self.x),self.actor(self.x),rtol=0,atol=0)
        resumed=self.guard(restored,reference);resumed.verify()
        self.assertEqual(resumed.metadata['anchor_sha256'],reference['anchor_sha256'])
        torch.testing.assert_close(resumed.anchor_weight,guard.anchor_weight,rtol=0,atol=0)
        self.assertEqual(set(restored.state_dict()),set(state))

    def test_invalid_projection_or_tampered_anchor_is_rejected(self):
        guard=self.guard();metadata=copy.deepcopy(guard.metadata);metadata['anchor_weight'][0][0]+=.01
        restored=Actor();restored.load_state_dict(self.actor.state_dict())
        with self.assertRaisesRegex(ValueError,'anchor hash'):self.guard(restored,metadata)
        with self.assertRaises(ValueError):FootNullspaceGuard(Actor(),self.legs,torch.eye(12),{})
        with self.assertRaises(ValueError):install(Actor(),self.legs,'foot_nullspace_v19')

    def test_protected_head_drift_is_detected(self):
        guard=self.guard()
        with torch.no_grad():self.actor.mlp[4].weight[self.legs]+=self.p@torch.randn(12,8)*.01
        with self.assertRaises(ValueError):guard.verify()


if __name__=='__main__':unittest.main()
