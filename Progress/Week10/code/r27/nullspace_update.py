"""Projected head optimization with an unchanged, ordinary linear inference head.

The frozen Home Jacobian protects first-order foot lateral/roll/yaw directions.
This constrains raw actor means, not nonlinear foot geometry or clipped actions;
the actual simulation safety gates remain necessary.
"""
import hashlib
import torch
from .update_scope import HeadGuard


def anchor_hash(weight,bias):
    h=hashlib.sha256()
    for value in (weight,bias):h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class FootNullspaceGuard(HeadGuard):
    def __init__(self,actor,legs,projection,geometry,reference=None):
        super().__init__(actor,legs)
        device=self.head.weight.device;dtype=self.head.weight.dtype
        self.projection=torch.as_tensor(projection,device=device,dtype=dtype).detach().clone()
        p=self.projection
        if p.shape!=(12,12) or not bool(torch.isfinite(p).all()):raise ValueError('Expected finite12x12 foot projection')
        if not torch.allclose(p,p.T,atol=1e-6,rtol=0) or not torch.allclose(p@p,p,atol=1e-6,rtol=0) or int(torch.linalg.matrix_rank(p,atol=1e-5))!=6:
            raise ValueError('Expected a rank6 orthogonal foot projection')
        self.null=torch.eye(12,device=device,dtype=dtype)-p
        self.anchor_weight=self.head.weight[legs].detach().clone();self.anchor_bias=self.head.bias[legs].detach().clone()
        if reference is not None:
            if (reference.get('schema')!='r27.actor_foot_nullspace_update.v19' or reference.get('trainable_output_columns')!=legs.tolist() or
                reference.get('frozen_state_sha256')!=self.expected):raise ValueError('Projected-resume actor contract mismatch')
            prior=torch.as_tensor(reference['foot_projection'],device=device,dtype=dtype)
            if not torch.allclose(prior,p,atol=1e-7,rtol=0):raise ValueError('Frozen foot geometry projection changed')
            self.anchor_weight=torch.as_tensor(reference['anchor_weight'],device=device,dtype=dtype)
            self.anchor_bias=torch.as_tensor(reference['anchor_bias'],device=device,dtype=dtype)
            if self.anchor_weight.shape!=(12,self.head.in_features) or self.anchor_bias.shape!=(12,):raise ValueError('Invalid projected head anchor')
            if anchor_hash(self.anchor_weight,self.anchor_bias)!=reference['anchor_sha256']:raise ValueError('Projected head anchor hash mismatch')
        self.head.weight.register_hook(self.weight_gradient)
        self.head.bias.register_hook(self.bias_gradient)
        self.metadata.update(schema='r27.actor_foot_nullspace_update.v19',
            effective_trainable_parameters=6*(self.head.in_features+1),frozen_backbone=True,arm_outputs_invariant=True,
            protected_geometry=geometry,foot_projection=p.cpu().tolist(),
            anchor_weight=self.anchor_weight.cpu().tolist(),anchor_bias=self.anchor_bias.cpu().tolist(),
            anchor_sha256=anchor_hash(self.anchor_weight,self.anchor_bias),protected_delta_tolerance=2e-6,
            inference_postprocessing=False,scope='Projected training updates only; local Home tangent, no nonlinear foot/clipping safety guarantee')
        self.verify()

    def weight_gradient(self,gradient):
        projected=gradient.clone();projected[self.legs]=self.null@gradient[self.legs];return projected

    def bias_gradient(self,gradient):
        projected=gradient.clone();projected[self.legs]=self.null@gradient[self.legs];return projected

    @torch.no_grad()
    def after_step(self,optimizer,args,kwargs):
        # Adam's elementwise preconditioner does not preserve a general linear
        # subspace. Project the actual update after EVERY optimizer step.
        self.head.weight[self.legs]=self.anchor_weight+self.null@(self.head.weight[self.legs]-self.anchor_weight)
        self.head.bias[self.legs]=self.anchor_bias+self.null@(self.head.bias[self.legs]-self.anchor_bias)

    @torch.no_grad()
    def verify(self):
        super().verify()
        if hasattr(self,'projection'):
            dw=self.projection@(self.head.weight[self.legs]-self.anchor_weight)
            db=self.projection@(self.head.bias[self.legs]-self.anchor_bias)
            if not bool(torch.isfinite(dw).all() and torch.isfinite(db).all()) or max(float(dw.abs().max()),float(db.abs().max()))>2e-6:
                raise ValueError('Protected foot-direction head update exceeded tolerance')
