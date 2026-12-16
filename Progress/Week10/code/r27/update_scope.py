"""Constrain actor optimization without changing its inference schema."""
import hashlib
import torch


class HeadGuard:
    def __init__(self,actor,legs,train_last_block=False,train_all_features=False):
        self.actor=actor;self.legs=legs
        linear=[(name,m) for name,m in actor.named_modules() if isinstance(m,torch.nn.Linear)]
        if not linear or linear[-1][1].out_features!=22:raise ValueError('Expected the existing22-output actor head')
        self.name,self.head=linear[-1];self.other=[i for i in range(22) if i not in legs.tolist()]
        if len(legs)!=12 or len(set(legs.tolist()))!=12:raise ValueError('Expected12 distinct actuating leg columns')
        if not hasattr(actor.obs_normalizer,'until'):raise ValueError('Expected the pinned empirical observation normalizer')
        actor.requires_grad_(False);self.head.requires_grad_(True)
        self.trainable_hidden=set();hidden_parameters=0
        hidden_names=[]
        if train_all_features:
            if len(linear)<2:raise ValueError('Feature adaptation requires at least one hidden layer')
            for hidden_name,hidden in linear[:-1]:
                hidden.requires_grad_(True);hidden_names.append(hidden_name)
                self.trainable_hidden.update((hidden_name+'.weight',hidden_name+'.bias'))
                hidden_parameters+=sum(p.numel() for p in hidden.parameters())
        elif train_last_block:
            if len(linear)<3:raise ValueError('Last-block adaptation requires a frozen earlier feature layer')
            hidden_name,hidden=linear[-2];hidden.requires_grad_(True)
            self.trainable_hidden={hidden_name+'.weight',hidden_name+'.bias'}
            hidden_parameters=sum(p.numel() for p in hidden.parameters())
        mask=torch.zeros(22,device=self.head.weight.device);mask[legs]=1.
        self.head.weight.register_hook(lambda grad:grad*mask[:,None])
        self.head.bias.register_hook(lambda grad:grad*mask)
        actor.obs_normalizer.until=0
        self.expected=self.digest()
        self.metadata=dict(schema='r27.actor_head_update.v16',actor_state_shape_changed=False,
            trained_module=self.name,trainable_output_columns=legs.tolist(),frozen_arm_columns=self.other,
            frozen_backbone=True,frozen_observation_normalizer=True,frozen_distribution=True,
            effective_trainable_parameters=12*(self.head.in_features+1),frozen_state_sha256=self.expected)
        if train_last_block or train_all_features:
            self.metadata.update(schema='r27.actor_last_block_update.v17',frozen_backbone=False,
                frozen_feature_prefix=True,trainable_hidden_module=hidden_name,
                arm_head_weights_frozen=True,arm_outputs_invariant=False,
                effective_trainable_parameters=hidden_parameters+12*(self.head.in_features+1))
        if train_all_features:
            self.metadata.update(schema='r27.actor_all_feature_update.v18',frozen_feature_prefix=False,
                trainable_hidden_modules=hidden_names)

    def digest(self):
        digest=hashlib.sha256()
        for name,value in sorted(self.actor.state_dict().items()):
            if name in self.trainable_hidden:continue
            if name in (self.name+'.weight',self.name+'.bias'):value=value[self.other]
            digest.update(name.encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        return digest.hexdigest()

    def verify(self):
        if self.digest()!=self.expected:raise ValueError('Frozen actor features, normalization, distribution or arm rows changed')


def install(actor,legs,scope,env=None,reference=None):
    if scope=='full':return None
    if scope=='foot_nullspace_v19':
        if env is None:raise ValueError('Foot nullspace updates require the frozen model geometry')
        from .gait_prior import build
        from .nullspace_update import FootNullspaceGuard
        projection,geometry=build(env)
        return FootNullspaceGuard(actor,legs,projection,geometry,reference)
    if scope not in ('head_only_v16','last_block_v17','all_features_v18'):raise ValueError('Unknown actor update scope')
    return HeadGuard(actor,legs,train_last_block=scope=='last_block_v17',train_all_features=scope=='all_features_v18')
