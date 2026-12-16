"""Training-only clean-observation action targets for the noisy 445-input actor.

Uses the pinned PPO auxiliary-loss hook without augmenting PPO samples. The
frozen teacher sees an ideal copy of the same observable channels, never body
linear velocity. v17 also lightly regularizes the ten nonactuating raw outputs
that remain part of action history; default profiles constrain only the legs.
The clipped-foot profile instead uses the identical noisy actor history and
compares both policies after the existing action clamp.
"""
import copy
import torch
from tensordict import TensorDict
from .interface import TERMS,HISTORY


def teacher_upright_confidence(clean):
    """Do not copy the teacher's leg recovery once it leaves upright states."""
    offset=0
    for name,width in TERMS.items():
        if name=='gravity':break
        offset+=HISTORY*width
    start=offset+(HISTORY-1)*TERMS['gravity'];gravity=clean[:,start:start+3]
    tilt=torch.atan2(gravity[:,:2].norm(dim=1),-gravity[:,2])*180./torch.pi
    return ((10.-tilt)/6.).clamp(0,1)

class DenoiseAuxiliary:
    use_mirror_loss=True
    def __init__(self,teacher,legs,coefficient,projection=None,nullspace_scale=1.,arm_weight=0.,upright_confidence=False,clipped_actions=False,same_noisy_input=False,delta_scale=.05):
        self.teacher=teacher.eval()
        self.teacher.requires_grad_(False)
        self.legs=legs
        self.mirror_loss_coeff=coefficient
        self.projection=projection;self.nullspace_scale=nullspace_scale
        if not 0<=arm_weight<=1:raise ValueError('Arm history weight must be0..1')
        self.arm_weight=arm_weight;self.other=[i for i in range(22) if i not in legs.tolist()]
        self.upright_confidence=upright_confidence
        if not 0<delta_scale<=1:raise ValueError('Invalid action consistency scale')
        if clipped_actions and (projection is None or not same_noisy_input):raise ValueError('Clipped foot consistency requires geometry and same noisy input')
        self.clipped_actions=clipped_actions;self.same_noisy_input=same_noisy_input;self.delta_scale=delta_scale

    def augment_batch(self,batch,original_batch_size):
        pass

    def compute_loss(self,actor,batch,original_batch_size):
        obs=batch.observations
        source=obs['actor' if self.same_noisy_input else 'teacher']
        if source.shape[-1]!=445:raise ValueError("Expected445-channel training history")
        with torch.no_grad():
            target_raw=self.teacher(TensorDict({"actor":source},batch_size=obs.batch_size))
            target=target_raw.clamp(-1,1)
        predicted=actor(obs)
        applied=predicted.clamp(-1,1) if self.clipped_actions else predicted
        delta=(applied[:original_batch_size,self.legs]-target[:original_batch_size,self.legs])/self.delta_scale
        if self.projection is None:per_row=delta.square().mean(1)
        else:
            protected=delta@self.projection
            adapted=delta-protected
            per_row=(protected.square()+self.nullspace_scale*adapted.square()).mean(1)
        if self.upright_confidence:per_row=per_row*teacher_upright_confidence(source[:original_batch_size])
        loss=per_row.mean()
        if self.arm_weight:
            reference=target_raw if self.same_noisy_input else target
            arm_delta=(predicted[:original_batch_size,self.other]-reference[:original_batch_size,self.other])/.05
            loss=loss+self.arm_weight*arm_delta.square().mean()
        return loss

def install(runner,checkpoint,coefficient,projection_profile='uniform',nullspace_scale=1.,arm_weight=0.,upright_confidence=False):
    if runner.alg.symmetry is not None:raise ValueError("Denoising hook cannot replace another PPO auxiliary extension")
    teacher=copy.deepcopy(runner.alg.actor)
    saved=torch.load(checkpoint,map_location=runner.device,weights_only=False)
    teacher.load_state_dict(saved["actor_state_dict"])
    legs=runner.env.unwrapped.action_manager.get_term("residual").leg_columns
    projection=metadata=None
    clipped=projection_profile=='clipped_foot_v19b'
    if projection_profile in ('foot_tangent_v15','clipped_foot_v19b'):
        from .gait_prior import build
        projection,metadata=build(runner.env.unwrapped)
        if clipped:metadata.update(schema='r27.clipped_foot_consistency.v19b',teacher_input='same_noisy_actor_history',
            action_comparison='Both leg means clipped to the existing[-1,1] actuation bounds before projection',
            protected_delta_scale=.01,unprotected_weight=nullspace_scale,
            arm_history_weight=arm_weight,arm_history_target='raw_source_mean_on_same_noisy_history',
            leg_teacher_confidence='same_noisy_observable_gravity_4_to_10deg' if upright_confidence else None,
            scope='Training-only soft clipped-action prior; no physical-gap guarantee or inference/action-limit changes')
    elif projection_profile!='uniform':raise ValueError('Unknown denoise projection')
    runner.alg.symmetry=DenoiseAuxiliary(teacher,legs,coefficient,projection,nullspace_scale,arm_weight,upright_confidence,
        clipped_actions=clipped,same_noisy_input=clipped,delta_scale=.01 if clipped else .05)
    return metadata

