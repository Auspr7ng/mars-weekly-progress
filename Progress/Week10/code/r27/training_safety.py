"""Training-only terminal safety costs; formal evaluation keeps its own gates."""
import torch
from . import foot_safety,posture

VERSION='r27.training_safety_terminal.v18'
PROFILES=('foot_orientation_v18','early_all_failures_v18b')
BASE_FAILURES=('tilt','height','ground','self','nonfinite')


def failure_values(separation,inward,contact,crossing,pitch,age,orientation_warmup_s=1.4):
    foot=(~torch.isfinite(separation))|(separation<.020)|contact|crossing
    settled=age>=orientation_warmup_s
    orientation=(~torch.isfinite(pitch))|(~torch.isfinite(inward)).any(1)|(inward.amax(1)>8.)|(pitch< -6.)|(pitch>8.)
    return foot|(settled&orientation)


def failure(env):
    separation,inward,contact,crossing=foot_safety.values(env)
    warmup=.2 if env.cfg.r27_training_safety_profile=='early_all_failures_v18b' else 1.4
    return failure_values(separation,inward,contact,crossing,posture.pitch_degrees(env),env.episode_length_buf*env.step_dt,warmup)


def penalty_rate(env):
    # RewardManager multiplies by step_dt: the episode event costs40, not0.8.
    failed=failure(env)
    if env.cfg.r27_training_safety_profile=='early_all_failures_v18b':
        # Rewards run after every termination has been computed. Include the
        # original fall/contact failures, including during orientation warmup.
        # Time limits and arena boundaries are deliberately not failure events.
        for name in BASE_FAILURES:failed=failed|env.termination_manager.get_term(name)
    return failed.float()/env.step_dt


def contract(scale,profile='foot_orientation_v18'):
    if profile not in PROFILES:raise ValueError('Unknown training safety profile')
    return dict(version=VERSION if profile=='foot_orientation_v18' else 'r27.training_all_failure_terminal.v18b',
        profile=profile,original_failure_terms=list(BASE_FAILURES) if profile=='early_all_failures_v18b' else [],
        training_only=True,minimum_gap_m=.020,zero_contact_crossing=True,
        maximum_inward_deg=8.,maximum_rearward_deg=6.,maximum_forward_deg=8.,orientation_warmup_s=.2 if profile=='early_all_failures_v18b' else 1.4,
        terminal_cost=40.*scale,time_out=False,evaluation_thresholds_changed=False)
