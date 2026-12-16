"""Shared NumPy/Torch term scaling and NumPy reference history builder.

Inputs are body-frame SI values, Home-relative encoder angles in the declared
22-joint order, and software state. No body translation enters this interface.
"""
import math
import numpy as np

TASK_VERSION = "sunday.week10.r27.observable.v1"
REWARD_VERSION = "r27.toe_clearance_swing_contact_stall.v1"
HISTORY = 5
TERMS = {"gyro": 3, "gravity": 3, "command": 3, "joint_pos": 22,
         "joint_vel": 22, "last_action": 22, "phase": 2, "heading": 2,
         "arm_reference": 10}
ACTOR_INPUTS = HISTORY * sum(TERMS.values())
CRITIC_INPUTS = 108
ENCODER_STEP = 2 * math.pi / 4096  # provisional nominal encoder resolution
VELOCITY_ALPHA = 0.3
VELOCITY_CLIP = 10.0

def frame_values(gyro, gravity, command, joint_pos, joint_vel, last_action,
                 phase, heading, arm_reference):
    values = dict(gyro=gyro * 0.25, gravity=gravity, command=command,
                  joint_pos=joint_pos, joint_vel=joint_vel * 0.05,
                  last_action=last_action, phase=phase, heading=heading,
                  arm_reference=arm_reference)
    for name, size in TERMS.items():
        if values[name].shape[-1] != size:
            raise ValueError(f"{name}: expected {size} channels")
    return values

class ReferenceHistory:
    """Oldest-to-newest frames within each term; reset repeats first sample."""
    def __init__(self):
        self.history = None

    def push(self, values, reset=False):
        values = {k: np.asarray(values[k], dtype=np.float32) for k in TERMS}
        if any(v.shape != (TERMS[k],) or not np.isfinite(v).all() for k, v in values.items()):
            raise ValueError("Invalid or nonfinite observable frame")
        if reset or self.history is None:
            self.history = {k: np.repeat(v[None], HISTORY, axis=0) for k, v in values.items()}
        else:
            for k, v in values.items():
                self.history[k][:-1] = self.history[k][1:]
                self.history[k][-1] = v
        return np.concatenate([self.history[k].reshape(-1) for k in TERMS])

def advance_arm_stick(offsets, rx, ry, dt, enabled=True, home=False):
    """Incremental Week6 stick semantics; neutral/disconnect holds arm pose.

    NumPy and Torch arrays both supported. Caller bounds final targets by the
    archived soft joint limits. Fingers are outside this function.
    """
    if not 0 < dt <= 0.05:
        raise ValueError("dt must be in (0, .05]")
    out = offsets.copy() if isinstance(offsets, np.ndarray) else offsets.clone()
    if not enabled:
        return out
    def axis(v):
        return 0.0 if abs(v) <= 0.24 else math.copysign((min(1.0, abs(v)) - 0.24) / 0.76, v)
    lift, spread = -axis(float(ry)), axis(float(rx))
    norm = max(1.0, math.hypot(lift, spread))
    for col, maximum, rate in ((0, .70, lift / norm), (1, .65, spread / norm)):
        value = float(out[col])
        value = max(0.0, value - .65 * dt) if home else min(maximum, max(0.0, value + rate * .65 * dt))
        out[col] = value
        out[col + 5] = -value if col == 0 else value
    return out

def migration_columns(old_joint_names, retained_joint_names):
    """Explicit R26 510 -> R27 445 term-major gather, preserving motor order."""
    old_terms = {**TERMS}
    old_terms["joint_pos"] = old_terms["joint_vel"] = len(old_joint_names)
    # R26 appends true velocity after heading and before arm references.
    ordered = list(TERMS)[:-1] + ["velocity_feedback", "arm_reference"]
    old_terms["velocity_feedback"] = 3
    indices, offset = [], 0
    for name in ordered:
        width = old_terms[name]
        if name != "velocity_feedback":
            columns = ([old_joint_names.index(n) for n in retained_joint_names]
                       if name in ("joint_pos", "joint_vel") else range(width))
            for h in range(HISTORY):
                indices.extend(offset + h * width + j for j in columns)
        offset += HISTORY * width
    if offset != 510 or len(indices) != ACTOR_INPUTS or len(set(indices)) != ACTOR_INPUTS:
        raise ValueError("Unexpected source or target observation schema")
    return indices

def contract(joint_names):
    return dict(schema=TASK_VERSION, reward_version=REWARD_VERSION, observation_dim=ACTOR_INPUTS,
                critic_dim=CRITIC_INPUTS, action_dim=22, applied_leg_outputs=12,
                external_arm_targets=10, control_hz=50, history_length=HISTORY,
                history_order="term-major; oldest to newest; repeat initial frame on reset",
                terms=[dict(name=k, per_frame=v, scale=.25 if k == "gyro" else .05 if k == "joint_vel" else 1.0) for k,v in TERMS.items()],
                joint_order=list(joint_names), raw_action_order=list(joint_names),
                arm_reference_order=[s + "_" + j for s in ("r", "l") for j in
                                     ("shoulder_roll", "shoulder_pitch", "elbow_yaw", "elbow_pitch", "wrist_yaw")],
                actor_body_linear_velocity=False, actor_unobserved_head_fingers=False,
                privileged_critic="Unchanged R26 108 channels; full simulated q/dq, true body velocity, feet and arm references; one frame",
                encoder_step_rad=ENCODER_STEP, velocity_alpha=VELOCITY_ALPHA,
                velocity_clip_rad_s=VELOCITY_CLIP, velocity_source="20 ms finite difference of quantized encoder offsets; zero at reset",
                gravity_frame="body", gyro_frame="body; rad/s before scaling",
                heading="sin/cos(command-integrated relative target yaw minus body yaw); reset zero reference",
                sensor_assumptions="Provisional simulation model; no real calibration or real-log parity claimed",
                simulation_only=True, hardware_release=False, accepted=False)

