"""Only IMU-like channels, 22 encoders and software state enter the actor."""
import torch
from mjlab.envs import mdp as basic
from sunday_locomotion import mdp as base
from .interface import frame_values, ENCODER_STEP, VELOCITY_ALPHA, VELOCITY_CLIP

class EncoderObserver:
    def __init__(self, env):
        self.ids = env.action_manager.get_term("residual").ids
        self.previous = torch.zeros(env.num_envs, 22, device=env.device)
        self.velocity = torch.zeros_like(self.previous)
        self.episodes = torch.full((env.num_envs,), -1, device=env.device)
        self.key = None
        self.values = None

    def read(self, env):
        key = (env.common_step_counter, env.episode_length_buf._version)
        if key != self.key:
            data = env.scene["robot"].data
            q = data.joint_pos[:, self.ids] - data.default_joint_pos[:, self.ids]
            q = torch.round(q / ENCODER_STEP) * ENCODER_STEP
            reset = (env.episode_length_buf < self.episodes) | (self.episodes < 0) | (env.episode_length_buf == 0)
            advanced = env.episode_length_buf > self.episodes
            raw = ((q - self.previous) / env.step_dt).clamp(-VELOCITY_CLIP, VELOCITY_CLIP)
            filtered = (1 - VELOCITY_ALPHA) * self.velocity + VELOCITY_ALPHA * raw
            self.velocity = torch.where(advanced[:, None], filtered, self.velocity)
            self.velocity[reset] = 0
            self.previous.copy_(q)
            self.episodes.copy_(env.episode_length_buf)
            self.values = frame_values(basic.base_ang_vel(env), basic.projected_gravity(env),
                base.command(env), q, self.velocity, basic.last_action(env), base.phase(env),
                base.heading(env), env.command_manager.get_command("arms"))
            self.key = key
        return self.values

def term(env, name):
    if not hasattr(env, "_r27_encoder"):
        env._r27_encoder = EncoderObserver(env)
    return env._r27_encoder.read(env)[name]

