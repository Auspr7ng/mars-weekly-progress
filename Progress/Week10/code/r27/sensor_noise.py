"""Episode-bounded bias, optional 20ms delay and nominal rehearsal rows."""
from dataclasses import dataclass
import torch
from mjlab.utils.noise.noise_cfg import NoiseModelWithAdditiveBiasCfg
from mjlab.utils.noise.noise_model import NoiseModelWithAdditiveBias

class RehearsalSensorNoise(NoiseModelWithAdditiveBias):
    def __init__(self,cfg,num_envs,device):
        super().__init__(cfg,num_envs,device)
        self.clean_count=int(num_envs*cfg.nominal_fraction)
        self.calls=0
        self.fresh=torch.ones(num_envs,device=device,dtype=torch.bool)
        self.lag=torch.zeros(num_envs,device=device,dtype=torch.bool)
        self.previous=None

    def reset(self,env_ids=None):
        # Bias noise uses operation='abs', so resets resample rather than drift.
        super().reset(env_ids)
        if hasattr(self,"fresh"):
            ids=slice(None) if env_ids is None else env_ids
            self.fresh[ids]=True
            self.lag[ids]=torch.rand_like(self.lag[ids],dtype=torch.float32)<.5
            self.lag[:self.clean_count]=False

    def __call__(self,data):
        noisy=super().__call__(data)
        self.calls+=1
        steps=self._noise_model_cfg.ramp_steps
        scale=.5+.5*min(1.,self.calls/steps) if steps else 1.
        current=data+scale*(noisy-data)
        if self.previous is None:self.previous=current.clone()
        self.previous[self.fresh]=current[self.fresh]
        out=torch.where(self.lag[:,None],self.previous,current)
        self.previous=current.clone()
        self.fresh[:]=False
        out[:self.clean_count]=data[:self.clean_count]
        return data if self._noise_model_cfg.diagnostic_bypass else out

@dataclass(kw_only=True)
class RehearsalSensorNoiseCfg(NoiseModelWithAdditiveBiasCfg,class_type=RehearsalSensorNoise):
    nominal_fraction:float=0.
    ramp_steps:int=0
    diagnostic_bypass:bool=False

