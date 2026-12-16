"""Independent CPU MuJoCo observation path using the shared 445-input builder."""
import numpy as np
from sunday_locomotion.native_observations import NativeHistory
from .interface import ReferenceHistory, frame_values, ENCODER_STEP, VELOCITY_ALPHA, VELOCITY_CLIP

class NativeR27History(NativeHistory):
    def __init__(self,model,default,names,action_names,revision=27,reference_provider=None):
        super().__init__(model,default,names,22,revision)
        self.velocity_feedback=False
        self.encoder_columns=[names.index(n) for n in action_names]
        self.observable_history=ReferenceHistory()
        self.previous_q=None
        self.encoder_velocity=np.zeros(22,dtype=np.float32)
        self.reference_provider=reference_provider or (lambda:np.zeros(10,dtype=np.float32))

    def next_phase(self,command):
        from sunday_locomotion.cadence import native_period
        faster=np.clip((command[0]-.15)/.05,0,1)
        period=native_period(command)-np.float32(.15*faster)
        return np.float32((self.gait_phase+np.float32(.02)/period)%np.float32(1.))

    def push(self,data,command,last,step,target_yaw=0.):
        # Parent supplies IMU/oscillator/relative-heading conventions only.
        # Its privileged translational velocity is neither requested nor used.
        super().push(data,command,last,step,target_yaw)
        current=[h[-1] for h in self.history]
        q=np.round(current[3][self.encoder_columns]/ENCODER_STEP)*ENCODER_STEP
        if self.previous_q is not None:
            raw=np.clip((q-self.previous_q)/.02,-VELOCITY_CLIP,VELOCITY_CLIP)
            self.encoder_velocity=(1-VELOCITY_ALPHA)*self.encoder_velocity+VELOCITY_ALPHA*raw
        self.previous_q=q.copy()
        values=frame_values(current[0]/.25,current[1],current[2],q,self.encoder_velocity,
                            np.asarray(last,dtype=np.float32),current[6],current[7],
                            np.asarray(self.reference_provider(),dtype=np.float32))
        return self.observable_history.push(values)

