"""Training-only rehearsal of observed foot failures; no extra actor channels."""
import torch


def moving_focus_requests(request,cycle,bank):
    """Rehearse a slewed arm return during right turns, without joint writes."""
    result=request.clone()
    turning=cycle.mask&((cycle.stage==0)|(cycle.stage==4))
    preparing=cycle.mask&((cycle.stage==3)|(cycle.stage==9))
    result[turning]=bank[cycle.pose[turning]]
    result[preparing]=bank[(cycle.pose[preparing]+1)%len(bank)]
    return result


class FootFocusCycle:
    """Keep a selected pose for a held-arm episode and vary motion durations."""
    def __init__(self,n,device):
        self.mask=torch.zeros(n,device=device,dtype=torch.bool)
        self.pose=torch.zeros(n,device=device,dtype=torch.long)
        self.stage=torch.zeros_like(self.pose)
        self.visits=torch.zeros(10,device=device,dtype=torch.long)

    def resample(self,ids,at_reset,target,time_left,fraction,cap,posture_focus=False):
        reset_ids=ids[at_reset]
        self.mask[reset_ids]=torch.rand(len(reset_ids),device=ids.device)<fraction
        draw=torch.rand(len(reset_ids),device=ids.device)
        self.pose[reset_ids]=torch.where(draw<.60,0,torch.where(draw<.80,3,torch.where(draw<.90,2,6)))
        if posture_focus:
            weights=torch.tensor([.30,.10,.10,.10,.20,.10,.10],device=ids.device)
            self.pose[reset_ids]=torch.multinomial(weights,len(reset_ids),replacement=True) if len(reset_ids) else self.pose[reset_ids]
        starts=ids.new_tensor([0,1,2,3,6,9] if posture_focus else [0,2,6])
        self.stage[reset_ids]=starts[torch.randint(len(starts),(len(reset_ids),),device=ids.device)]
        continuing=ids[(~at_reset)&self.mask[ids]]
        self.stage[continuing]=(self.stage[continuing]+1)%10
        chosen=ids[self.mask[ids]]
        stage=self.stage[chosen]
        self.visits+=torch.bincount(stage,minlength=10)
        target[chosen]=0.
        right=(stage==0)|(stage==4)
        left=stage==8
        rate=torch.where(torch.rand(len(chosen),device=ids.device)<.5,.12,.20)
        target[chosen,2]=torch.where(right,-rate,torch.where(left,rate,0.))
        speed=torch.where(torch.rand(len(chosen),device=ids.device)<.5,min(.06,cap),cap)
        target[chosen,0]=torch.where(stage==2,speed,torch.where(stage==6,-.04,0.))
        stopped=stage%2==1
        time_left[chosen]=torch.where(stopped,2.+2.*torch.rand(len(chosen),device=ids.device),
            4.+3.*torch.rand(len(chosen),device=ids.device))
        if posture_focus:
            startup=chosen[at_reset[self.mask[ids]]&stopped]
            time_left[startup]=4.+2.*torch.rand(len(startup),device=ids.device)

