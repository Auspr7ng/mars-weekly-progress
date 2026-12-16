"""Fit new reward values faster without increasing the actor's update rate."""


def configure(runner,critic_ratio):
    if not 1<=critic_ratio<=30:raise ValueError('Critic learning-rate ratio must be1..30')
    if critic_ratio==1:return
    alg=runner.alg
    if alg.schedule!='fixed':raise ValueError('Separate critic rate requires the pinned fixed scheduler')
    old=alg.optimizer
    if old.state:raise ValueError('Configure optimizer groups before checkpoint loading')
    defaults=dict(old.defaults);defaults['lr']=alg.learning_rate
    alg.optimizer=type(old)([
        dict(params=list(alg.actor.parameters()),lr=alg.learning_rate),
        dict(params=list(alg.critic.parameters()),lr=alg.learning_rate*critic_ratio)],**defaults)
