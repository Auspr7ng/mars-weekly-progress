"""Resume a bounded segment after a known external Windows process exit."""
import json
from pathlib import Path
import re

EXTERNAL_EXIT_CODES = {0x40010004, 0xC000013A}

def next_reverse_scales(evidence,yaw,quality,reverse,speed):
    if evidence['reverse_fraction']<.99999:
        yaw_bad=evidence.get('reverse_yaw_fraction',float(evidence.get('reverse_worst_trial_abs_yaw_rad_s',0.)<=.08))<.99999
        speed_bad=evidence.get('reverse_speed_fraction',float(yaw_bad))<.99999
        if yaw_bad:
            yaw=min(3.,yaw*1.25)
            if quality:quality=min(2.,quality*1.2)
        if speed_bad:
            reverse=min(3.,reverse*1.25)
            if speed:speed=min(20.,speed*1.15)
    return yaw,quality,reverse,speed

def reduced_learning_rate(current,foot_safety=False):
    floor=min(current,3e-6 if foot_safety else 1e-5)
    return max(floor,current*.7)

def resume_plan(arguments, attempt, campaign_stopped=False):
    """Keep the original final update and all settings; never resume a STOP."""
    argv = list(map(str, arguments))
    old = Path(argv[argv.index("--run-dir") + 1])
    if campaign_stopped or (old / "STOP").exists():
        return None
    status = json.loads((old / "status.json").read_text())
    if status.get("state") in ("stopped", "failed"):
        return None
    target = status["first_iteration"] + int(argv[argv.index("--iterations") + 1]) - 1
    checkpoints = [(int(m[1]), p) for p in old.glob("model_*.pt")
                   if (m := re.fullmatch(r"model_(\d+)\.pt", p.name)) and p.stat().st_size > 0]
    checkpoints = [(i, p) for i, p in checkpoints if i <= target]
    if not checkpoints:
        return None
    iteration, checkpoint = max(checkpoints)
    result = dict(previous_run=str(old), checkpoint=str(checkpoint), target_iteration=target,
                  remaining_updates=target-iteration, attempt=attempt)
    if iteration == target:
        result.update(completed=True, run_dir=str(old), arguments=argv)
        return result
    new = old.with_name(old.name + f"_recovery{attempt}")
    if new.exists():
        raise FileExistsError(new)
    argv[argv.index("--run-dir") + 1] = str(new)
    argv[argv.index("--iterations") + 1] = str(target-iteration)
    init = "--resume" if "--resume" in argv else "--init-from"
    index = argv.index(init)
    argv[index:index+2] = ["--resume", str(checkpoint)]
    result.update(completed=False, run_dir=str(new), arguments=argv)
    return result
def learning_feedback(best,latest,audits):
    """Tune from the latest attempt while retaining known extra-seed failures."""
    from .selection import worst_metrics
    return worst_metrics(latest['nominal'],[dict(metrics=latest['robust']),
        *latest.get('validation_audits',[]),*best.get('validation_audits',[]),*audits])


def regression_reasons(latest,reference):
    """Compare paired screens with the retained policy, including strong noise.

    Allow one sequence-sized motion fluctuation while learning from an
    imperfect parent. Loss of survival or a passing foot gate still counts.
    Two successive regressing screens trigger the supervisor's bounded reset.
    """
    from .selection import worst_metrics
    def combined(item,level):
        return worst_metrics(item[level],[a for a in item.get('validation_audits',[]) if (a.get('robustness',1.)>0)==(level=='robust')])
    reasons=[]
    nominal=combined(latest,'nominal')
    if min(nominal['walking_fraction'],nominal['transition_fraction'])<.95:
        reasons.append('nominal gait below95percent')
    current,previous=combined(latest,'robust'),combined(reference,'robust')
    if current['survival_fraction']+1e-6<previous['survival_fraction']:
        reasons.append('strong-noise survival decreased')
    def motion(m):
        return min(m['walking_fraction'],m['transition_fraction'],m.get('standing_motion_fraction',1.))
    if motion(current)+1e-6<min(.95,max(0.,motion(previous)-.04)):
        reasons.append('strong-noise motion decreased by more than4percent')
    for level in ('nominal','robust'):
        current,previous=combined(latest,level),combined(reference,level)
        if previous.get('foot_safety_required') and previous.get('foot_safety_fraction',0.)>=.99999 and current.get('foot_safety_fraction',0.)<.99999:
            reasons.append(level+' lost passing foot-safety gate')
    return reasons


def next_torso_scale(scale,latest,regressions,guarded=False):
    if not guarded:return min(4.,scale*1.25) if latest['torso_safety_fraction']<.99999 else scale
    if regressions>=2:return max(.8,scale*.8)
    motion=min(latest[k] for k in ('walking_fraction','survival_fraction','transition_fraction'))>=.99999 and latest.get('standing_motion_fraction',1.)>=.99999
    feet=(latest.get('foot_safety_fraction',0.)>=.99999 and latest.get('foot_minimum_gap_m',0.)>=.020 and
        latest.get('foot_worst_mean_inward_deg',99.)<=3. and latest.get('foot_maximum_inward_deg',99.)<=8. and
        latest.get('foot_contact_steps',1)==0 and latest.get('foot_crossing_steps',1)==0)
    return min(4.,scale*1.25) if motion and feet and latest['torso_safety_fraction']<.99999 else scale

