"""R27 recovery: retain nominal gait, train strong noise, and rank both gates.

Every 100-update segment is screened on nominal and full-noise seven-pose
forward/transition suites. Audit failures drive adjustments; a poorer round
cannot overwrite the best retained candidate. No hardware access.
"""
import bootstrap
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import os
from pathlib import Path
import subprocess
import sys
from atomic_io import write_json
from r27.selection import aggregate,passes,candidate_rank,needs_audit,worst_metrics,training_parent_allowed
from r27.recovery import EXTERNAL_EXIT_CODES,resume_plan,reduced_learning_rate,learning_feedback,next_torso_scale,regression_reasons,next_reverse_scales

def now():return datetime.now(ZoneInfo("America/Indianapolis")).isoformat()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--init-from",type=Path,required=True)
    p.add_argument("--envs",type=int,default=512)
    p.add_argument("--max-rounds",type=int,default=3)
    p.add_argument("--denoise-coef",type=float,default=0.)
    p.add_argument("--denoise-from",type=Path)
    p.add_argument('--denoise-projection',choices=('uniform','foot_tangent_v15','clipped_foot_v19b'),default='uniform')
    p.add_argument('--denoise-nullspace-scale',type=float,default=1.)
    p.add_argument('--actor-update-scope',choices=('full','head_only_v16','last_block_v17','all_features_v18','foot_nullspace_v19'),default='full')
    p.add_argument('--reverse-speed-quality-scale',type=float,default=0.)
    p.add_argument('--straight-motion-quality-scale',type=float,default=0.)
    p.add_argument('--training-safety-scale',type=float,default=0.)
    p.add_argument('--training-safety-profile',choices=('foot_orientation_v18','early_all_failures_v18b'),default='foot_orientation_v18')
    p.add_argument('--moving-arm-rehearsal-fraction',type=float,default=0.)
    p.add_argument('--screen-both-arms',action='store_true',help='Screen nominal and all three noisy seeds in both arm modes at every checkpoint')
    p.add_argument('--baseline-arm-review',type=Path,help='Reuse raw complementary-arm proof from a matched checkpoint review')
    p.add_argument('--critic-learning-rate-ratio',type=float,default=1.)
    p.add_argument('--initial-reverse-scale',type=float,default=1.5)
    p.add_argument("--stability-scale",type=float,default=1.)
    p.add_argument("--baseline-prefix",type=Path,help="Reuse a complete matched screen for this exact parent checkpoint")
    p.add_argument("--start-stage",choices=('held','moving'),default='held')
    p.add_argument("--held-validation-prefix",type=Path,help="Matched full-noise held-arm forward/transition proof required to start moving")
    p.add_argument('--allow-unpassed-held-init',action='store_true',help='Train from recorded angle failures with motion, gap and collision checks intact; release gates never change')
    p.add_argument("--baseline-hard-prefix",type=Path,help="Carry the matched previously failed hard-seed audit into parent ranking")
    p.add_argument('--baseline-fresh-prefix',type=Path,help='Carry the matched fresh-seed parent audit into ranking and learning feedback')
    p.add_argument("--noise-ramp-iterations",type=int,default=200)
    p.add_argument("--lr-schedule",choices=("adaptive","fixed"),default="adaptive")
    p.add_argument("--reverse-yaw-scale",type=float,default=1.)
    p.add_argument("--turn-tracking-scale",type=float,default=0.)
    p.add_argument("--straight-path-scale",type=float,default=0.)
    p.add_argument("--long-straight-fraction",type=float,default=0.)
    p.add_argument("--foot-alignment-scale",type=float,default=0.)
    p.add_argument("--foot-gap-scale",type=float,default=0.)
    p.add_argument("--foot-sweep-scale",type=float,default=0.)
    p.add_argument("--foot-mean-scale",type=float,default=0.)
    p.add_argument("--foot-turn-scale",type=float,default=1.)
    p.add_argument("--foot-focus-fraction",type=float,default=0.)
    p.add_argument("--moving-foot-focus",action='store_true')
    p.add_argument("--trunk-upright-scale",type=float,default=0.)
    p.add_argument("--trunk-reward-profile",choices=('quadratic_v12','bounded_positive_v13','focused_positive_v14'),default='quadratic_v12')
    p.add_argument("--initial-learning-rate",type=float,default=3e-5)
    p.add_argument("--screen-trials",type=int,default=2)
    p.add_argument('--screen-extra-seeds',nargs='+',type=int,choices=(11742,22742),default=[],help='Also screen both additional full-noise seeds at every checkpoint')
    args=p.parse_args()
    require_foot=any((args.foot_alignment_scale,args.foot_gap_scale,args.foot_sweep_scale,args.foot_mean_scale))
    require_trunk=args.trunk_upright_scale>0
    from r27.foot_safety import CONTRACT as FOOT_CONTRACT
    from r27.posture import CONTRACT as TORSO_CONTRACT
    args.init_from=args.init_from.resolve()
    if args.denoise_from:args.denoise_from=args.denoise_from.resolve()
    if args.baseline_prefix:args.baseline_prefix=args.baseline_prefix.resolve()
    if args.held_validation_prefix:args.held_validation_prefix=args.held_validation_prefix.resolve()
    if args.baseline_hard_prefix:args.baseline_hard_prefix=args.baseline_hard_prefix.resolve()
    if args.baseline_fresh_prefix:args.baseline_fresh_prefix=args.baseline_fresh_prefix.resolve()
    if args.start_stage=='moving' and not args.held_validation_prefix:p.error('Starting in moving stage requires explicit held-arm validation')
    if args.moving_foot_focus and args.start_stage!='moving':p.error('Moving foot focus requires starting in moving stage')
    if not 1<=args.max_rounds<=6:p.error("max-rounds must be 1..6")
    if not 2<=args.screen_trials<=8:p.error("screen-trials must be 2..8")
    if len(set(args.screen_extra_seeds))!=len(args.screen_extra_seeds):p.error('Screen seeds must be distinct')
    if args.screen_both_arms and set(args.screen_extra_seeds)!={11742,22742}:p.error('Both-arm screening requires all three noisy seeds')
    if args.moving_arm_rehearsal_fraction and not args.screen_both_arms:p.error('Mixed arm rehearsal requires paired arm screens')
    if args.baseline_arm_review and (not args.baseline_prefix or not args.screen_both_arms or args.start_stage!='held'):p.error('Arm review reuse requires a paired held-stage baseline')
    if not 1<=args.initial_reverse_scale<=3:p.error('initial-reverse-scale must be1..3')
    week=bootstrap.WEEK
    root=week/"runs"/args.name
    root.mkdir(parents=True,exist_ok=False)
    results=week/"results"/args.name
    results.mkdir(parents=True,exist_ok=False)
    report=dict(name=args.name,pid=os.getpid(),state="initializing",started=now(),experiments=[],
        initial_checkpoint=str(args.init_from.resolve()),max_updates=600*args.max_rounds,
        max_rounds=args.max_rounds,accepted=False,simulation_only=True,
        foot_safety_required=require_foot,foot_safety_contract=FOOT_CONTRACT if require_foot else None,
        reason="Continue from the retained best simulation policy; individual reverse trials drive yaw tuning, with bounded checkpoint recovery")
    report.update(start_stage=args.start_stage,moving_foot_focus=args.moving_foot_focus,
        screen_extra_seeds=args.screen_extra_seeds,
        required_strong_noise_seeds=[9742,11742,22742],trunk_upright_required=require_trunk,
        trunk_upright_contract=TORSO_CONTRACT if require_trunk else None)
    report.update(screen_both_arms=args.screen_both_arms,moving_arm_rehearsal_fraction=args.moving_arm_rehearsal_fraction)
    def persist():
        report["updated"]=now()
        write_json(root/"supervisor_status.json",report)
        write_json(week/"config/campaign_status.json",report)
    def stopped():return (root/"STOP").exists()
    def run(script,arguments,label):
        arguments=list(map(str,arguments))
        for attempt in range(3):
            task=label+(f"_recovery{attempt}" if attempt else "")
            report["current_task"]=task
            persist()
            with (root/(task+".log")).open("w",encoding="utf-8") as f:
                completed=subprocess.run([sys.executable,"-B","-u",str(week/"code"/script),*arguments],
                    cwd=week,stdout=f,stderr=subprocess.STDOUT)
            if completed.returncode==0:
                return Path(arguments[arguments.index("--run-dir")+1]) if script=="train.py" else None
            if script!="train.py" or completed.returncode&0xffffffff not in EXTERNAL_EXIT_CODES or attempt==2:
                completed.check_returncode()
            old=Path(arguments[arguments.index("--run-dir")+1])
            plan=resume_plan(arguments,attempt+1,stopped())
            if plan is None:completed.check_returncode()
            status=read(old/"status.json")
            status.update(state="interrupted",exit_code=completed.returncode,updated=now(),recovery=plan)
            write_json(old/"status.json",status)
            report.setdefault("external_exit_recoveries",[]).append(plan)
            if plan["completed"]:
                # The atomic final checkpoint exists even though the child
                # exited before its final status write. Verify its saved step.
                import torch
                if int(torch.load(plan["checkpoint"],map_location="cpu",weights_only=False)["iter"])!=plan["target_iteration"]:
                    raise ValueError("Final checkpoint iteration mismatch")
                status.update(state="completed",checkpoint=plan["checkpoint"],iteration=plan["target_iteration"])
                write_json(old/"status.json",status)
                persist();return old
            arguments=plan["arguments"]
            active=read(week/"config/active_run.json")
            new=Path(plan["run_dir"])
            rel=str(new.relative_to(week))
            active.update(run_directory=rel,run_name=new.name,status_file=rel+"/status.json",
                metrics_file=rel+"/metrics.jsonl",requested_iterations=plan["remaining_updates"])
            write_json(week/"config/active_run.json",active)
            persist()
    def read(path):return json.loads(path.read_text())
    def evaluate(checkpoint,label,seconds=6,seed=1742,robustness=0.,random=False,moving=False):
        forward=results/(label+"_forward.json")
        transitions=results/(label+"_transitions.json")
        common=["--robustness",robustness,"--noise-profile","mixture_v2"]+(["--moving-arms"] if moving else [])+(["--require-foot-safety"] if require_foot else [])+(['--require-trunk-upright'] if require_trunk else [])
        run("evaluate.py",[checkpoint,"--trials",args.screen_trials,"--seconds",seconds,"--seed",seed,"--speeds",.06,.12,
            "--output",forward,*common,*(["--random-phase"] if random else [])],label+"_forward")
        if stopped():return None
        run("check_transitions.py",[checkpoint,"--trials",args.screen_trials,"--seed",seed+4000,"--output",transitions,*common],label+"_transitions")
        if stopped():return None
        standing=None
        if require_trunk:
            path=results/(label+'_standing.json')
            run('check_posture.py',[checkpoint,'--trials',args.screen_trials,'--seconds',20,'--commands','stop',
                '--seed',seed+8000,'--output',path,*common],label+'_standing')
            if stopped():return None
            standing=read(path)
        return aggregate(read(forward),read(transitions),standing)
    def screen(checkpoint,label,moving=False):
        report["state"]="evaluating"
        nominal=evaluate(checkpoint,label+"_nominal",seconds=20,moving=moving)
        if nominal is None or stopped():return None
        robust=evaluate(checkpoint,label+"_robust",seconds=20,seed=9742,robustness=1.,random=True,moving=moving)
        if robust is None:return None
        item=dict(checkpoint=str(Path(checkpoint).resolve()),nominal=nominal,robust=robust,
                    stage="moving" if moving else "held",forward_cap_m_s=.12)
        for seed in args.screen_extra_seeds:
            extra_label=label+f'_screen_seed{seed}'
            metrics=evaluate(checkpoint,extra_label,seconds=20,seed=seed,robustness=1.,random=True,moving=moving)
            if metrics is None:return None
            item.setdefault('validation_audits',[]).append(dict(name=f'screen_seed{seed}',seed=seed,metrics=metrics,
                robustness=1.,passed=passes(metrics),source_prefix=str(results/extra_label)))
        if args.screen_both_arms:
            other='held' if moving else 'moving'
            for seed,level in ((1742,0.),(9742,1.),(11742,1.),(22742,1.)):
                other_label=f'{label}_screen_{other}_seed{seed}'
                metrics=evaluate(checkpoint,other_label,seconds=20,seed=seed,robustness=level,random=level>0,moving=not moving)
                if metrics is None:return None
                item.setdefault('validation_audits',[]).append(dict(name=f'screen_{other}_seed{seed}',seed=seed,arm_mode=other,
                    metrics=metrics,robustness=level,passed=passes(metrics),source_prefix=str(results/other_label)))
        item["ranking"]=list(candidate_rank(item))
        return item
    def preview(item):
        write_json(week/"config/preview_policy.json",dict(**item,accepted=False,
            scope="Paired nominal/full-noise screened candidate; long/native gates required"))
    try:
        persist()
        if args.start_stage=='moving':
            if read(args.init_from.parent/'run.json')['stage']!='moving':raise ValueError('Moving continuation requires a moving-arm parent')
            pair=[]
            for kind in ('forward','transitions'):
                data=read(Path(str(args.held_validation_prefix)+f'_{kind}.json'))
                if (Path(data['checkpoint']).resolve()!=args.init_from or data.get('moving_arms',False) or
                    data.get('robustness')!=1. or data.get('noise_profile')!='mixture_v2' or data.get('diagnostic_only',False) or
                    data.get('sensor_noise_off',False) or data.get('bypass_sensor_terms')):raise ValueError('Invalid held-arm starting evidence')
                if kind=='forward' and data['seconds']<20:raise ValueError('Held starting evidence must cover20seconds')
                if require_foot and (not data.get('foot_safety_required') or data.get('foot_safety_contract')!=FOOT_CONTRACT):raise ValueError('Held starting proof lacks foot contract')
                pair.append(data)
            standing=read(Path(str(args.held_validation_prefix)+'_standing.json')) if pair[0].get('trunk_upright_required') else None
            metrics=aggregate(*pair,standing)
            if not training_parent_allowed(metrics,args.allow_unpassed_held_init):raise ValueError('Held-arm starting evidence is not permitted for this initialization')
            report['starting_held_validation']=dict(prefix=str(args.held_validation_prefix),metrics=metrics,passed=passes(metrics),
                initialization_permitted=True,unpassed_initialization_authorized=args.allow_unpassed_held_init)
            persist()
        if args.baseline_prefix:
            metrics={}
            for label,level in (("nominal",0.),("robust",1.)):
                pair=[]
                for kind in (("forward","transitions","standing") if require_trunk else ("forward","transitions")):
                    source=Path(str(args.baseline_prefix)+f"_{label}_{kind}.json")
                    data=read(source)
                    if (Path(data["checkpoint"]).resolve()!=args.init_from.resolve() or data.get("noise_profile")!="mixture_v2" or data.get("robustness")!=level or
                        data.get("diagnostic_only",False) or data.get("sensor_noise_off",False) or data.get("bypass_sensor_terms")):
                        raise ValueError("Cached parent screen does not match checkpoint/noise settings")
                    if bool(data.get("moving_arms",False))!=(args.start_stage=='moving') or (kind in ('forward','standing') and (data["seconds"]<20 or any(c["trials"]!=args.screen_trials for c in data["cases"]))):
                        raise ValueError("Cached parent must include matched stage and20-second trials")
                    if require_foot and (not data.get('foot_safety_required') or data.get('foot_safety_contract')!=FOOT_CONTRACT):
                        raise ValueError('Parent cache lacks the required foot safety evidence')
                    if require_trunk and (not data.get('trunk_upright_required') or data.get('trunk_upright_contract')!=TORSO_CONTRACT):raise ValueError('Parent cache lacks torso/standing proof')
                    write_json(results/f"parent_{label}_{kind}.json",data)
                    pair.append(data)
                metrics[label]=aggregate(*pair)
            best=dict(checkpoint=str(args.init_from.resolve()),**metrics,stage=args.start_stage,forward_cap_m_s=.12)
            best["ranking"]=list(candidate_rank(best))
            report["baseline_reused_from"]=str(args.baseline_prefix.resolve())
        else:best=screen(args.init_from.resolve(),"parent",moving=args.start_stage=='moving')
        if best is None:report["state"]="stopped";persist();return
        for label,prefix,initial_seed in (('hard',args.baseline_hard_prefix,22742),('fresh',args.baseline_fresh_prefix,11742)):
            if prefix is None:continue
            pair=[]
            for kind,seed in [('forward',initial_seed),('transitions',initial_seed+4000)]+([('standing',initial_seed+8000)] if require_trunk else []):
                data=read(Path(str(prefix)+f'_{kind}.json'))
                if (Path(data['checkpoint']).resolve()!=args.init_from or bool(data.get('moving_arms',False))!=(args.start_stage=='moving') or
                    data.get('robustness')!=1. or data.get('noise_profile')!='mixture_v2' or data.get('seed')!=seed or
                    data.get('diagnostic_only',False) or data.get('sensor_noise_off',False) or data.get('bypass_sensor_terms')):raise ValueError('Invalid '+label+'-seed parent evidence')
                if kind in ('forward','standing') and data['seconds']<20:raise ValueError('Parent proof must cover20seconds')
                if require_foot and (not data.get('foot_safety_required') or data.get('foot_safety_contract')!=FOOT_CONTRACT):raise ValueError('Parent proof lacks foot contract')
                if require_trunk and (not data.get('trunk_upright_required') or data.get('trunk_upright_contract')!=TORSO_CONTRACT):raise ValueError('Parent proof lacks torso contract')
                pair.append(data)
            metrics=aggregate(*pair)
            best.setdefault('validation_audits',[]).append(dict(name='initial_'+label+'_robust20',metrics=metrics,robustness=1.,passed=passes(metrics)))
            best['ranking']=list(candidate_rank(best))
            report['parent_'+label+'_evidence']=str(prefix)
        if args.baseline_arm_review:
            reviewed=read(args.baseline_arm_review)
            if Path(reviewed['reviewed_checkpoint']).resolve()!=args.init_from:raise ValueError('Complementary review checkpoint mismatch')
            for seed in (9742,11742,22742):
                audit=next(a for a in reviewed['matched_full_noise_audits'] if a['stage']=='moving' and a['seed']==seed)
                prefix=(week/'results'/audit['prefix']).resolve()
                if not prefix.is_relative_to((week/'results').resolve()):raise ValueError('Review evidence outside results')
                docs=[]
                for kind,expected_seed in zip(('forward','transitions','standing'),(seed,seed+4000,seed+8000)):
                    data=read(Path(str(prefix)+f'_{kind}.json'))
                    if (Path(data['checkpoint']).resolve()!=args.init_from or not data.get('moving_arms') or data['seed']!=expected_seed or
                        data.get('robustness')!=1. or data.get('noise_profile')!='mixture_v2' or data.get('diagnostic_only') or
                        data.get('sensor_noise_off') or data.get('bypass_sensor_terms')):raise ValueError('Invalid complementary-arm evidence')
                    cases=data['cases'] if 'cases' in data else [c for s in data['segments'] for c in s['cases']]
                    if any(c['trials']!=args.screen_trials for c in cases) or (kind!='transitions' and data['seconds']<20):raise ValueError('Incomplete complementary-arm proof')
                    docs.append(data)
                    write_json(results/f'parent_moving_seed{seed}_{kind}.json',data)
                metrics=aggregate(*docs)
                if require_foot and not metrics.get('foot_safety_required'):raise ValueError('Complementary proof lacks foot safety')
                if require_trunk and not metrics.get('trunk_upright_required'):raise ValueError('Complementary proof lacks torso safety')
                best.setdefault('validation_audits',[]).append(dict(name=f'initial_moving_seed{seed}',seed=seed,arm_mode='moving',
                    metrics=metrics,robustness=1.,passed=passes(metrics),source_prefix=str(prefix)))
            best['ranking']=list(candidate_rank(best));report['parent_complementary_review']=str(args.baseline_arm_review)
        report["parent_baseline"]=best
        preview(best)
        stage=args.start_stage
        stage_candidates=[best]
        audited=set()
        toe,reverse,lr=1.,args.initial_reverse_scale,args.initial_learning_rate
        for experiment_id in range(1,args.max_rounds+1):
            if stopped():report["state"]="stopped";persist();return
            experiment=dict(round=experiment_id,stage=stage,robustness=1.,nominal_fraction=.25,
                reward_profile="tracking_v2",noise_profile="mixture_v2",toe_scale=toe,reverse_scale=reverse,
                learning_rate=lr,started=now(),segments=[])
            experiment.update(denoise_coef=args.denoise_coef,denoise_from=str(args.denoise_from) if args.denoise_from else None,
                              denoise_projection=args.denoise_projection,denoise_nullspace_scale=args.denoise_nullspace_scale,
                              actor_update_scope=args.actor_update_scope,reverse_speed_quality_scale=args.reverse_speed_quality_scale,
                              straight_motion_quality_scale=args.straight_motion_quality_scale,
                              training_safety_scale=args.training_safety_scale,
                              critic_learning_rate_ratio=args.critic_learning_rate_ratio,
                              stability_scale=args.stability_scale,noise_ramp_iterations=args.noise_ramp_iterations,lr_schedule=args.lr_schedule,
                              reverse_yaw_scale=args.reverse_yaw_scale,turn_tracking_scale=args.turn_tracking_scale,
                              straight_path_scale=args.straight_path_scale,long_straight_fraction=args.long_straight_fraction,
                              foot_alignment_scale=args.foot_alignment_scale,foot_gap_scale=args.foot_gap_scale,foot_sweep_scale=args.foot_sweep_scale,
                              foot_mean_scale=args.foot_mean_scale,foot_turn_scale=args.foot_turn_scale,
                              foot_focus_fraction=args.foot_focus_fraction,
                              moving_foot_focus=args.moving_foot_focus,
                              trunk_upright_scale=args.trunk_upright_scale,
                              trunk_reward_profile=args.trunk_reward_profile,
                              screen_trials=args.screen_trials,screen_forward_seconds=20)
            experiment['screen_extra_seeds']=args.screen_extra_seeds
            experiment.update(screen_both_arms=args.screen_both_arms,
                moving_arm_rehearsal_fraction=args.moving_arm_rehearsal_fraction if stage=='held' else 0.)
            report["experiments"].append(experiment)
            # The first moving experiment starts from the validated held policy.
            parent=best["checkpoint"]
            stage_baseline=best if best["stage"]==stage else screen(parent,f"r{experiment_id}_moving_parent",moving=True)
            if stage_baseline is None:report["state"]="stopped";persist();return
            if stage_baseline["stage"]!=best["stage"]:stage_candidates=[stage_baseline]
            best=stage_baseline
            regressions=0
            nominal_regressions=0
            audit_candidate=None
            for segment in range(1,7):
                if stopped():report["state"]="stopped";persist();return
                run_dir=root/f"round{experiment_id}_segment{segment}"
                rel=str(run_dir.relative_to(week))
                write_json(week/"config/active_run.json",dict(run_directory=rel,run_name=run_dir.name,
                    status_file=rel+"/status.json",metrics_file=rel+"/metrics.jsonl",actor_inputs=445,
                    critic_inputs=108,actor_outputs=22,parallel_environments=args.envs,requested_iterations=100,
                    training_round=experiment_id,simulation_only=True))
                report["state"]="training"
                run_dir=run("train.py",["--run-dir",run_dir,"--init-from" if segment==1 else "--resume",parent,
                    "--envs",args.envs,"--iterations",100,"--seed",2847+experiment_id,"--stage",stage,
                    "--robustness",1.,"--reward-profile","tracking_v2","--noise-profile","mixture_v2",
                    "--nominal-fraction",.25,"--noise-ramp-iterations",args.noise_ramp_iterations,"--learning-rate",lr,"--lr-schedule",args.lr_schedule,
                    "--toe-scale",toe,"--reverse-scale",reverse,"--stability-scale",args.stability_scale,
                    "--reverse-yaw-scale",args.reverse_yaw_scale,
                    "--turn-tracking-scale",args.turn_tracking_scale,
                    "--straight-path-scale",args.straight_path_scale,
                    "--long-straight-fraction",args.long_straight_fraction,
                    "--foot-alignment-scale",args.foot_alignment_scale,"--foot-gap-scale",args.foot_gap_scale,"--foot-sweep-scale",args.foot_sweep_scale,
                    "--foot-mean-scale",args.foot_mean_scale,"--foot-turn-scale",args.foot_turn_scale,
                    "--foot-focus-fraction",args.foot_focus_fraction,
                    *(['--moving-foot-focus'] if args.moving_foot_focus else []),
                    '--trunk-upright-scale',args.trunk_upright_scale,
                    '--trunk-reward-profile',args.trunk_reward_profile,
                    '--denoise-projection',args.denoise_projection,'--denoise-nullspace-scale',args.denoise_nullspace_scale,
                    '--actor-update-scope',args.actor_update_scope,'--reverse-speed-quality-scale',args.reverse_speed_quality_scale,
                    '--straight-motion-quality-scale',args.straight_motion_quality_scale,
                    '--training-safety-scale',args.training_safety_scale,
                    '--training-safety-profile',args.training_safety_profile,
                    '--moving-arm-rehearsal-fraction',args.moving_arm_rehearsal_fraction if stage=='held' else 0.,
                    '--critic-learning-rate-ratio',args.critic_learning_rate_ratio,
                    "--denoise-coef",args.denoise_coef,*(["--denoise-from",args.denoise_from] if args.denoise_from else [])],f"r{experiment_id}_s{segment}_train")
                status=read(run_dir/"status.json")
                if status["state"]!="completed" or stopped():
                    report["state"]="stopped" if stopped() else status["state"]
                    persist();return
                parent=status["checkpoint"]
                item=screen(parent,f"r{experiment_id}_checkpoint{status['iteration']}",moving=stage=="moving")
                if item is None:report["state"]="stopped";persist();return
                experiment["segments"].append(item)
                stage_candidates.append(item)
                previous_best=best
                best=max(stage_candidates,key=candidate_rank)
                best["ranking"]=list(candidate_rank(best))
                preview(best)
                # Nominal success must not conceal repeated full-noise decline.
                item['regression_reasons']=regression_reasons(item,previous_best)
                regressions=regressions+1 if item['regression_reasons'] else 0
                nominal_regressions=nominal_regressions+1 if min(item['nominal']['walking_fraction'],item['nominal']['transition_fraction'])<.95 else 0
                report["best"]=best
                persist()
                # Audit the newly screened checkpoint. A known failed older
                # checkpoint must never stop training or repeat its audits.
                if needs_audit(item,audited):audit_candidate=item;break
                if regressions>=2:
                    experiment["early_stop_reason"]="Two successive paired-screen regressions; restart from best with lower learning rate"
                    break
            audits=[]
            if audit_candidate is not None:
                for label,seconds,seed,robustness,random in (("long12",12,2742,0.,False),
                    ("random12",12,3742,0.,True),("long20",20,6742,0.,False),
                    ("fresh_robust20",20,11742,1.,True),("hard_robust20",20,22742,1.,True)):
                    screened=next((a for a in audit_candidate.get('validation_audits',[]) if a.get('seed')==seed and a.get('passed')),None) if robustness==1. else None
                    if screened:
                        metrics=screened['metrics']
                        for kind in ('forward','transitions','standing') if require_trunk else ('forward','transitions'):
                            write_json(results/f'r{experiment_id}_{label}_{kind}.json',read(Path(screened['source_prefix']+'_'+kind+'.json')))
                    else:
                        metrics=evaluate(audit_candidate["checkpoint"],f"r{experiment_id}_{label}",seconds,seed,robustness,random,stage=="moving")
                    if metrics is None:report["state"]="stopped";persist();return
                    audits.append(dict(name=label,metrics=metrics,robustness=robustness,passed=passes(metrics)))
                    experiment["audits"]=audits;persist()
                native=results/f"r{experiment_id}_native.json"
                run("check_native.py",[audit_candidate["checkpoint"],"--seconds",8,"--speeds",.06,.12,"--poses",
                    "home","lift","spread","lift_spread","full_lift","full_spread","asymmetric","--output",native,
                    *(["--require-foot-safety"] if require_foot else []),*(['--require-trunk-upright'] if require_trunk else [])],
                    f"r{experiment_id}_native")
                native_report=read(native)
                experiment["native_passed"]=all(c.get("all_gates_pass",False) if require_foot or require_trunk else c["exploratory_walking_pass"] for c in native_report["cases"])
                if require_foot and (not native_report.get('foot_safety_required') or native_report.get('foot_safety_contract')!=FOOT_CONTRACT):
                    experiment['native_passed']=False
                if require_trunk and (not native_report.get('trunk_upright_required') or native_report.get('trunk_upright_contract')!=TORSO_CONTRACT):
                    experiment['native_passed']=False
                if stage=='moving' and experiment['native_passed'] and all(a['passed'] for a in audits):
                    for label,seed,level in (('final_held_nominal',1742,0.),('final_held_robust',9742,1.),('final_held_fresh',11742,1.),('final_held_hard',22742,1.)):
                        metrics=evaluate(audit_candidate['checkpoint'],f'r{experiment_id}_{label}',20,seed,level,True,False)
                        if metrics is None:report['state']='stopped';persist();return
                        audits.append(dict(name=label,metrics=metrics,robustness=level,passed=passes(metrics)))
                        experiment['audits']=audits;persist()
                audit_candidate.update(validation_audits=audits,native_passed=experiment["native_passed"])
                audit_candidate["ranking"]=list(candidate_rank(audit_candidate))
                audited.add((audit_candidate["checkpoint"],stage))
                experiment["audited_candidate"]=audit_candidate
                best=max(stage_candidates,key=candidate_rank)
            passed=bool(audits) and all(a["passed"] for a in audits) and experiment.get("native_passed",False)
            if passed:best=audit_candidate
            best["ranking"]=list(candidate_rank(best))
            report["best"]=best
            preview(best)
            experiment.update(best=best,passed=passed,finished=now())
            if passed:
                selection=dict(**best,simulation_stage_passed=True,foot_safety_required=require_foot,
                    foot_safety_contract=FOOT_CONTRACT if require_foot else None,
                    trunk_upright_required=require_trunk,trunk_upright_contract=TORSO_CONTRACT if require_trunk else None,
                    accepted=False,hardware_release=False,validation_directory=str(results))
                if stage=="moving":
                    write_json(week/"config/selected_policy.json",selection)
                    report["state"]="low_speed_simulation_gates_passed";persist();return
                write_json(week/"config/held_policy.json",selection)
                stage="moving"
                if args.trunk_reward_profile=='focused_positive_v14' and args.foot_focus_fraction:
                    args.moving_foot_focus=True
            else:
                evidence=learning_feedback(best,item,audits)
                args.reverse_yaw_scale,args.straight_motion_quality_scale,reverse,args.reverse_speed_quality_scale=next_reverse_scales(
                    evidence,args.reverse_yaw_scale,args.straight_motion_quality_scale,reverse,args.reverse_speed_quality_scale)
                if evidence["turn_fraction"]<.99999:
                    args.turn_tracking_scale=min(3.,max(.5,args.turn_tracking_scale*1.5))
                if evidence["stop_fraction"]<.99999:
                    args.stability_scale=min(3.,args.stability_scale*1.15)
                if evidence["walking_fraction"]<.99999 and evidence.get("max_lateral_drift_m",0.)>=.15:
                    args.straight_path_scale=min(3.,max(.5,args.straight_path_scale*1.25))
                if require_foot:
                    if args.foot_mean_scale:
                        if evidence['foot_straight_worst_mean_inward_deg']>3. or evidence['foot_maximum_inward_deg']>8.:
                            args.foot_alignment_scale=min(4.,args.foot_alignment_scale*1.2)
                        if evidence['foot_turn_worst_mean_inward_deg']>3.:args.foot_turn_scale=min(4.,args.foot_turn_scale*1.25)
                        if evidence['foot_stop_worst_mean_inward_deg']>3.:args.foot_mean_scale=min(4.,args.foot_mean_scale*1.15)
                    elif evidence['foot_worst_mean_inward_deg']>3. or evidence['foot_maximum_inward_deg']>8.:
                        args.foot_alignment_scale=min(4.,args.foot_alignment_scale*1.25)
                    if evidence['foot_minimum_gap_m']<.020:args.foot_gap_scale=min(4.,args.foot_gap_scale*1.25)
                    if evidence['foot_contact_steps'] or evidence['foot_crossing_steps']:
                        args.foot_sweep_scale=min(4.,args.foot_sweep_scale*1.3)
                if best["nominal"]["walking_fraction"]<.95:toe=max(.5,toe*.75)
                elif evidence["scrape_fraction"]>.05 or evidence["stall_fraction"]>.02:toe=min(2.,toe*1.25)
                if regressions>=2:lr=reduced_learning_rate(lr,require_foot)
                if require_trunk:
                    current=worst_metrics(item['nominal'],[dict(metrics=item['robust']),*item.get('validation_audits',[]),*audits])
                    args.trunk_upright_scale=next_torso_scale(args.trunk_upright_scale,current,nominal_regressions,guarded=args.denoise_projection=='foot_tangent_v15' or args.actor_update_scope!='full')
                report["next_decision"]=dict(action="Retain best and continue from full-noise failures",
                    feedback_checkpoint=item['checkpoint'],retained_checkpoint=best['checkpoint'],
                    straight_motion_quality_scale=args.straight_motion_quality_scale,reverse_speed_quality_scale=args.reverse_speed_quality_scale,
                    worst_evidence=evidence,toe_scale=toe,reverse_scale=reverse,learning_rate=lr,reverse_yaw_scale=args.reverse_yaw_scale,
                    turn_tracking_scale=args.turn_tracking_scale,stability_scale=args.stability_scale,
                    straight_path_scale=args.straight_path_scale,foot_alignment_scale=args.foot_alignment_scale,
                    foot_gap_scale=args.foot_gap_scale,foot_sweep_scale=args.foot_sweep_scale,foot_mean_scale=args.foot_mean_scale,foot_turn_scale=args.foot_turn_scale,
                    foot_focus_fraction=args.foot_focus_fraction,trunk_upright_scale=args.trunk_upright_scale,trunk_reward_profile=args.trunk_reward_profile)
            persist()
        report["state"]="bounded_recovery_finished_review_required"
        persist()
    except BaseException as exc:
        report.update(state="failed",error=repr(exc));persist();raise

if __name__=="__main__":main()
