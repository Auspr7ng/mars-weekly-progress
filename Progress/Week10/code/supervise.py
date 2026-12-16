"""Bounded autonomous R27 train/evaluate/continue loop. No robot access.

Runs up to four 800-update experiments in 200-update segments. Fixed screening
seeds guide selection; separate long/random/stronger-noise/native checks decide
whether to progress from held low speed to moving arms and then 0.20 m/s.
"""
import bootstrap
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo
from atomic_io import write_json
from r27.selection import worst_metrics

def now():return datetime.now(ZoneInfo("America/Indianapolis")).isoformat()

def summary(forward,transitions):
    cases=forward["cases"]
    total=sum(c["trials"] for c in cases)
    walking=sum(c["walking_fraction"]*c["trials"] for c in cases)
    survived=sum(c["survival_fraction"]*c["trials"] for c in cases)
    reverse=next(s for s in transitions["segments"] if s["name"]=="reverse")
    reverse_pass=sum(c["pass_count"] for c in reverse["cases"])
    scrape=sum(c["scheduled_swing_scrape_fraction"] for c in cases)/len(cases)
    stall=sum(c["scheduled_swing_stall_fraction"] for c in cases)/len(cases)
    sequence=transitions["all_segment_passes"]/transitions["total_trials"]
    return dict(walking_fraction=walking/total,survival_fraction=survived/total,
        transition_fraction=sequence,reverse_fraction=reverse_pass/transitions["total_trials"],
        scrape_fraction=scrape,stall_fraction=stall,
        score=3*walking/total+2*sequence+survived/total-scrape-stall)

def passes(metrics):
    return metrics["walking_fraction"]>=.99999 and metrics["transition_fraction"]>=.99999 and metrics["scrape_fraction"]<=.05 and metrics["stall_fraction"]<=.02

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--max-rounds",type=int,default=4)
    p.add_argument("--envs",type=int,default=512)
    args=p.parse_args()
    if not 1<=args.max_rounds<=6:p.error("max-rounds must be 1..6")
    week=bootstrap.WEEK
    campaign=week/"runs"/args.name
    campaign.mkdir(parents=True,exist_ok=False)
    report=dict(name=args.name,pid=os.getpid(),state="starting",started=now(),max_rounds=args.max_rounds,
                max_updates=args.max_rounds*800,experiments=[],accepted=False,simulation_only=True)
    config=week/"config"
    config.mkdir(exist_ok=True)
    results=week/"results"/args.name
    results.mkdir(parents=True,exist_ok=False)
    def persist():
        report["updated"]=now()
        write_json(campaign/"supervisor_status.json",report)
        write_json(config/"campaign_status.json",report)
    def stopped():return (campaign/"STOP").exists()
    def run(script,argv,label):
        report["current_task"]=label
        persist()
        with (campaign/f"{label}.log").open("w",encoding="utf-8") as log:
            subprocess.run([sys.executable,"-B","-u",str(week/"code"/script),*map(str,argv)],
                           cwd=week,stdout=log,stderr=subprocess.STDOUT,check=True)
    def read(path):return json.loads(path.read_text())
    def evaluate(checkpoint,label,seconds=6,trials=2,seed=1742,random=False,robustness=0.,moving=False):
        f=results/f"{label}_forward.json"
        t=results/f"{label}_transitions.json"
        speeds=[.06,.12] if cap<=.12 else [.06,.12,.20]
        options=(["--moving-arms"] if moving else [])+["--robustness",robustness]
        run("evaluate.py",[checkpoint,"--trials",trials,"--seconds",seconds,"--seed",seed,
            "--speeds",*speeds,"--output",f,*options,*( ["--random-phase"] if random else [])],label+"_forward")
        run("check_transitions.py",[checkpoint,"--trials",trials,"--seed",seed+4000,"--output",t,*options],label+"_transitions")
        return summary(read(f),read(t))
    best=None
    stage,cap,toe,reverse="held",.12,1.,1.
    try:
        persist()
        for round_index in range(1,args.max_rounds+1):
            experiment=dict(round=round_index,stage=stage,forward_cap_m_s=cap,toe_scale=toe,
                            reverse_scale=reverse,segments=[],started=now())
            report["experiments"].append(experiment)
            parent=best["checkpoint"] if best else None
            round_best=None
            for block in range(4):
                if stopped():
                    report["state"]="stopped";persist();return
                run_dir=campaign/f"round{round_index}_segment{block+1}"
                relative=str(run_dir.relative_to(week))
                write_json(config/"active_run.json",dict(run_directory=relative,run_name=run_dir.name,
                    status_file=relative+"/status.json",metrics_file=relative+"/metrics.jsonl",
                    actor_inputs=445,critic_inputs=108,actor_outputs=22,parallel_environments=args.envs,
                    requested_iterations=200,simulation_only=True,training_round=round_index))
                init=(["--resume",parent] if block else ["--init-from",parent]) if parent else []
                report["state"]="training"
                run("train.py",["--run-dir",run_dir,"--envs",args.envs,"--iterations",200,
                    "--seed",2747+round_index,"--stage",stage,"--forward-cap",cap,"--robustness",.5,
                    "--toe-scale",toe,"--reverse-scale",reverse,*init],f"r{round_index}_b{block+1}_train")
                state=read(run_dir/"status.json")
                if state["state"]!="completed":
                    report["state"]=state["state"];persist();return
                parent=state["checkpoint"]
                if stopped():report["state"]="stopped";persist();return
                report["state"]="evaluating"
                label=f"r{round_index}_checkpoint{state['iteration']}"
                metrics=evaluate(parent,label,moving=stage=="moving")
                item=dict(checkpoint=parent,metrics=metrics,stage=stage,forward_cap_m_s=cap,
                          toe_scale=toe,reverse_scale=reverse,iteration=state["iteration"])
                experiment["segments"].append(item)
                if round_best is None or metrics["score"]>round_best["metrics"]["score"]:
                    round_best=item
                # Preview candidates remain explicitly unaccepted.
                if best is None or metrics["score"]>best["metrics"]["score"] or stage!=best["stage"]:
                    best=item
                    write_json(config/"preview_policy.json",dict(**item,accepted=False,scope="Screened experimental preview; extended gates pending"))
                persist()
            best=round_best
            candidate=best["checkpoint"]
            experiment["best"]=best
            audits=[]
            if passes(best["metrics"]):
                for label,seconds,seed,random,robust in (("extended12",12,2742,False,0.),
                    ("random12",12,3742,True,0.),("holdout20",20,6742,False,0.),
                    ("robust_holdout12",12,9742,True,1.)):
                    metrics=evaluate(candidate,f"r{round_index}_{label}",seconds,2,seed,random,robust,stage=="moving")
                    audits.append(dict(name=label,metrics=metrics,passed=passes(metrics)))
                    experiment["audits"]=audits;persist()
                native=results/f"r{round_index}_native.json"
                run("check_native.py",[candidate,"--seconds",8,"--speeds",.06,.12,
                    "--poses","home","lift","spread","lift_spread","full_lift","full_spread","asymmetric",
                    "--output",native],f"r{round_index}_native")
                experiment["native_passed"]=all(c["exploratory_walking_pass"] for c in read(native)["cases"])
            passed=bool(audits) and all(x["passed"] for x in audits) and experiment.get("native_passed",False)
            experiment["passed"]=passed
            experiment["finished"]=now()
            if passed:
                write_json(config/"selected_policy.json",dict(**best,accepted=False,simulation_stage_passed=True,
                    validation_directory=str(results),hardware_release=False))
                if stage=="moving" and cap>=.20:
                    report["state"]="simulation_gates_passed";report["best"]=best;persist();return
                if stage=="held":stage="moving"
                else:cap=.20
                report["next_decision"]="Progress to moving-arm training" if stage=="moving" and cap==.12 else "Progress to fast command curriculum"
            else:
                metrics=worst_metrics(best["metrics"],audits)
                if metrics["reverse_fraction"]<.99999:reverse=min(3.,reverse*1.5)
                if metrics["walking_fraction"]<.95:toe=max(.25,toe*.75)
                elif metrics["scrape_fraction"]>.05 or metrics["stall_fraction"]>.02:toe=min(3.,toe*1.25)
                report["next_decision"]=dict(action="Continue RL from best checkpoint; preserve gates",toe_scale=toe,reverse_scale=reverse)
            persist()
        report["state"]="bounded_run_finished_review_required"
        report["best"]=best
        persist()
    except BaseException as exc:
        report.update(state="failed",error=repr(exc))
        persist()
        raise

if __name__=="__main__":main()
