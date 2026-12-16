"""Continue this training task by opening Viser only after validated selection."""
import bootstrap
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from atomic_io import write_json

def server_matches_delivery(info,checkpoint,launch_id):
    # Windows venv redirectors can have a different PID from the Python
    # server. A per-launch ID identifies readiness without relying on that PID.
    return bool(launch_id and info.get("launch_id")==launch_id and info.get("checkpoint") and
                Path(info["checkpoint"]).resolve()==Path(checkpoint).resolve())

def main():
    week=bootstrap.WEEK
    status_path=week/"config/viser_delivery_status.json"
    state=dict(state="waiting_for_validated_policy",pid=os.getpid(),simulation_only=True)
    def persist():
        state["updated"]=datetime.now(ZoneInfo("America/Indianapolis")).isoformat()
        write_json(status_path,state)
    persist()
    while True:
        selected=week/"config/selected_policy.json"
        try:selection=json.loads(selected.read_text()) if selected.exists() else {}
        except (OSError,ValueError):selection={}
        if selection.get("simulation_stage_passed"):
            checkpoint=Path(selection["checkpoint"])
            # A selected model must carry successful audit evidence, including
            # strong noise; a screened preview cannot trigger delivery.
            campaign_path=week/"config/campaign_status.json"
            campaign=json.loads(campaign_path.read_text())
            evidence=[e for e in campaign.get("experiments",[]) if e.get("passed") and e.get("stage")=="moving" and
                e.get("best",{}).get("checkpoint")==str(checkpoint)]
            if campaign.get('foot_safety_required') and (not selection.get('foot_safety_required') or
                selection.get('foot_safety_contract')!=campaign.get('foot_safety_contract')):evidence=[]
            if campaign.get('trunk_upright_required') and (not selection.get('trunk_upright_required') or
                selection.get('trunk_upright_contract')!=campaign.get('trunk_upright_contract') or
                any(not a.get('metrics',{}).get('trunk_upright_required') for a in selection.get('validation_audits',[]))):evidence=[]
            if 22742 in campaign.get('required_strong_noise_seeds',[]):
                names={a['name'] for a in selection.get('validation_audits',[]) if a.get('passed') and a.get('robustness')==1.}
                if not {'fresh_robust20','hard_robust20','final_held_robust','final_held_fresh','final_held_hard'}<=names:evidence=[]
            if evidence and campaign.get("state")=="low_speed_simulation_gates_passed":
                launch_id=uuid.uuid4().hex
                state.update(state="starting_viser",checkpoint=str(checkpoint),stage=selection.get("stage"),launch_id=launch_id)
                persist()
                with (week/".cache_validated_viser.log").open("w",encoding="utf-8") as log:
                    process=subprocess.Popen([sys.executable,"-B","-u",str(week/"code/run_viewer.py"),
                        "--checkpoint",str(checkpoint),"--launch-id",launch_id],cwd=week,stdout=log,stderr=subprocess.STDOUT,
                        creationflags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0)
                    while process.poll() is None:
                        info_path=week/"results/server_info.json"
                        try:info=json.loads(info_path.read_text())
                        except (OSError,ValueError):info={}
                        if server_matches_delivery(info,checkpoint,launch_id) and state["state"]!="ready":
                            state.update(state="ready",url=info["url"],viewer_pid=info["pid"],launcher_pid=process.pid)
                            persist()
                            print("R27_VALIDATED_VISER_READY "+info["url"],flush=True)
                        time.sleep(3)
                    state.update(state="closed" if process.returncode==0 else "failed",exit_code=process.returncode)
                    persist()
                    return
        try:campaign=json.loads((week/"config/campaign_status.json").read_text())
        except (OSError,ValueError):campaign={}
        if campaign.get("state") in ("failed","stopped","additional_validation_failed","bounded_recovery_finished_review_required","bounded_run_finished_review_required"):
            state.update(state="training_finished_without_validated_policy",training_state=campaign["state"])
            persist()
            return
        if (week/"config/STOP_VISER_DELIVERY").exists():
            state["state"]="cancelled";persist();return
        time.sleep(10)

if __name__=="__main__":main()
