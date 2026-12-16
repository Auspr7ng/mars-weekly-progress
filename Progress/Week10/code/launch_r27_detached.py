"""Launch this authorized local training and Viser waiter outside the tool job.

No shell command strings, network operations or robot access are used. Windows
job breakaway keeps the compute children alive when the invoking tool exits.
"""
import bootstrap
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from atomic_io import write_json

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    args=parser.parse_args()
    plan=json.loads(args.plan.read_text())
    name=plan["name"]
    if not re.fullmatch(r"[a-zA-Z0-9_]+",name):raise ValueError("Invalid campaign name")
    week=bootstrap.WEEK
    if (week/"runs"/name).exists():raise ValueError("Use a fresh campaign name")
    flags=0
    if os.name=="nt":
        flags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP|subprocess.CREATE_BREAKAWAY_FROM_JOB
    log_path=week/(".cache_"+name+"_supervisor.log")
    with log_path.open("w",encoding="utf-8") as log:
        supervisor=subprocess.Popen([sys.executable,"-B","-u",str(week/"code/supervise_recovery.py"),
            "--name",name,*plan["arguments"]],cwd=week,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,creationflags=flags,close_fds=True)
    for _ in range(80):
        if supervisor.poll() is not None:raise RuntimeError(f"Supervisor exited: {log_path}")
        try:state=json.loads((week/"config/campaign_status.json").read_text())
        except (OSError,ValueError):state={}
        if state.get("name")==name and state.get("state") in ("training","evaluating","initializing"):break
        time.sleep(.25)
    else:raise RuntimeError("Supervisor did not publish startup state")
    waiter_log=week/(".cache_"+name+"_viser_delivery.log")
    with waiter_log.open("w",encoding="utf-8") as log:
        waiter=subprocess.Popen([sys.executable,"-B","-u",str(week/"code/open_viser_when_ready.py")],cwd=week,
            stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,creationflags=flags,close_fds=True)
    record=dict(name=name,supervisor_pid=supervisor.pid,viser_waiter_pid=waiter.pid,
        started=datetime.now(ZoneInfo("America/Indianapolis")).isoformat(),
        supervisor_log=str(log_path),viser_log=str(waiter_log),windows_job_breakaway=os.name=="nt",
        plan=str(args.plan.resolve()),simulation_only=True)
    write_json(week/"config/detached_training_jobs.json",record)
    print(json.dumps(record),flush=True)

if __name__=="__main__":main()
