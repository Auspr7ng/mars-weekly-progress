"""Portable policy selection for local runs and published simulation bundles."""
import json
from pathlib import Path


def selected_checkpoint(week):
    week=Path(week)
    local=week/'config/selected_policy.json'
    path=local if local.exists() else week/'config/published_policy.json'
    if not path.exists():return None
    selection=json.loads(path.read_text())
    if not selection.get('simulation_stage_passed'):raise RuntimeError('R27 selection has not passed its simulation gates')
    checkpoint=Path(selection['checkpoint'])
    if not checkpoint.is_absolute():checkpoint=week/checkpoint
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    return checkpoint.resolve()
