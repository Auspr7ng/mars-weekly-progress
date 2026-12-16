"""Publishable R27 bundle gated on complete motion, foot and torso evidence."""
import bootstrap
import argparse,hashlib,json,re,shutil,zipfile
from pathlib import Path
from r27.selection import passes,aggregate
from r27.foot_safety import CONTRACT as FOOT_CONTRACT
from r27.posture import CONTRACT as TORSO_CONTRACT


REQUIRED_AUDITS={'long12','random12','long20','fresh_robust20','hard_robust20',
    'final_held_nominal','final_held_robust','final_held_fresh','final_held_hard'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,data):
    Path(path).write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8',newline='\n')


def validate_selection(selection,campaign):
    if campaign.get('state')!='low_speed_simulation_gates_passed':raise ValueError('Campaign has not completed its gates')
    if not (selection.get('simulation_stage_passed') and selection.get('native_passed') and selection.get('stage')=='moving'):
        raise ValueError('A completed moving-arm/native selection is required')
    if not selection.get('foot_safety_required') or selection.get('foot_safety_contract')!=FOOT_CONTRACT:raise ValueError('Foot contract missing')
    if not selection.get('trunk_upright_required') or selection.get('trunk_upright_contract')!=TORSO_CONTRACT:raise ValueError('Torso contract missing')
    if not passes(selection['nominal']) or not passes(selection['robust']):raise ValueError('Selected screen fails')
    audits=selection.get('validation_audits',[])
    if any(not m.get('foot_safety_required') or not m.get('trunk_upright_required')
        for m in [selection['nominal'],selection['robust'],*(a['metrics'] for a in audits)]):raise ValueError('Every metric set must enforce foot and torso gates')
    if not REQUIRED_AUDITS<={a['name'] for a in audits}:raise ValueError('Full held/moving three-seed evidence is required')
    if not all(a.get('passed') and passes(a['metrics']) for a in audits):raise ValueError('An audit fails')
    candidates=[e for e in campaign.get('experiments',[]) if e.get('passed') and e.get('stage')=='moving'
        and e.get('best',{}).get('checkpoint')==selection['checkpoint']]
    if len(candidates)!=1:raise ValueError('Selection does not match the successful campaign')
    return candidates[0]


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--name',required=True);p.add_argument('--report',type=Path,required=True)
    args=p.parse_args();week=bootstrap.WEEK.resolve()
    if not re.fullmatch('[a-z0-9_-]+',args.name):p.error('Use a simple lowercase bundle name')
    selection=json.loads((week/'config/selected_policy.json').read_text());campaign=json.loads((week/'config/campaign_status.json').read_text())
    experiment=validate_selection(selection,campaign)
    checkpoint=Path(selection['checkpoint']).resolve();source=checkpoint.parent;report=args.report.resolve()
    if not checkpoint.is_relative_to(week/'runs') or not report.is_relative_to(week/'results') or not report.is_file():raise ValueError('Checkpoint/report must be reviewed local Week10 artifacts')
    spec=json.loads((source/'run.json').read_text())
    if (spec['actor_inputs'],spec['critic_inputs'],spec['actor_outputs'],spec['applied_leg_outputs'])!=(445,108,22,12):raise ValueError('Unexpected R27 actor contract')
    source_files={}
    for name,expected in spec['source_hashes'].items():
        path=(source/'source'/name).resolve()
        if not path.is_relative_to(source/'source') or sha(path)!=expected:raise ValueError('Training source hash mismatch')
        source_files[Path(name).as_posix()]=path
    for name,key in [('sunday_a1_locomotion.xml','model_sha256'),('arm_home.json','nominal_sha256')]:
        if sha(source/'dynamics'/name)!=spec[key]:raise ValueError('Frozen model/Home hash mismatch')
    teacher=Path(spec['denoise_teacher']).resolve() if spec.get('denoise_coef') else None
    if teacher and (not teacher.is_relative_to(week/'runs') or sha(teacher)!=spec['denoise_teacher_sha256']):raise ValueError('Teacher checkpoint hash mismatch')
    projection=source/'denoise_projection.json' if spec.get('denoise_projection','uniform')!='uniform' else None
    if projection and sha(projection)!=spec['denoise_projection_sha256']:raise ValueError('Gait prior hash mismatch')
    scope=source/'actor_update_scope.json' if spec.get('actor_update_scope','full')!='full' else None
    if scope and sha(scope)!=spec['actor_update_scope_sha256']:raise ValueError('Actor update-scope report hash mismatch')
    results=Path(selection['validation_directory']);round_id=experiment['round'];iteration=int(checkpoint.stem.split('_')[1])
    prefixes=[f'r{round_id}_checkpoint{iteration}_nominal',f'r{round_id}_checkpoint{iteration}_robust']+[f'r{round_id}_{name}' for name in sorted(REQUIRED_AUDITS)]
    evidence=[]
    for prefix in prefixes:
        paths=[results/(prefix+'_'+kind+'.json') for kind in ('forward','transitions','standing')]
        docs=[json.loads(path.read_text()) for path in paths]
        if any(Path(d['checkpoint']).resolve()!=checkpoint or d.get('diagnostic_only',False) or d.get('sensor_noise_off',False) or d.get('bypass_sensor_terms') for d in docs):raise ValueError('Evidence checkpoint/diagnostic mismatch')
        level=1. if any(word in prefix for word in ('robust','fresh','hard')) else 0.
        moving='_final_held_' not in prefix
        if any(d.get('robustness')!=level or bool(d.get('moving_arms',False))!=moving for d in docs):raise ValueError('Evidence noise/stage mismatch')
        if any(not d.get('foot_safety_required') or not d.get('trunk_upright_required') or d.get('noise_profile')!='mixture_v2' for d in docs):raise ValueError('Raw evidence must enforce every gate with the declared noise profile')
        seed=22742 if 'hard' in prefix else 11742 if 'fresh' in prefix else 9742 if 'robust' in prefix else 3742 if 'random12' in prefix else 2742 if 'long12' in prefix else 6742 if 'long20' in prefix else 1742
        if [d.get('seed') for d in docs]!=[seed,seed+4000,seed+8000]:raise ValueError('Evidence seed coverage mismatch')
        if docs[0].get('seconds')!=(12 if 'long12' in prefix or 'random12' in prefix else 20) or docs[1].get('seconds')!=30 or docs[2].get('seconds')!=20:raise ValueError('Evidence duration mismatch')
        random=any(word in prefix for word in ('robust','fresh','hard','random12','final_held'))
        if docs[0].get('randomized_start_phase')!=random:raise ValueError('Evidence start-phase mismatch')
        poses={'home','lift','spread','lift_spread','full_lift','full_spread','asymmetric'}
        if {(c['pose'],c['requested_forward_m_s']) for c in docs[0]['cases']}!={(pose,v) for pose in poses for v in (.06,.12)}:raise ValueError('Forward pose/speed coverage is incomplete')
        if {c['pose'] for c in docs[2]['cases']}!=poses or any({c['pose'] for c in s['cases']}!=poses for s in docs[1]['segments']):raise ValueError('Held/transition pose coverage is incomplete')
        if {s['name'] for s in docs[1]['segments']}!={'initial_stop','forward','stop_after_forward','reverse','stop_after_reverse','turn_left','stop_after_left','turn_right','final_stop'}:raise ValueError('Transition command coverage is incomplete')
        if any(c['trials']!=4 for c in [*docs[0]['cases'],*docs[2]['cases'],*(c for s in docs[1]['segments'] for c in s['cases'])]):raise ValueError('Four trials per pose are required')
        if not passes(aggregate(*docs)):raise ValueError('Raw evidence fails a gate')
        evidence.extend(paths)
    native=results/f'r{round_id}_native.json';native_data=json.loads(native.read_text())
    if Path(native_data['checkpoint']).resolve()!=checkpoint or len(native_data['cases'])!=14 or not all(c['all_gates_pass'] for c in native_data['cases']):raise ValueError('Native evidence fails')
    if not native_data.get('foot_safety_required') or not native_data.get('trunk_upright_required'):raise ValueError('Native evidence must enforce foot and torso gates')
    if native_data.get('foot_safety_contract')!=FOOT_CONTRACT or native_data.get('trunk_upright_contract')!=TORSO_CONTRACT:raise ValueError('Native evidence contracts do not match')
    evidence.append(native)
    output=week/'policies'/args.name
    if output.exists():raise FileExistsError('Preserve existing bundles; choose a new name')
    output.mkdir(parents=True);(output/'dynamics').mkdir();(output/'validation').mkdir()
    shutil.copyfile(checkpoint,output/checkpoint.name)
    for name in ('run.json','actor_contract.json'):write_json(output/name,json.loads((source/name).read_text()))
    for name in ('env.yaml','agent.yaml'):
        if (source/name).exists():(output/name).write_text((source/name).read_text(encoding='utf-8'),encoding='utf-8',newline='\n')
    for name in ('sunday_a1_locomotion.xml','arm_home.json'):shutil.copyfile(source/'dynamics'/name,output/'dynamics'/name)
    if projection:shutil.copyfile(projection,output/'denoise_projection.json')
    if scope:shutil.copyfile(scope,output/'actor_update_scope.json')
    if teacher:
        (output/'teacher').mkdir()
        shutil.copyfile(teacher,output/'teacher'/teacher.name)
        write_json(output/'teacher/run.json',json.loads((teacher.parent/'run.json').read_text()))
    with zipfile.ZipFile(output/'training_source.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name,path in sorted(source_files.items()):z.write(path,arcname=name)
        z.write(source/'run.json',arcname='metadata/original_run.json')
    write_json(output/'source_manifest.json',dict(files={n:sha(f) for n,f in source_files.items()},snapshot_zip_sha256=sha(output/'training_source.zip')))
    for path in evidence:write_json(output/'validation'/path.name,json.loads(path.read_text()))
    (output/'Acceptance.md').write_text(report.read_text(encoding='utf-8'),encoding='utf-8',newline='\n')
    published={**selection,'checkpoint':(output/checkpoint.name).relative_to(week).as_posix(),
        'validation_directory':(output/'validation').relative_to(week).as_posix(),'checkpoint_sha256':sha(output/checkpoint.name),
        'package':output.relative_to(week).as_posix(),'simulation_only':True,'hardware_release':False}
    write_json(output/'selection.json',published)
    command=['python','-B','code/train.py','--run-dir','runs/r27_continue_example','--seed',str(spec['seed']),'--init-from',published['checkpoint'],
        '--stage',spec['stage'],'--envs',str(spec['num_envs']),'--iterations','100','--forward-cap',str(spec['forward_cap_m_s'])]
    for key in ('robustness','toe_scale','reverse_scale','reward_profile','noise_profile','nominal_fraction','noise_ramp_iterations','learning_rate','lr_schedule',
        'stability_scale','denoise_coef','denoise_projection','denoise_nullspace_scale','actor_update_scope','reverse_speed_quality_scale','straight_motion_quality_scale','training_safety_scale','training_safety_profile','moving_arm_rehearsal_fraction','critic_learning_rate_ratio','reverse_yaw_scale','turn_tracking_scale','straight_path_scale','long_straight_fraction','foot_alignment_scale',
        'foot_gap_scale','foot_sweep_scale','foot_mean_scale','foot_turn_scale','foot_focus_fraction','trunk_upright_scale','trunk_reward_profile'):
        if key in spec:command+=['--'+key.replace('_','-'),str(spec[key])]
    if teacher:command+=['--denoise-from',(output/'teacher'/teacher.name).relative_to(week).as_posix()]
    if spec.get('moving_foot_focus'):command+=['--moving-foot-focus']
    write_json(output/'continue_training_command.json',dict(cwd='Progress/Week10',arguments=command,
        note='Change the example run directory before executing. Initialization uses the published actor with a fresh optimizer.'))
    write_json(output/'package.json',dict(schema='sunday.week10.r27.simulation_bundle.v1',name=args.name,checkpoint=checkpoint.name,
        checkpoint_sha256=sha(checkpoint),reward_version=spec['reward_version'],actor_inputs=445,critic_inputs=108,
        raw_outputs=22,applied_leg_outputs=12,simulation_stage_passed=True,hardware_release=False,source_run=str(source.relative_to(week)),
        original_run_json_sha256=sha(source/'run.json'),published_run_json_sha256=sha(output/'run.json'),
        report=str(report.relative_to(week)),evidence_files=[f.name for f in evidence]))
    (output/'README.md').write_text(f'# {args.name}\n\nValidated R27 simulation policy. See [acceptance](Acceptance.md).\n\n'
        f'Checkpoint: `{checkpoint.name}`. Reward: `{spec["reward_version"]}`. Actor445, critic108, raw outputs22;12 legs actuate.\n\n'
        'Model/Home copies preserve original bytes. `training_source.zip` preserves source bytes at training launch; current packaging/viewer helpers are versioned separately.\n'
        'Historical paths in run metadata need not exist on a new machine. Run the viewer from this repository with its tracked Week4/Week6 runtime and compatible GPU environment.\n\n'
        'The included `teacher/` checkpoint supports continued training; it is historical training input, not the selected validated policy. '
        '`continue_training_command.json` records a portable command; change its example run directory before use.\n\n'
        'This is a simulation result; no hardware release is asserted.\n',encoding='utf-8',newline='\n')
    files=sorted(f for f in output.rglob('*') if f.is_file())
    (output/'SHA256SUMS.txt').write_text(''.join(sha(f)+'  '+f.relative_to(output).as_posix()+'\n' for f in files),encoding='utf-8',newline='\n')
    write_json(week/'config/published_policy.json',published)
    print('R27_PACKAGE_CREATED '+str(output),flush=True)

if __name__=='__main__':main()
