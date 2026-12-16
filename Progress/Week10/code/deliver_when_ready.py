"""Finish the authorized simulation publication after this campaign passes.

Uses a reviewed file manifest, exact Git parent/branch, strict acceptance and a
non-force branch push. Any changed source, staged user work or failed gate stops
delivery without committing. Training and Viser run independently.
"""
import bootstrap
import argparse,hashlib,json,subprocess,sys,time,urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from atomic_io import write_json
from package_candidate import validate_selection


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def now():return datetime.now(ZoneInfo('America/Indianapolis')).isoformat()


def check_review(repo,review):
    for name,expected in review['files'].items():
        path=(repo/name).resolve()
        if not path.is_relative_to(repo) or not path.is_file() or sha(path)!=expected:
            raise ValueError('Reviewed file changed: '+name)


def acceptance_text(selection,campaign):
    validate_selection(selection,campaign)
    entries=[('moving nominal',selection['nominal']),('moving strong seed9742',selection['robust'])]
    entries += [(a['name'],a['metrics']) for a in selection['validation_audits']]
    lines=['# R27 upright locomotion — simulation acceptance','',f'Recorded {now()}. Simulation only.',
        '',f'Campaign: `{campaign["name"]}`. Final checkpoint: `{selection["checkpoint"]}`.',
        '',f'Checkpoint SHA256: `{sha(selection["checkpoint"])}`.',
        '', 'The same final checkpoint passes all nominal, strong-noise, held-arm, moving-arm, standing, motion, foot and torso gates. Native MuJoCo passes14/14 cases. No hardware release is asserted.',
        '', 'Seven poses: Home, Lift, Spread, LiftSpread, FullLift, FullSpread and Asymmetric. Each screen has four starts per pose, forward at0.06/0.12m/s, a30-second stop/forward/reverse/left/right sequence, and20-second standing. The final forward screens run20seconds; supplementary long12/random12 screens run12seconds. Strong-noise seeds9742/11742/22742 use full sensor/delay/dynamics/push noise, with transition seed+4000 and standing seed+8000.',
        '', 'All entries below pass every gate; values are worst trial measures, not pose averages.',
        '', '| Evidence | Mean rearward deg | Peak rearward deg | Mean absolute pitch deg | Peak forward deg | Min gap mm | Mean inward deg | Peak inward deg | Contacts/crossings |',
        '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for name,m in entries:
        lines.append('| '+name+' | '+' | '.join(f'{m[k]:.3f}' for k in ('torso_mean_rearward_deg','torso_peak_rearward_deg','torso_mean_absolute_pitch_deg','torso_peak_forward_deg'))+
            f' | {1000*m["foot_minimum_gap_m"]:.3f} | {m["foot_worst_mean_inward_deg"]:.3f} | {m["foot_maximum_inward_deg"]:.3f} | {m["foot_contact_steps"]}/{m["foot_crossing_steps"]} |')
    lines += ['', 'Limits: mean rearward≤2deg, mean absolute pitch≤3deg, peak rearward≤6deg and peak forward≤8deg; foot gap≥20mm, mean inward≤3deg, peak inward≤8deg, zero foot-pair contacts and zero crossing. Existing motion, survival, lateral-drift and swing scrape/stall gates are unchanged.',
        '', 'Raw per-pose/per-trial evidence, native checks, exact training source snapshot, model/Home, teacher, dependency metadata and checksums accompany the policy bundle. Historical failed checkpoints and initialization-only allowances do not authorize release.']
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,required=True)
    args=p.parse_args();week=bootstrap.WEEK.resolve();repo=week.parents[1];review=read(args.manifest)
    status_path=week/'config/github_delivery_status.json'
    state=dict(campaign=review['campaign'],state='waiting_for_validated_policy',simulation_only=True)
    def persist():state['updated']=now();write_json(status_path,state)
    def git(*arguments):
        return subprocess.run(['git',*arguments],cwd=repo,check=True,capture_output=True,text=True).stdout.strip()
    persist()
    try:
        while True:
            campaign=read(week/'config/campaign_status.json')
            if campaign['name']!=review['campaign']:raise ValueError('Active campaign changed; publication needs a new review')
            if campaign['state']=='low_speed_simulation_gates_passed':break
            if campaign['state'] in ('failed','stopped','bounded_recovery_finished_review_required','additional_validation_failed'):
                state.update(state='training_finished_without_publication',training_state=campaign['state']);persist();return
            time.sleep(10)
        selection=read(week/'config/selected_policy.json');validate_selection(selection,campaign)
        check_review(repo,review)
        if git('rev-parse','HEAD')!=review['head'] or git('branch','--show-current')!=review['branch']:raise ValueError('Git parent/branch changed')
        if git('remote','get-url','origin')!=review['remote']:raise ValueError('Git remote changed')
        if git('diff','--cached','--name-only'):raise ValueError('Preserve pre-existing staged work; publication stopped')
        state['state']='verifying_and_packaging';persist()
        subprocess.run([sys.executable,'-B','-m','unittest','discover','-s','code','-p','test_*.py'],cwd=week,check=True)
        report=week/'results'/review['report']
        if report.exists():raise FileExistsError('Preserve the existing acceptance report')
        report.write_text(acceptance_text(selection,campaign),encoding='utf-8',newline='\n')
        subprocess.run([sys.executable,'-B',str(week/'code/package_candidate.py'),'--name',review['bundle'],'--report',str(report)],cwd=week,check=True)
        bundle=week/'policies'/review['bundle']
        for line in (bundle/'SHA256SUMS.txt').read_text().splitlines():
            expected,name=line.split('  ',1)
            if sha(bundle/name)!=expected:raise ValueError('Bundle checksum mismatch')
        published=read(week/'config/published_policy.json')
        following='## Interface and frozen model'
        overview=week/'README.md';body=overview.read_text(encoding='utf-8')
        heading=next(line for line in body.splitlines() if line.startswith('## Current result — '))
        start=body.index(heading);end=body.index(following)
        completed_heading='## Current result — '+datetime.now(ZoneInfo('America/Indianapolis')).strftime('%B %d, %Y')
        progress=review.get('progress_report','R27_V16b_Review_V17_20261213.md')
        replacement=(completed_heading+'\n\n'
            '**All required simulation gates passed.** The final held/moving-arm checkpoint\n'
            'passes three full-noise seeds, standing/torso, motion, foot separation, zero\n'
            'collision/crossing and14 native cases. See the '
            f'[acceptance report](results/{report.name})\n'
            f"and [portable policy bundle](policies/{review['bundle']}/README.md).\n\n"
            'Viser opens the validated selection at port8090. Previous failures are preserved\n'
            f'in the [progress review](results/{progress}) and training history.\n\n')
        body=body[:start]+replacement+body[end:]
        body=body.replace('No corrected-policy bundle, commit or push exists yet.','The validated bundle and acceptance evidence are included in this branch.')
        overview.write_text(body,encoding='utf-8',newline='\n')
        root_readme=repo/'README.md';body=root_readme.read_text(encoding='utf-8')
        body=body.replace('[Torso correction progress](Progress/Week10/results/R27_Torso_Progress_20261212.md); retraining in progress',
            '[Upright R27 simulation acceptance](Progress/Week10/results/'+report.name+')')
        body=body.replace('[Torso/startup correction progress](Progress/Week10/results/R27_Torso_Focus_Review_20261212.md); retraining in progress',
            '[Upright R27 simulation acceptance](Progress/Week10/results/'+report.name+')')
        body=body.replace('[R27 v14/v15 progress](Progress/Week10/results/R27_V14_Review_20261213.md); retraining in progress',
            '[Upright R27 simulation acceptance](Progress/Week10/results/'+report.name+')')
        # Keep publication independent of the dated progress-link label.
        lines=body.splitlines();matched=0
        for index,line in enumerate(lines):
            if line.startswith('| Week 10 |'):
                cells=line.split('|')
                if len(cells)!=5:raise ValueError('Unexpected Week10 summary table')
                cells[3]=' [Upright R27 simulation acceptance](Progress/Week10/results/'+report.name+') '
                lines[index]='|'.join(cells);matched+=1
        if matched!=1:raise ValueError('Expected one Week10 summary row')
        body='\n'.join(lines)+'\n'
        root_readme.write_text(body,encoding='utf-8',newline='\n')
        paths=set(review['files'])|{report.relative_to(repo).as_posix(),(week/'config/published_policy.json').relative_to(repo).as_posix()}
        for root in (bundle,week/'results'/review['campaign']):
            for file in root.rglob('*'):
                if file.is_file():
                    if file.stat().st_size>50*1024*1024:raise ValueError('Unexpected large publication file')
                    if root!=bundle:
                        if file.suffix!='.json' or not Path(read(file)['checkpoint']).resolve().is_relative_to(week/'runs'):
                            raise ValueError('Unexpected campaign evidence file')
                    paths.add(file.relative_to(repo).as_posix())
        # Require the requested Viser delivery before pushing. It uses the same checkpoint.
        for _ in range(120):
            delivery=read(week/'config/viser_delivery_status.json')
            if delivery.get('state')=='ready' and delivery.get('checkpoint')==selection['checkpoint']:
                with urllib.request.urlopen('http://127.0.0.1:8090/',timeout=5) as response:
                    if response.status==200:break
            if delivery.get('state') in ('failed','closed','cancelled'):raise ValueError('Viser delivery did not remain ready')
            time.sleep(5)
        else:raise TimeoutError('Viser readiness not confirmed')
        # Check static content again; only these two reviewed README templates changed intentionally.
        check_review(repo,{**review,'files':{n:h for n,h in review['files'].items() if n not in ('README.md','Progress/Week10/README.md')}})
        if (git('rev-parse','HEAD')!=review['head'] or git('branch','--show-current')!=review['branch'] or
            git('remote','get-url','origin')!=review['remote'] or git('diff','--cached','--name-only')):raise ValueError('Git state changed during packaging')
        pathspec=week/'.cache/release/pathspec.bin';pathspec.parent.mkdir(parents=True,exist_ok=True)
        pathspec.write_bytes(b'\0'.join(n.encode('utf-8') for n in sorted(paths))+b'\0')
        git('add','--pathspec-from-file='+str(pathspec),'--pathspec-file-nul')
        staged=set(git('diff','--cached','--name-only').splitlines())
        if not staged or not staged<=paths:raise ValueError('Unexpected staged files')
        git('diff','--cached','--check')
        state['state']='committing_validated_simulation';persist()
        git('commit','-m','Add validated R27 upright locomotion simulation and evidence')
        commit=git('rev-parse','HEAD');state.update(state='pushing_validated_branch',commit=commit);persist()
        if git('remote','get-url','origin')!=review['remote']:raise ValueError('Remote changed before push')
        git('push','-u','origin','HEAD:refs/heads/'+review['branch'])
        if git('ls-remote','--heads','origin',review['branch']).split()[0]!=commit:raise ValueError('Remote commit verification failed')
        state.update(state='published',branch=review['branch'],checkpoint=published['checkpoint'],
            commit_url=review['remote'].removesuffix('.git')+'/commit/'+commit);persist()
        print('R27_GITHUB_PUBLISHED '+state['commit_url'],flush=True)
    except BaseException as error:
        state.update(state='blocked',error=repr(error));persist();raise


if __name__=='__main__':main()
