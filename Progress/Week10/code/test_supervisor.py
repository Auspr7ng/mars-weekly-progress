"""Exercise the complete supervisor state machine with synthetic child reports."""
import bootstrap
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import supervise_recovery as supervisor
from open_viser_when_ready import server_matches_delivery
from r27.foot_safety import CONTRACT
from r27.posture import CONTRACT as TORSO_CONTRACT

class SupervisorTests(unittest.TestCase):
    def test_viser_readiness_tolerates_venv_redirector_pid_and_rejects_stale_server(self):
        checkpoint=Path('model_99.pt').resolve()
        info=dict(pid=23044,checkpoint=str(checkpoint),launch_id='current-viewer')
        launcher_pid=2448
        self.assertNotEqual(info['pid'],launcher_pid)
        self.assertTrue(server_matches_delivery(info,checkpoint,'current-viewer'))
        self.assertFalse(server_matches_delivery(info,checkpoint,'old-viewer'))
        self.assertFalse(server_matches_delivery({**info,'checkpoint':str(checkpoint.with_name('other.pt'))},checkpoint,'current-viewer'))

    def _exercise_supervisor(self,require_foot=False,fail_hard=False,require_trunk=False,trunk_profile='quadratic_v12',initial_fresh=False,extra_screens=False,both_screens=False):
        with TemporaryDirectory() as temp:
            week=Path(temp).resolve()
            (week/'config').mkdir()
            parent=week/'parent.pt';parent.write_bytes(b'synthetic')
            training=[];fresh_audits=[];hard_audits=[];screen_durations=[]
            def child(command,**kwargs):
                script=Path(command[3]).name
                args=command[4:]
                def value(flag):return args[args.index(flag)+1]
                if script=='train.py':
                    if trunk_profile=='focused_positive_v14':
                        self.assertEqual('--moving-foot-focus' in args,value('--stage')=='moving')
                    run=Path(value('--run-dir'));run.mkdir()
                    checkpoint=run/'model_99.pt';checkpoint.write_bytes(b'synthetic')
                    (run/'status.json').write_text(json.dumps(dict(state='completed',iteration=99,checkpoint=str(checkpoint))))
                    training.append(str(checkpoint))
                else:
                    checkpoint=str(Path(args[0]).resolve())
                    output=Path(value('--output'))
                    fresh='fresh_robust20' in output.name or 'screen_seed11742' in output.name
                    hard='hard_robust20' in output.name or 'screen_seed22742' in output.name
                    failed=checkpoint==str(parent) or ((('--moving-arms' in args) if both_screens else (hard if fail_hard else fresh)) and len(training)==1)
                    safe=dict(contract=CONTRACT['version'],trials=4,pass_count=4,minimum_gap_m=.03,worst_trial_mean_inward_deg=2.,maximum_inward_deg=6.,contact_steps=0,crossing_steps=0)
                    if script=='check_native.py':data=dict(cases=[dict(exploratory_walking_pass=True,all_gates_pass=True)])
                    elif script=='check_transitions.py':
                        case=dict(trials=4,pass_count=4,mean_absolute_yaw_rad_s=.03)
                        data=dict(total_trials=4,all_segment_passes=4,segments=[dict(name=n,cases=[case]) for n in
                            ('initial_stop','forward','stop_after_forward','reverse','stop_after_reverse','turn_left','stop_after_left','turn_right','final_stop')])
                    elif script=='check_posture.py':
                        case=dict(trials=4,mode='stop',motion_pass_count=4,foot_safety=safe)
                        data=dict(seconds=20,cases=[case])
                    else:
                        seconds=float(value('--seconds'))
                        if 'checkpoint99_' in output.name:screen_durations.append(seconds)
                        if fresh:fresh_audits.append(checkpoint)
                        if hard:hard_audits.append(checkpoint)
                        case=dict(trials=4,walking_fraction=.75 if failed else 1.,survival_fraction=1.,
                            scheduled_swing_scrape_fraction=0.,scheduled_swing_stall_fraction=0.,
                            max_lateral_drift_m=.20 if failed else .10)
                        data=dict(seconds=seconds,cases=[case])
                    if require_foot:
                        data.update(foot_safety_required=True,foot_safety_contract=CONTRACT)
                        if script=='evaluate.py':
                            case['walking_fraction']=1.
                            case['foot_safety']={**safe,'pass_count':3,'worst_trial_mean_inward_deg':4.} if failed and not require_trunk else safe
                        elif script=='check_transitions.py':
                            case['foot_safety']=safe;case['motion_pass_count']=4
                            data.update(motion_all_segment_passes=4,foot_safety_all_segment_passes=4)
                    if require_trunk:
                        self.assertIn('--require-trunk-upright',args)
                        data.update(trunk_upright_required=True,trunk_upright_contract=TORSO_CONTRACT)
                        torso=dict(pass_count=3 if failed else 4,worst_mean_rearward_deg=4. if failed else 1.,worst_mean_absolute_pitch_deg=4. if failed else 1.,peak_rearward_deg=5.,peak_forward_deg=3.)
                        if script!='check_native.py':case['torso']=torso
                        if script=='check_transitions.py':data['torso_all_segment_passes']=3 if failed else 4
                    output.write_text(json.dumps(data))
                return SimpleNamespace(returncode=0)
            argv=['supervise_recovery.py','--name','synthetic_campaign','--init-from',str(parent),'--max-rounds','3','--screen-trials','4']
            if extra_screens:argv+=['--screen-extra-seeds','11742','22742']
            if both_screens:argv+=['--screen-both-arms','--moving-arm-rehearsal-fraction','.5']
            if require_foot:argv+=['--foot-alignment-scale','1','--foot-gap-scale','1','--foot-sweep-scale','1']
            if require_trunk:argv+=['--trunk-upright-scale','1','--trunk-reward-profile',trunk_profile]
            if trunk_profile=='focused_positive_v14':argv+=['--foot-mean-scale','1','--foot-focus-fraction','.3']
            if initial_fresh:
                prefix=week/'cached_initial_fresh'
                for kind,script,seed in (('forward','evaluate.py',11742),('transitions','check_transitions.py',15742),('standing','check_posture.py',19742)):
                    output=Path(str(prefix)+'_'+kind+'.json')
                    child(['python','-B','-u',str(week/script),str(parent),'--output',str(output),'--seconds','20','--require-trunk-upright'])
                    data=json.loads(output.read_text());data.update(checkpoint=str(parent),moving_arms=False,robustness=1.,noise_profile='mixture_v2',seed=seed)
                    output.write_text(json.dumps(data))
                argv+=['--baseline-fresh-prefix',str(prefix)]
            with patch.object(bootstrap,'WEEK',week),patch.object(supervisor.sys,'argv',argv),patch.object(supervisor.subprocess,'run',side_effect=child):
                supervisor.main()
            state=json.loads((week/'config/campaign_status.json').read_text())
            selected=json.loads((week/'config/selected_policy.json').read_text())
            self.assertEqual(len(training),3)
            # Extra screening also checks the initial and moving-stage parents.
            self.assertEqual(len(fresh_audits),5 if extra_screens else 3)
            self.assertEqual(len(set(fresh_audits)),4 if extra_screens else 3)
            self.assertEqual(len(set(hard_audits)),4 if extra_screens else 3)
            self.assertTrue(all(seconds==20 for seconds in screen_durations))
            if extra_screens:
                first=state['experiments'][0]['segments'][0]
                if both_screens:
                    self.assertTrue(first['validation_audits'][0]['passed'],first)
                    self.assertFalse(next(a for a in first['validation_audits'] if a['name']=='screen_moving_seed9742')['passed'])
                else:self.assertFalse(first['validation_audits'][0]['passed'])
                self.assertTrue(state['experiments'][0]['passed'])
                self.assertEqual(state['screen_extra_seeds'],[11742,22742])
            else:self.assertFalse(state['experiments'][0]['passed'])
            self.assertEqual(state['state'],'low_speed_simulation_gates_passed')
            self.assertEqual(Path(selected['checkpoint']),Path(training[-1]))
            self.assertEqual(selected['stage'],'moving')
            if initial_fresh:
                proof=state['parent_baseline']['validation_audits']
                self.assertEqual(proof[0]['name'],'initial_fresh_robust20');self.assertFalse(proof[0]['passed'])
            self.assertEqual(selected['foot_safety_required'],require_foot)
            self.assertEqual(selected['trunk_upright_required'],require_trunk)
            self.assertTrue({'hard_robust20','final_held_hard'}<={a['name'] for a in selected['validation_audits']})

    def test_failed_audit_trains_new_model_then_validates_held_and_moving_before_release(self):
        self._exercise_supervisor()

    def test_moving_failure_blocks_an_otherwise_passing_fixed_checkpoint(self):
        self._exercise_supervisor(True,require_trunk=True,extra_screens=True,both_screens=True)

    def test_motion_pass_cannot_release_policy_with_failed_foot_safety_audit(self):
        self._exercise_supervisor(True)

    def test_third_noise_seed_foot_failure_blocks_release_after_first_two_pass(self):
        self._exercise_supervisor(True,True)

    def test_torso_failure_requires_standing_and_motion_audits_before_release(self):
        self._exercise_supervisor(True,False,True)

    def test_focused_profile_enables_moving_arm_coupling_only_after_held_stage_passes(self):
        self._exercise_supervisor(True,False,True,'focused_positive_v14')

    def test_failed_initial_fresh_seed_is_carried_into_ranking_without_becoming_release_proof(self):
        self._exercise_supervisor(True,False,True,'focused_positive_v14',True)

    def test_all_three_seeds_are_screened_before_audit_and_matching_passed_screens_are_reused(self):
        self._exercise_supervisor(True,False,True,'focused_positive_v14',False,True)

if __name__=='__main__':unittest.main()
