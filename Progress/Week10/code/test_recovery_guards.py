"""Regression checks for full-noise falls and lost foot margins."""
import bootstrap
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import supervise_recovery as supervisor
from r27.recovery import regression_reasons
from r27.selection import candidate_rank,needs_audit


class RecoveryGuardTests(unittest.TestCase):
    def metric(self):
        return dict(walking_fraction=1.,survival_fraction=1.,transition_fraction=1.,reverse_fraction=1.,
            forward_fraction=1.,turn_fraction=1.,stop_fraction=1.,scrape_fraction=0.,stall_fraction=0.,
            foot_safety_required=True,foot_safety_fraction=1.,foot_minimum_gap_m=.024,
            foot_worst_mean_inward_deg=1.5,foot_maximum_inward_deg=5.,foot_contact_steps=0,foot_crossing_steps=0)

    def test_noisy_fall_cannot_outrank_a_stable_slower_candidate(self):
        good=self.metric()
        slow=dict(nominal=good,robust={**good,'transition_fraction':24/28,'reverse_fraction':24/28})
        fall=dict(nominal=good,robust={**good,'survival_fraction':55/56,'walking_fraction':55/56})
        self.assertGreater(candidate_rank(slow),candidate_rank(fall))
        self.assertIn('strong-noise survival decreased',regression_reasons(fall,slow))

    def test_foot_margin_loss_cannot_be_hidden_by_better_motion(self):
        good=self.metric()
        stable=dict(nominal=good,robust={**good,'transition_fraction':27/28})
        narrow=dict(nominal=good,robust={**good,'foot_safety_fraction':27/28,'foot_minimum_gap_m':.0195})
        self.assertGreater(candidate_rank(stable),candidate_rank(narrow))
        self.assertIn('robust lost passing foot-safety gate',regression_reasons(narrow,stable))

    def test_noisy_motion_regression_counts_even_when_nominal_passes(self):
        good=self.metric()
        reference=dict(nominal=good,robust={**good,'walking_fraction':54/56,'transition_fraction':27/28})
        small=dict(nominal=good,robust={**good,'walking_fraction':53/56,'transition_fraction':26/28})
        worse=dict(nominal=good,robust={**good,'walking_fraction':50/56,'transition_fraction':26/28})
        self.assertFalse(regression_reasons(small,reference))
        self.assertTrue(regression_reasons(worse,reference))
        imperfect=dict(nominal=good,robust={**good,'transition_fraction':17/28})
        improved=dict(nominal=good,robust={**good,'transition_fraction':24/28})
        self.assertFalse(regression_reasons(improved,imperfect))

    def test_failed_extra_seed_blocks_final_audit_and_drives_recovery(self):
        good=self.metric();reference=dict(checkpoint='reference.pt',stage='held',nominal=good,robust=good)
        latest=dict(checkpoint='latest.pt',stage='held',nominal=good,robust=good,
            validation_audits=[dict(name='screen_seed22742',robustness=1.,passed=False,metrics={**good,'survival_fraction':.75})])
        self.assertFalse(needs_audit(latest,set()))
        self.assertIn('strong-noise survival decreased',regression_reasons(latest,reference))
        self.assertGreater(candidate_rank(reference),candidate_rank(latest))

    def test_two_noisy_regressions_restart_from_best_at_lower_rate(self):
        with TemporaryDirectory() as temporary:
            week=Path(temporary);(week/'config').mkdir()
            parent=week/'parent.pt';parent.write_bytes(b'synthetic')
            trained=[]
            def child(command,**kwargs):
                script=Path(command[3]).name;args=command[4:]
                def value(flag):return args[args.index(flag)+1]
                if script=='train.py':
                    trained.append((value('--init-from') if '--init-from' in args else value('--resume'),float(value('--learning-rate'))))
                    run=Path(value('--run-dir'));run.mkdir();checkpoint=run/'model_99.pt';checkpoint.write_bytes(b'synthetic')
                    (run/'status.json').write_text(json.dumps(dict(state='completed',iteration=99,checkpoint=str(checkpoint))))
                else:
                    if script=='evaluate.py':
                        noisy_failure=Path(args[0])!=parent and float(value('--robustness'))>0
                        data=dict(cases=[dict(trials=4,walking_fraction=.8 if noisy_failure else 1.,survival_fraction=1.,
                            scheduled_swing_scrape_fraction=0.,scheduled_swing_stall_fraction=0.,max_lateral_drift_m=.1)])
                    else:
                        case=dict(trials=4,pass_count=4,mean_absolute_yaw_rad_s=.03)
                        data=dict(total_trials=4,all_segment_passes=4,segments=[dict(name=name,cases=[case]) for name in ('initial_stop','forward','reverse','turn_left','turn_right')])
                    Path(value('--output')).write_text(json.dumps(data))
                return SimpleNamespace(returncode=0)
            argv=['supervise_recovery.py','--name','noisy_regression','--init-from',str(parent),'--max-rounds','2','--initial-learning-rate','.00002']
            with patch.object(bootstrap,'WEEK',week),patch.object(supervisor.sys,'argv',argv),patch.object(supervisor.subprocess,'run',side_effect=child):
                supervisor.main()
            state=json.loads((week/'config/campaign_status.json').read_text())
            self.assertEqual(len(trained),4)
            self.assertEqual(trained[0][0],str(parent.resolve()));self.assertEqual(trained[2][0],str(parent.resolve()))
            self.assertAlmostEqual(trained[0][1],2e-5);self.assertAlmostEqual(trained[2][1],1.4e-5)
            self.assertTrue(all('paired-screen regressions' in e['early_stop_reason'] for e in state['experiments']))
            self.assertEqual(state['best']['checkpoint'],str(parent.resolve()))
            self.assertEqual(state['state'],'bounded_recovery_finished_review_required')


if __name__=='__main__':unittest.main()
