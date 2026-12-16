"""Portable selection and fail-closed simulation publication."""
import bootstrap
import copy,json,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from r27.artifacts import selected_checkpoint
from package_candidate import validate_selection,REQUIRED_AUDITS
from r27.foot_safety import CONTRACT as FOOT
from r27.posture import CONTRACT as TORSO


class ArtifactTests(unittest.TestCase):
    def test_relative_published_checkpoint_loads_on_a_new_checkout(self):
        with TemporaryDirectory() as temp:
            week=Path(temp);(week/'config').mkdir();(week/'policies').mkdir()
            cp=week/'policies/model.pt';cp.write_bytes(b'checkpoint')
            (week/'config/published_policy.json').write_text(json.dumps(dict(simulation_stage_passed=True,checkpoint='policies/model.pt')))
            self.assertEqual(selected_checkpoint(week),cp.resolve())
            (week/'config/selected_policy.json').write_text(json.dumps(dict(simulation_stage_passed=False,checkpoint='local_unpassed.pt')))
            with self.assertRaises(RuntimeError):selected_checkpoint(week)

    def test_bundle_validation_rejects_one_failed_torso_or_missing_hard_seed(self):
        metrics=dict(walking_fraction=1.,survival_fraction=1.,transition_fraction=1.,scrape_fraction=0.,stall_fraction=0.,
            foot_safety_required=True,foot_safety_fraction=1.,foot_minimum_gap_m=.03,foot_worst_mean_inward_deg=1.,
            foot_maximum_inward_deg=4.,foot_contact_steps=0,foot_crossing_steps=0,trunk_upright_required=True,
            torso_safety_fraction=1.,standing_motion_fraction=1.,torso_mean_rearward_deg=1.,torso_mean_absolute_pitch_deg=1.,torso_peak_rearward_deg=4.,torso_peak_forward_deg=4.)
        selection=dict(checkpoint='model.pt',simulation_stage_passed=True,native_passed=True,stage='moving',foot_safety_required=True,foot_safety_contract=FOOT,
            trunk_upright_required=True,trunk_upright_contract=TORSO,nominal=metrics,robust=metrics,
            validation_audits=[dict(name=n,passed=True,metrics=metrics) for n in REQUIRED_AUDITS])
        campaign=dict(state='low_speed_simulation_gates_passed',experiments=[dict(passed=True,stage='moving',best=dict(checkpoint='model.pt'),round=1)])
        self.assertEqual(validate_selection(selection,campaign)['round'],1)
        bad=copy.deepcopy(selection);bad['robust']['torso_peak_rearward_deg']=6.1
        with self.assertRaises(ValueError):validate_selection(bad,campaign)
        bad=copy.deepcopy(selection);bad['validation_audits']=[a for a in bad['validation_audits'] if a['name']!='final_held_hard']
        with self.assertRaises(ValueError):validate_selection(bad,campaign)
        bad=copy.deepcopy(selection);bad['robust']['trunk_upright_required']=False
        with self.assertRaises(ValueError):validate_selection(bad,campaign)


if __name__=='__main__':unittest.main()
