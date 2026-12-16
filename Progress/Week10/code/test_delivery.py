"""Publication must preserve reviewed files and reject unpassed policies."""
import bootstrap
import hashlib,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from deliver_when_ready import check_review,acceptance_text


class DeliveryTests(unittest.TestCase):
    def test_review_blocks_changed_missing_and_external_files(self):
        with TemporaryDirectory() as temp:
            repo=Path(temp).resolve();source=repo/'source.py';source.write_bytes(b'reviewed')
            digest=hashlib.sha256(b'reviewed').hexdigest();review=dict(files={'source.py':digest})
            check_review(repo,review)
            source.write_bytes(b'changed')
            with self.assertRaises(ValueError):check_review(repo,review)
            with self.assertRaises(ValueError):check_review(repo,dict(files={'missing.py':digest}))
            with self.assertRaises(ValueError):check_review(repo,dict(files={'../outside.py':digest}))

    def test_report_cannot_turn_pending_training_into_acceptance(self):
        with self.assertRaises(ValueError):acceptance_text({},dict(state='training'))


if __name__=='__main__':unittest.main()
