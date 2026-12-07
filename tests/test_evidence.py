import copy
from pathlib import Path
import tempfile
import unittest
from nlp_course.evidence import summarize, verify


class EvidenceTests(unittest.TestCase):
    def test_published_outcomes_reproduce_scores(self):
        report = verify(Path(__file__).resolve().parents[1] / 'docs/hard-pairs-v3-results')
        self.assertAlmostEqual(report['holdout']['scores']['chosen']['mean'], 52.734375)
        self.assertAlmostEqual(report['public']['scores']['chosen']['mean'], 43.46237014437665)

    def test_duplicate_and_misaligned_items_are_rejected(self):
        rows = [dict(split='holdout', arm=arm, id=task, task=task, correct=arm == 'dpo')
                for arm in ['sft', 'dpo'] for task in ['piqa', 'hellaswag', 'ifeval', 'gsm8k']]
        self.assertEqual(summarize(rows)['holdout']['scores']['dpo']['mean'], 100)
        for changed in [rows + [copy.deepcopy(rows[0])], rows[:-1]]:
            with self.assertRaises(ValueError):
                summarize(changed)

    def test_corrupted_archive_is_rejected(self):
        source = Path(__file__).resolve().parents[1] / 'docs/hard-pairs-v3-results'
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            for name in ['evidence-manifest.json', 'metrics.json', 'outcomes.jsonl.gz']:
                (target / name).write_bytes((source / name).read_bytes())
            with (target / 'outcomes.jsonl.gz').open('ab') as stream:
                stream.write(b'corruption')
            with self.assertRaisesRegex(ValueError, 'Checksum'):
                verify(target)
