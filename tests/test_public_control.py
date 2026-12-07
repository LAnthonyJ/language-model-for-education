"""Exercise public comparison orchestration without GPU/model downloads."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from nlp_course.capability_data import digest
from nlp_course.hard_pairs import public, public_result_path
from nlp_course.progression_stats import scores


class PublicControlTests(unittest.TestCase):
    def exercise(self, invalid_hash=False):
        cfg = dict(root='study', prior_inputs='prior', seed=42)
        panel = [dict(id=task, task=task, correct=False)
                 for task in ['piqa', 'hellaswag', 'ifeval', 'gsm8k']]
        locked = {k: dict(path=k, sha=k) for k in ['sft', 'dpo', 'chosen']}
        inputs = {'study/weights-lock.json': locked, 'prior/manifest.json': dict(panels=[digest(panel)]),
                  'prior/panels/1.json': panel}
        written, called = {}, []

        def predict(config, adapter, rows, output):
            called.append(adapter.name)
            return [dict(row, correct=adapter.name == 'chosen') for row in rows]

        def compare(before, after, *args):
            return dict(pp=scores(after)['mean'] - scores(before)['mean'])

        with (patch.dict('sys.modules', {'langdetect': SimpleNamespace(DetectorFactory=SimpleNamespace())}),
              patch('nlp_course.hard_pairs.read', side_effect=lambda p: inputs[Path(p).as_posix()]),
              patch('nlp_course.hard_pairs.weights', side_effect=lambda p, c: 'bad' if invalid_hash else p.name),
              patch('nlp_course.hard_pairs.predict', side_effect=predict),
              patch('nlp_course.hard_pairs.compare', side_effect=compare),
              patch('nlp_course.hard_pairs.freeze', side_effect=lambda p, d: written.update(result=d))):
            public(cfg)
        return called, written['result']

    def test_default_public_comparison_includes_locked_supervised_control(self):
        called, result = self.exercise()
        self.assertEqual(called, ['sft', 'dpo', 'chosen'])
        self.assertEqual(result['scores']['chosen']['mean'], 100)
        self.assertEqual(result['chosen_vs_sft']['pp'], 100)
        self.assertEqual(result['chosen_vs_dpo']['pp'], 100)

    def test_modified_adapter_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Locked adapter changed'):
            self.exercise(invalid_hash=True)


class PublicReceiptTests(unittest.TestCase):
    def test_three_arm_run_preserves_frozen_two_arm_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "public/results.json"
            original.parent.mkdir()
            baseline = {"scores": {"sft": {"mean": 40}, "dpo": {"mean": 41}}, "dpo": {"pp": 1}}
            original.write_text(json.dumps(baseline), encoding="utf-8")
            updated = {"scores": {**baseline["scores"], "chosen": {"mean": 45}}, "dpo": baseline["dpo"]}
            self.assertEqual(public_result_path(root, updated), root / "public/results-with-control.json")
            self.assertEqual(json.loads(original.read_text()), baseline)
            updated["scores"]["sft"] = {"mean": 39}
            with self.assertRaisesRegex(ValueError, "baseline changed"):
                public_result_path(root, updated)
