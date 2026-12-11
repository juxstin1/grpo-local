"""Training-step bookkeeping in ops/grpo_q4.py: whole-episode length drops, per-root rewards,
the KL reference adapter switch and resume state. Offline: fakes stand in for the model and torch."""
import builtins
import importlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'ops'))
ORIGINAL_IMPORT = builtins.__import__


def no_model_imports(name, *args, **kwargs):
    if name.split('.')[0] in {'torch', 'transformers', 'peft'}:
        raise AssertionError(f'Offline test attempted model dependency import: {name}')
    return ORIGINAL_IMPORT(name, *args, **kwargs)


with patch('builtins.__import__', side_effect=no_model_imports):
    Q = importlib.import_module('ops.grpo_q4')
import contract_tasks  # noqa: E402

FAM = Q.contract_tasks.FAMILY


def ep(reward, lengths, root='r/a'):
    return {'family': FAM, 'reward': reward, 'root_id': root,
            'seqs': [{'prompt_ids': [0] * n, 'gen_ids': [1], 'lp_q4': [-0.5]} for n in lengths]}


class SelectTrainingItemsTests(unittest.TestCase):
    def test_long_episode_leaves_the_group_mean(self):
        group = [ep(1.0, [3]), ep(0.0, [3]), ep(0.0, [3, 50])]   # third has one over-long round
        items, stats = Q.select_training_items([group], max_tokens=10)
        self.assertEqual(stats, {'groups': 1, 'dead_groups': 0, 'skipped_long': 1, 'skipped_long_seqs': 1})
        self.assertEqual(sorted(adv for _, adv in items), [-0.5, 0.5])   # mean of the two kept, not of three
        self.assertEqual(len(items), 2)                                   # no short round of the dropped episode

    def test_group_left_single_valued_is_dead(self):
        group = [ep(1.0, [3]), ep(0.0, [50]), ep(1.0, [3])]
        items, stats = Q.select_training_items([group], max_tokens=10)
        self.assertEqual(items, [])
        self.assertEqual(stats['dead_groups'], 1)

    def test_every_round_of_a_kept_episode_is_trained(self):
        items, _ = Q.select_training_items([[ep(1.0, [2, 3, 4]), ep(0.0, [2])]], max_tokens=10)
        self.assertEqual([adv for _, adv in items], [0.5, 0.5, 0.5, -0.5])

    def test_invalid_rewards_still_refused(self):
        with self.assertRaises(Q.reward_contract.InvalidReward):
            Q.select_training_items([[ep(0.5, [2]), ep(0.0, [2])]], max_tokens=10)


class ByRootTests(unittest.TestCase):
    def test_means_per_root(self):
        eps = [ep(1.0, [1], 'b'), ep(0.0, [1], 'b'), ep(1.0, [1], 'a')]
        self.assertEqual(Q.by_root(eps), {'a': {'n': 1, 'mean': 1.0}, 'b': {'n': 2, 'mean': 0.5}})


class FakeParam:
    def __init__(self, flag):
        self.requires_grad = flag

    def requires_grad_(self, flag):
        self.requires_grad = flag


class FakePeftModel:
    """Mimics the PEFT behaviour that matters: set_adapter and load_adapter flip requires_grad."""
    def __init__(self):
        self.active_adapter = 'default'
        self.params = {'base.weight': FakeParam(False), 'l.lora_A.default.weight': FakeParam(True)}

    def parameters(self):
        return list(self.params.values())

    def named_parameters(self):
        return list(self.params.items())

    def load_adapter(self, path, adapter_name, is_trainable):
        self.params[f'l.lora_A.{adapter_name}.weight'] = FakeParam(True)

    def set_adapter(self, name):
        self.active_adapter = name
        for key, p in self.params.items():
            p.requires_grad = f'.{name}.' in key


class ReferenceAdapterTests(unittest.TestCase):
    def flags(self, model):
        return {k: p.requires_grad for k, p in model.params.items()}

    def test_attach_keeps_policy_trainable_and_reference_frozen(self):
        model = FakePeftModel()
        Q.attach_reference(model, Path('/nowhere/sft'))
        self.assertEqual(model.active_adapter, 'default')
        self.assertEqual(self.flags(model), {'base.weight': False, 'l.lora_A.default.weight': True,
                                             'l.lora_A.ref.weight': False})

    def test_switch_restores_adapter_and_flags(self):
        model = FakePeftModel()
        Q.attach_reference(model, Path('/nowhere/sft'))
        before = self.flags(model)
        with Q.reference_adapter(model):
            self.assertEqual(model.active_adapter, Q.REF_ADAPTER)
        self.assertEqual((model.active_adapter, self.flags(model)), ('default', before))

    def test_switch_restores_after_an_error(self):
        model = FakePeftModel()
        Q.attach_reference(model, Path('/nowhere/sft'))
        before = self.flags(model)
        with self.assertRaises(RuntimeError):
            with Q.reference_adapter(model):
                raise RuntimeError('OOM in reference forward')
        self.assertEqual((model.active_adapter, self.flags(model)), ('default', before))


class FakeOptim:
    def __init__(self, state):
        self.state = state

    def state_dict(self):
        return {'state': self.state}


class ResumeStateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        for name in ('step3', 'step3.gguf'):
            (self.out / name).mkdir() if name == 'step3' else (self.out / name).write_text('x')
        self.stream = contract_tasks.TaskStream(seed0=46000)
        for _ in range(4):
            self.stream.next()

    def tearDown(self):
        self.tmp.cleanup()

    def test_round_trip_without_optimizer_moments(self):
        path = Q.save_resume_state(self.out, 3, self.out / 'step3', self.out / 'step3.gguf',
                                   FakeOptim({}), self.stream, {'ref_adapter': '/sft'})
        state = Q.read_resume_state(path)
        self.assertEqual((state['step'], state['optimizer'], state['ref_adapter']), (3, None, '/sft'))
        again = contract_tasks.TaskStream.from_state(state['task_stream'])
        self.assertEqual(again.next(), self.stream.next())

    def test_optimizer_files_are_pruned_and_stale_state_refused(self):
        def fake_save(obj, path):
            Path(path).write_text(json.dumps(obj))
        paths = [Q.save_resume_state(self.out, s, self.out / 'step3', self.out / 'step3.gguf',
                                     FakeOptim({'m': s}), self.stream, {}, save_fn=fake_save)
                 for s in (1, 2, 3, 10)]
        kept = sorted(p.name for p in self.out.glob('optim-step*.pt'))
        self.assertEqual(kept, ['optim-step10.pt', 'optim-step3.pt'])
        self.assertEqual(Q.read_resume_state(paths[-1])['optimizer'], str(self.out / 'optim-step10.pt'))
        with self.assertRaises(SystemExit):
            Q.read_resume_state(paths[0])          # its optimizer file was pruned

    def test_missing_keys_or_files_refused(self):
        bad = self.out / 'bad.json'
        bad.write_text(json.dumps({'step': 1}))
        with self.assertRaises(SystemExit):
            Q.read_resume_state(bad)
        bad.write_text(json.dumps({'step': 1, 'adapter': str(self.out / 'gone'), 'gguf': str(self.out / 'step3.gguf'),
                                   'optimizer': None, 'task_stream': self.stream.state()}))
        with self.assertRaises(SystemExit):
            Q.read_resume_state(bad)


if __name__ == '__main__':
    unittest.main()
