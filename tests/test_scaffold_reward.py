"""Scaffold reward (tasks.py) and checkpoint bookkeeping (ckpt.py). Offline: no model."""
import json
from pathlib import Path
import random
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ckpt  # noqa: E402
from schema import Turn  # noqa: E402
import tasks as T  # noqa: E402

ENV = T.MockEnv()


def act(tool, arg):
    """A tool turn with the observation MockEnv really returns."""
    return Turn(resp_text=f'{{"tool": "{tool}", "arg": "{arg}"}}', obs_text=ENV.step(tool, arg))


def answer(text, truncated=False):
    return Turn(resp_text=f'ANSWER: {text}', truncated=truncated)


def task(name):
    (t,) = [t for t in T.make_tasks() if t.name == name]
    return t


class ToolDisciplineRewardTests(unittest.TestCase):
    def setUp(self):
        self.hop2 = task('hop2-grep')

    def score(self, turns, done=True):
        return self.hop2.reward_fn(turns, done)

    def test_real_lookup_then_answer_earns_full_credit(self):
        self.assertEqual(self.score([act('grep', 'pan'), answer('ui')]), 1.0)

    def test_junk_tool_call_and_a_guess_is_only_half(self):
        self.assertEqual(self.score([act('lookup', 'zzz'), answer('ui')]), 0.5)

    def test_echoed_argument_is_not_evidence(self):
        # MockEnv says "no matches for ui_thread.cpp": the evidence text came from the model itself.
        self.assertEqual(self.score([act('grep', 'ui_thread.cpp'), answer('ui')]), 0.5)

    def test_answer_in_the_same_turn_as_a_tool_call_earns_nothing(self):
        both = Turn(resp_text='{"tool": "grep", "arg": "pan"}\nANSWER: ui', obs_text=ENV.step('grep', 'pan'))
        self.assertEqual(self.score([both]), 0.0)
        self.assertEqual(self.score([act('grep', 'pan'), both]), 0.0)

    def test_unfinished_truncated_or_stale_answers_earn_nothing(self):
        self.assertEqual(self.score([act('grep', 'pan'), answer('ui')], done=False), 0.0)
        self.assertEqual(self.score([act('grep', 'pan'), answer('ui', truncated=True)]), 0.0)
        self.assertEqual(self.score([answer('ui'), act('grep', 'pan')]), 0.0)   # answer before the last turn
        self.assertEqual(self.score([act('grep', 'pan'), answer('audio')]), 0.0)

    def test_tool_form_echo_exploit_closed(self):
        form = task('tool-form')
        g = form.ground_truth
        self.assertEqual(form.reward_fn([act('lookup', 'gain'), answer(g)], True), 1.0)
        self.assertEqual(form.reward_fn([act('lookup', f'gain = {g}'), answer(g)], True), 0.5)

    def test_hop1_needs_the_exact_terminal_answer(self):
        hop1 = task('hop1-lookup')
        self.assertEqual(hop1.reward_fn([act('lookup', 'delay_ms'), answer('240')], True), 1.0)
        self.assertEqual(hop1.reward_fn([act('lookup', 'delay_ms'), answer('240', truncated=True)], True), 0.0)


class CheckpointTests(unittest.TestCase):
    def test_due_every_n_and_on_the_last_step(self):
        self.assertEqual([s for s in range(1, 26) if ckpt.due(s, 10, 25)], [10, 20, 25])
        self.assertEqual([s for s in range(1, 4) if ckpt.due(s, 0, 3)], [3])

    def test_meta_round_trip_restores_python_rng(self):
        with tempfile.TemporaryDirectory() as d:
            folder = ckpt.step_dir(d, 'smoke', 7)
            (folder / 'adapter').mkdir(parents=True)
            (folder / 'optim.pt').write_bytes(b'')
            random.seed(123)
            ckpt.write_meta(folder, 7, {'lr': 1e-5})
            expected = [random.random() for _ in range(3)]
            random.seed(999)
            meta = ckpt.read_meta(folder)
            ckpt.restore_python_rng(json.loads(json.dumps(meta)))
            self.assertEqual((meta['step'], meta['config']), (7, {'lr': 1e-5}))
            self.assertEqual([random.random() for _ in range(3)], expected)

    def test_incomplete_checkpoint_refused(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            with self.assertRaises(SystemExit):
                ckpt.read_meta(folder)                  # no meta.json: save died part way
            ckpt.write_meta(folder, 1, {})
            with self.assertRaises(SystemExit):
                ckpt.read_meta(folder)                  # meta but no adapter/optimizer


if __name__ == '__main__':
    unittest.main()
