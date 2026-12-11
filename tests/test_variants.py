"""Seed-perturbed training variants and the dev holdout. Offline: no model, no network."""
import ast
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ops'))
import contract_tasks  # noqa: E402
import reward_contract as R  # noqa: E402
import variants as V  # noqa: E402

sys.path.insert(0, str(ROOT / 'holdout'))
import dev_holdout  # noqa: E402

ROOTS = sorted(V.GENERATORS)
SEEDS = list(range(46000, 46150))


def final_turn(text):
    return SimpleNamespace(content=text, resp_text=text, action=None, extra=[], truncated=False)


def workspace(root, files):
    for name, text in files.items():
        path = Path(root) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode('utf-8'))


def solved_files(spec):
    files = dict(spec['files'])
    for name, rule in spec['contract']['outputs'].items():
        exp = rule['expected']
        files[name] = exp if isinstance(exp, str) else json.dumps(exp, indent=2) + '\n'
    return files


class GeneratorTests(unittest.TestCase):
    def test_every_root_has_a_generator(self):
        self.assertEqual(sorted(s['root_id'] for s in contract_tasks.specs()), ROOTS)

    def test_variants_validate_and_are_deterministic(self):
        for root in ROOTS:
            for seed in SEEDS[:40]:
                with self.subTest(root=root, seed=seed):
                    a, b = V.make_variant(root, seed), V.make_variant(root, seed)
                    self.assertEqual(a, b)
                    R.validate_spec(a)
                    self.assertEqual(a['root_id'], root)
                    self.assertEqual(a['seed'], seed)
                    self.assertIn('ANSWER: ' + a['contract']['final_answer'], a['prompt'])

    def test_seeds_give_different_tasks(self):
        for root in ROOTS:
            prints = {V.fingerprint(V.make_variant(root, s)) for s in SEEDS}
            self.assertGreater(len(prints), len(SEEDS) * 0.95, root)

    def test_outputs_differ_from_sources(self):
        # A variant whose expected output equals its input would pay for doing nothing.
        for root in ROOTS:
            for seed in SEEDS[:40]:
                spec = V.make_variant(root, seed)
                for name, rule in spec['contract']['outputs'].items():
                    if name in spec['files'] and rule['kind'] == 'text_exact':
                        self.assertNotEqual(spec['files'][name], rule['expected'], (root, seed))

    def test_grader_controls_on_variants(self):
        """Correct work passes; untouched workspace and a wrong final line fail (recovery needs a live
        session, so it is covered by test_recovery_contract on the canonical root)."""
        for root in ROOTS:
            if root == 'recovery/edit-conflict':
                continue
            for seed in SEEDS[:25]:
                spec = V.make_variant(root, seed)
                answer = 'ANSWER: ' + spec['contract']['final_answer']
                with self.subTest(root=root, seed=seed), tempfile.TemporaryDirectory() as d:
                    workspace(d, solved_files(spec))
                    self.assertEqual(R.grade(spec, [final_turn(answer)], d).status, 'pass')
                    self.assertEqual(R.grade(spec, [final_turn('ANSWER: wrong.txt')], d).status, 'fail')
                with tempfile.TemporaryDirectory() as d:
                    workspace(d, spec['files'])
                    self.assertEqual(R.grade(spec, [final_turn(answer)], d).status, 'fail')

    def test_variant_expectations_follow_the_task_rules(self):
        for seed in SEEDS[:60]:
            orders = V.make_variant('table/order-revisions', seed)
            rows = [line.split(',') for line in orders['files']['data/orders.csv'].splitlines()[1:]]
            latest = {}
            for oid, rev, status, qty, unit in rows:
                if oid not in latest or int(rev) > int(latest[oid][0]):
                    latest[oid] = (rev, status, qty, unit)
            (expected,) = [r['expected'] for r in orders['contract']['outputs'].values()]
            self.assertEqual([o['order_id'] for o in expected['orders']],
                             sorted(k for k, v in latest.items() if v[1] == 'open'))

            facts = V.make_variant('facts/approved-revision', seed)
            records = json.loads(facts['files']['records/decisions.json'])['decisions']
            (want,) = [r['expected'] for r in facts['contract']['outputs'].values()]
            for field in ('budget_usd', 'owner', 'review_date'):
                approved = [d for d in records if d['field'] == field and d['status'] == 'approved']
                self.assertEqual(want[field], max(approved, key=lambda d: d['revision'])['value'])

    def test_unknown_root_and_bad_seed_refused(self):
        with self.assertRaises(R.InvalidReward):
            V.make_variant('nope/root', 1)
        with self.assertRaises(R.InvalidReward):
            V.make_variant(ROOTS[0], -1)


class TaskStreamTests(unittest.TestCase):
    def test_stream_rotates_roots_with_fresh_seeds(self):
        stream = contract_tasks.TaskStream(seed0=46000)
        drawn = [stream.next()[1] for _ in range(10)]
        self.assertEqual([d['seed'] for d in drawn], list(range(46000, 46010)))
        self.assertEqual([d['root_id'] for d in drawn[:5]], [d['root_id'] for d in drawn[5:]])
        self.assertEqual(len({d['root_id'] for d in drawn}), 5)
        canonical = {V.fingerprint(s) for s in contract_tasks.specs()}
        self.assertFalse(canonical & {V.fingerprint(d) for d in drawn})

    def test_fixed_roots_mode_replays_canonical_tasks(self):
        stream = contract_tasks.TaskStream(variants=False)
        self.assertEqual([stream.next()[1] for _ in range(5)], contract_tasks.specs())

    def test_state_round_trip_continues_the_same_sequence(self):
        a = contract_tasks.TaskStream(seed0=46000)
        for _ in range(7):
            a.next()
        b = contract_tasks.TaskStream.from_state(json.loads(json.dumps(a.state())))
        self.assertEqual([a.next() for _ in range(6)], [b.next() for _ in range(6)])

    def test_bad_state_refused(self):
        for state in ({}, {'index': -1, 'seed0': 0, 'variants': True}, {'index': 0, 'seed0': 0}):
            with self.assertRaises(R.InvalidReward):
                contract_tasks.TaskStream.from_state(state)

    def test_stream_refuses_reserved_holdout_seeds(self):
        stream = contract_tasks.TaskStream(seed0=V.RESERVED_HOLDOUT_SEEDS.start - 1)
        stream.next()
        with self.assertRaises(R.InvalidReward):
            stream.next()


class DevHoldoutTests(unittest.TestCase):
    def test_file_matches_a_fresh_build(self):
        on_disk = json.loads(dev_holdout.PATH.read_text(encoding='utf-8'))
        self.assertEqual(on_disk, json.loads(json.dumps(dev_holdout.build())))

    def test_load_checks_integrity_and_seed_range(self):
        tasks = dev_holdout.load()
        self.assertEqual(len(tasks), 5 * dev_holdout.PER_ROOT)
        self.assertEqual({t['root_id'] for t in tasks}, set(ROOTS))
        self.assertTrue(all(t['seed'] in V.RESERVED_HOLDOUT_SEEDS for t in tasks))
        data = json.loads(dev_holdout.PATH.read_text(encoding='utf-8'))
        data['tasks'][0]['prompt'] += ' '
        with tempfile.TemporaryDirectory() as d:
            changed = Path(d) / 'dev-holdout.json'
            changed.write_text(json.dumps(data), encoding='utf-8')
            original = dev_holdout.PATH
            dev_holdout.PATH = changed
            try:
                with self.assertRaises(R.InvalidReward):
                    dev_holdout.load()
            finally:
                dev_holdout.PATH = original

    def test_training_draws_never_equal_a_holdout_task(self):
        held = {V.fingerprint(t) for t in dev_holdout.load()}
        stream = contract_tasks.TaskStream(seed0=46000)
        drawn = {V.fingerprint(stream.next()[1]) for _ in range(2500)}
        self.assertFalse(held & drawn)

    def test_training_code_never_references_the_holdout(self):
        """No training module imports the holdout package or names its file (docstrings aside)."""
        for rel in ('ops/grpo_q4.py', 'ops/contract_tasks.py', 'ops/variants.py', 'ops/reward_contract.py',
                    'train.py', 'rl.py', 'rollout.py', 'tasks.py', 'ckpt.py'):
            tree = ast.parse((ROOT / rel).read_text(encoding='utf-8'))
            docstrings = {id(n.body[0].value) for n in ast.walk(tree)
                          if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))
                          and n.body and isinstance(n.body[0], ast.Expr)
                          and isinstance(n.body[0].value, ast.Constant)}
            for node in ast.walk(tree):
                with self.subTest(file=rel):
                    if isinstance(node, ast.Import):
                        self.assertFalse(any('holdout' in a.name for a in node.names))
                    elif isinstance(node, ast.ImportFrom):
                        self.assertNotIn('holdout', node.module or '')
                    elif (isinstance(node, ast.Constant) and isinstance(node.value, str)
                          and id(node) not in docstrings):
                        self.assertNotIn('dev-holdout', node.value)
                        self.assertNotIn('dev_holdout', node.value)


if __name__ == '__main__':
    unittest.main()
