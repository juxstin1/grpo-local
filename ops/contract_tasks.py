"""Public development roots. Not a sealed benchmark or evidence of model ability."""
from __future__ import annotations
import copy
import json
import hashlib
from pathlib import Path
import reward_contract as R
import variants

FAMILY = 'contract_v1'
ROOT = Path(__file__).resolve().parents[1]


def suite_metadata():
    paths = [ROOT / 'suite-v2/tasks.json', Path(__file__), ROOT / 'ops/reward_contract.py',
             ROOT / 'ops/recovery_contract.py', ROOT / 'ops/grpo_q4.py', ROOT / 'ops/variants.py']
    return {'version': json.loads(paths[0].read_text(encoding='utf-8'))['version'], 'sealed': False,
            'source_sha256': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}


def specs():
    tasks = json.loads((ROOT / 'suite-v2/tasks.json').read_text(encoding='utf-8'))['tasks']
    seen = set()
    for task in tasks:
        if task['root_id'] in seen:
            raise R.InvalidReward('duplicate development root')
        seen.add(task['root_id'])
        R.validate_spec(task)
    return copy.deepcopy(tasks)


def make_task(spec, Task, *, execution=None):
    R.validate_spec(spec)
    return Task(name=spec['name'], family=FAMILY, prompt=spec['prompt'],
                tools=spec['tools'], ground_truth='',
                reward=lambda turns, ws: R.grade(spec, turns, ws.root, execution=execution).reward,
                meta={'seed': spec['seed'], 'native': True, 'root_id': spec['root_id'],
                      'split': 'development', 'reward_contract': 'outcome-v1'})


class TaskStream:
    """Training stream over the development roots, one root per draw in rotation.

    variants=True (training default): each draw is a fresh seed-perturbed instance of its root
    (ops/variants.py), seed = seed0 + index, so no instance repeats and the run never sees the
    same answer files twice. Seeds in variants.RESERVED_HOLDOUT_SEEDS are refused: that range
    belongs to holdout/dev_holdout.py, which training code never reads.

    variants=False replays the five fixed roots (the pre-2026-12-11 behaviour). Repetitions do not
    create new coverage; use it only to reproduce old runs.

    state()/from_state() carry the position across a resume so task order continues.
    """
    def __init__(self, seed0: int = 46000, variants: bool = True):
        if type(seed0) is not int or seed0 < 0:
            raise R.InvalidReward('stream seed0 must be a non-negative integer')
        self.tasks = specs()
        self.index = 0
        self.seed0 = seed0
        self.variants = variants

    def next(self):
        root = self.tasks[self.index % len(self.tasks)]
        seed = self.seed0 + self.index
        self.index += 1
        if not self.variants:
            return FAMILY, copy.deepcopy(root)
        if seed in variants.RESERVED_HOLDOUT_SEEDS:
            raise R.InvalidReward('training stream reached the reserved holdout seed range')
        return FAMILY, variants.make_variant(root['root_id'], seed)

    def state(self) -> dict:
        return {'index': self.index, 'seed0': self.seed0, 'variants': self.variants}

    @classmethod
    def from_state(cls, state: dict) -> 'TaskStream':
        if not isinstance(state, dict) or set(state) != {'index', 'seed0', 'variants'}:
            raise R.InvalidReward('invalid task stream state')
        stream = cls(seed0=state['seed0'], variants=state['variants'])
        if type(state['index']) is not int or state['index'] < 0:
            raise R.InvalidReward('invalid task stream index')
        stream.index = state['index']
        return stream
