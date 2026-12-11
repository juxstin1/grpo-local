"""Dev holdout: seed-perturbed instances of the five contract_v1 roots that training never sees.

What this is: 4 instances per root, drawn from variants.RESERVED_HOLDOUT_SEEDS, written once
to holdout/dev-holdout.json and only ever read by evaluation (ops/grpo_eval.py --split dev-holdout).
The training stream (ops/contract_tasks.TaskStream) refuses that seed range, and
tests/test_variants.py checks that no training module imports or opens this folder.

What this is not: confidential. The generator is public, so anyone with the repo can rebuild
these tasks. It measures "did the policy learn the task shape, not five answer files".
A confidential final evaluator is still open (see README, Evaluation integrity).

Rebuild (refuses to overwrite):  python -B holdout/dev_holdout.py --write
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PATH = HERE / 'dev-holdout.json'
VERSION = 'dev-holdout-v1'
PER_ROOT = 4

sys.path.insert(0, str(ROOT / 'ops'))
import contract_tasks  # noqa: E402
import reward_contract as R  # noqa: E402
import variants  # noqa: E402


def _digest(tasks) -> str:
    data = json.dumps(tasks, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(data).hexdigest()


def build() -> dict:
    start = variants.RESERVED_HOLDOUT_SEEDS.start
    tasks = []
    for i, root in enumerate(contract_tasks.specs()):
        for k in range(PER_ROOT):
            seed = start + i * 1000 + k
            assert seed in variants.RESERVED_HOLDOUT_SEEDS
            tasks.append(variants.make_variant(root['root_id'], seed))
    return {'version': VERSION, 'sealed': False,
            'note': 'Never trained on; not confidential. Seeds come from variants.RESERVED_HOLDOUT_SEEDS.',
            'tasks': tasks, 'tasks_sha256': _digest(tasks)}


def load() -> list[dict]:
    data = json.loads(PATH.read_text(encoding='utf-8'))
    if data.get('version') != VERSION or data.get('tasks_sha256') != _digest(data['tasks']):
        raise R.InvalidReward('dev holdout file changed or has the wrong version')
    for spec in data['tasks']:
        if spec['seed'] not in variants.RESERVED_HOLDOUT_SEEDS:
            raise R.InvalidReward('dev holdout task outside the reserved seed range')
        R.validate_spec(spec)
    return data['tasks']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--write', action='store_true')
    a = ap.parse_args()
    data = build()
    if not a.write:
        print(json.dumps({'tasks': len(data['tasks']), 'tasks_sha256': data['tasks_sha256']}))
        return
    with PATH.open('x', encoding='utf-8') as fh:
        fh.write(json.dumps(data, indent=1, ensure_ascii=False) + '\n')
    print(f'wrote {PATH.relative_to(ROOT)} ({len(data["tasks"])} tasks)')


if __name__ == '__main__':
    main()
