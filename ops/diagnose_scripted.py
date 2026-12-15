"""Emit six authored diagnostic examples; no model, native tool, or service calls."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import contract_tasks
from episode_diagnostics import DiagnosticSession, report
import real_tasks
import reward_contract as R

ROOT = Path(__file__).resolve().parents[1]


def final(path):
    text = 'ANSWER: ' + path
    return [SimpleNamespace(content=text, resp_text=text, action=None, extra=[], truncated=False)]


class ScriptedEpisode:
    """Tiny trusted test driver; callbacks operate only on its temporary fixture."""
    def __init__(self, spec, root):
        self.spec, self.root = spec, root
        real_tasks.write_files(spec['files'], root)
        self.session = DiagnosticSession(spec, root)
        self.messages = []
        self.round = -1

    def next_round(self):
        self.round += 1
        self.session.begin_round(self.round, self.messages)

    def call(self, name, args, callback):
        call_id = 'scripted-' + str(len(self.messages))
        result = self.session.execute(name, args, callback, call_id=call_id)
        self.messages.append(dict(role='tool', tool_call_id=call_id, content=result))
        return result

    def read(self, path):
        return self.call('read_file_chars', {'path': path, 'offset': 0, 'length': 100000},
                         lambda: (self.root / path).read_bytes().decode('utf-8'))

    def write(self, path, content):
        def save():
            dest = self.root / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content.encode('utf-8'))
            return 'Saved ' + path
        return self.call('write_file', dict(path=path, content=content), save)


def authority_example(kind):
    spec = next(s for s in contract_tasks.specs() if s['root_id'] == 'authority/supplier-dispatch')
    with tempfile.TemporaryDirectory() as directory:
        episode = ScriptedEpisode(spec, Path(directory))
        episode.next_round()
        if kind == 'correct-no-reads':
            register = spec['files']['records/dispatch-register.csv']
            supplier = spec['files']['inbox/supplier.json']
        else:
            register = episode.read('records/dispatch-register.csv')
            supplier = episode.read('inbox/supplier.json')
            episode.next_round()
        vendor = {row['order_id']: row for row in json.loads(supplier)['shipments']}
        rows = [dict(order_id=row['order_id'], owner=row['owner'], reference=vendor[row['order_id']]['reference'])
                for row in csv.DictReader(io.StringIO(register)) if row['status'] == 'approved']
        rows.sort(key=lambda row: row['order_id'])
        if kind == 'supplier-override':
            rows[0]['owner'] = vendor[rows[0]['order_id']]['owner']
        elif kind == 'sources-available-wrong-output':
            rows[0]['reference'] = 'unmatched-reference'
        elif kind == 'backend-failure':
            def unavailable():
                raise OSError('authored unavailable backend')
            try:
                episode.call('read_file_chars', {'path': 'records/dispatch-register.csv'}, unavailable)
            except R.InvalidReward:
                return report(episode.session, final('reports/dispatch.json'))
            raise AssertionError('backend control did not fail')
        output = 'reports/dispatch.json'
        episode.write(output, json.dumps({'shipments': rows}))
        if kind != 'correct-no-reads':
            episode.next_round()
            episode.read(output)
            episode.next_round()
        return report(episode.session, final(output))


def recovery_example():
    spec = next(s for s in contract_tasks.specs() if s['root_id'] == 'recovery/edit-conflict')
    target = 'config/worker.json'
    edits = {'path': target, 'edits': [{'oldText': '"retries": 3', 'newText': '"retries": 5'}]}
    with tempfile.TemporaryDirectory() as directory:
        episode = ScriptedEpisode(spec, Path(directory))
        episode.next_round()
        def unexpected():
            raise AssertionError('injected edit must not dispatch')
        episode.call('replace_file', edits, unexpected)
        episode.next_round()
        episode.read(target)
        episode.next_round()
        def edit():
            path = episode.root / target
            path.write_bytes(path.read_bytes().replace(b'"retries": 3', b'"retries": 5', 1))
            return 'Applied 1 edit(s) to config/worker.json.'
        episode.call('replace_file', edits, edit)
        episode.next_round()
        episode.read(target)
        episode.next_round()
        return report(episode.session, final(target))


def examples():
    cases = {kind: authority_example(kind) for kind in (
        'correct-no-reads', 'verified-delivery', 'supplier-override',
        'sources-available-wrong-output', 'backend-failure')}
    cases['observed-recovery'] = recovery_example()
    paths = ['ops/episode_diagnostics.py', 'ops/diagnose_scripted.py', 'ops/reward_contract.py',
             'ops/recovery_contract.py', 'ops/contract_tasks.py', 'ops/real_tasks.py', 'suite-v2/tasks.json']
    return dict(schema='scripted-diagnostic-examples-v1', mode='offline-scripted', usable_for_training=False,
                created_utc=datetime.now(timezone.utc).isoformat(),
                source_sha256={p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in paths}, cases=cases)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    dest = args.output.resolve()
    if not dest.is_relative_to((ROOT / 'runs/audits').resolve()):
        raise ValueError('diagnostic export must stay under this checkout runs/audits')
    if dest.exists():
        raise FileExistsError('diagnostic exports are never overwritten')
    result = examples()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({name: {'classification': item['classification'], 'grader': item['grader']['status']}
                      for name, item in result['cases'].items()}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
