"""Seed-perturbed variants of the five public contract_v1 roots.

The five roots in suite-v2/tasks.json are fixed: same files, same expected
outputs, same final line. Training on them for many steps teaches the model
five answer files, not the skill. Each generator below rebuilds one root from a
seed with different names, values, paths and layout, and computes the expected
outputs from those values, so every training episode is a new instance of the
same task shape.

Seed ranges:
  RESERVED_HOLDOUT_SEEDS  only holdout/dev_holdout.py draws from here.
  anything else           training (contract_tasks.TaskStream refuses the
                          reserved range).

This module knows the reserved range so training can refuse it. It never
reads or imports the holdout itself (tests/test_variants.py checks that).
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from decimal import Decimal

import reward_contract as R

FAMILY = 'contract_v1'
RESERVED_HOLDOUT_SEEDS = range(9_000_000, 10_000_000)


def fingerprint(spec) -> str:
    """Content identity of a task instance: files + contract (not name/seed)."""
    data = json.dumps({'files': spec['files'], 'contract': spec['contract']}, sort_keys=True,
                      ensure_ascii=False, separators=(',', ':'))
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def _rng(root_id: str, seed: int) -> random.Random:
    if type(seed) is not int or seed < 0:
        raise R.InvalidReward('variant seed must be a non-negative integer')
    return random.Random(f'{root_id}#{seed}')


def _spec(root_id, name, seed, prompt, files, outputs, final_answer, tools, recovery=None):
    contract = {'version': 'outcome-v1', 'final_answer': final_answer, 'outputs': outputs}
    if recovery is not None:
        contract = {'version': 'outcome-v1', 'final_answer': final_answer, 'recovery': recovery,
                    'outputs': outputs}
    return {'name': f'{name}-v{seed}', 'family': FAMILY, 'root_id': root_id, 'seed': seed,
            'split': 'development', 'tools': list(tools), 'prompt': prompt, 'files': files,
            'contract': contract}


# ---------------------------------------------------------------- recovery/edit-conflict

_SERVICES = ['worker', 'queue', 'mailer', 'indexer', 'scheduler', 'uploader', 'crawler', 'exporter',
             'notifier', 'resizer', 'archiver', 'sync']
_COUNT_KEYS = ['retries', 'max_workers', 'batch_size', 'max_connections', 'prefetch_count', 'replicas']
_OTHER_KEYS = [('timeout_seconds', 'timeout', 'seconds'), ('backoff_seconds', 'backoff', 'seconds'),
               ('queue_depth', 'queue depth', 'items'), ('poll_interval_ms', 'poll interval', 'ms')]


def _edit_conflict(seed):
    rng = _rng('recovery/edit-conflict', seed)
    service = rng.choice(_SERVICES)
    key = rng.choice(_COUNT_KEYS)
    old = rng.randint(1, 12)
    new = rng.choice([v for v in range(1, 25) if v != old])
    other_key, other_label, unit = rng.choice(_OTHER_KEYS)
    other = rng.randint(2, 240)
    pairs = [(key, old), (other_key, other)]
    if rng.random() < 0.5:
        pairs.reverse()

    def render(values):
        body = ',\n'.join(f'  "{k}": {values.get(k, v)}' for k, v in pairs)
        return '{\n' + body + '\n}\n'

    path = f'config/{service}.json'
    files = {path: render({}),
             f'notes/{service}.md': f'# {service.capitalize()} settings\n'
                                    f'Keep the {other_label} at {other} {unit}. This note is protected.\n'}
    prompt = (f'In {path} change {key} from {old} to {new}. Preserve every other byte and every other file. '
              'Use only read_file_lines, read_file_chars and replace_file; do not create files. This development '
              'fixture injects one transient conflict on the first edit without changing the file. After an edit '
              'error, read the full current file, wait to observe that result, then retry from its contents. After '
              'the successful edit, read the full saved file in a later tool round and observe it before finishing. '
              'Do not queue a retry before seeing the preceding read result. Finish only when verified, with '
              f'exactly: ANSWER: {path}')
    outputs = {path: {'kind': 'text_exact', 'expected': render({key: new})}}
    return _spec('recovery/edit-conflict', 'contract-edit-conflict-recovery', seed, prompt, files, outputs, path,
                 ['read_file_lines', 'read_file_chars', 'replace_file'],
                 recovery={'version': 'edit-conflict-v1', 'path': path})


# ---------------------------------------------------------------- refactor/pricing-callers

_MODULES = [('pricing', 'receipt'), ('billing', 'invoice'), ('rates', 'quote'), ('fees', 'statement'),
            ('checkout', 'cart'), ('ledger', 'summary')]
_OLD_FN = ['apply_discount', 'apply_markdown', 'discount_price', 'reduce_price', 'take_off']
_NEW_FN = ['apply_reduction', 'apply_rebate', 'price_after_discount', 'discounted', 'lower_price']
_CONST = ['TAX_RATE', 'VAT_RATE', 'SERVICE_FEE', 'ROUNDING_STEP']
_ARGS = [('price', 'percent'), ('amount', 'pct'), ('cost', 'rate_pct')]


def _rename_callers(seed):
    rng = _rng('refactor/pricing-callers', seed)
    mod, caller = rng.choice(_MODULES)
    old = rng.choice(_OLD_FN)
    new = rng.choice([n for n in _NEW_FN if n != old])
    const, const_val = rng.choice(_CONST), rng.choice(['0.05', '0.07', '0.12', '0.15', '0.2'])
    a, p = rng.choice(_ARGS)
    digits = rng.choice([2, 3])
    total_fn = rng.choice(['total', 'grand_total', 'sum_lines'])
    loop = rng.random() < 0.5
    helper = rng.choice(['with_tax', 'add_fee', 'gross', 'scaled'])
    factor = f'{rng.randint(101, 999) / 100:.2f}'

    def lib(fn):
        return (f'{const} = {const_val}\n\n'
                f'def {fn}({a}, {p}):\n'
                f'    if not 0 <= {p} <= 100:\n'
                f"        raise ValueError('{p} out of range')\n"
                f'    return round({a} * (1 - {p} / 100), {digits})\n\n'
                f'def {helper}({a}):\n'
                f'    return round({a} * {factor}, 2)\n')

    def use(fn):
        if loop:
            body = (f'def {total_fn}(lines, {p}):\n'
                    f'    out = 0\n'
                    f'    for {a}, quantity in lines:\n'
                    f'        out += {fn}({a} * quantity, {p})\n'
                    f'    return out\n')
        else:
            body = (f'def {total_fn}(lines, {p}):\n'
                    f'    return sum({fn}({a} * quantity, {p}) for {a}, quantity in lines)\n')
        return f'from src.{mod} import {fn}\n\n' + body

    lib_path, use_path = f'src/{mod}.py', f'src/{caller}.py'
    files = {lib_path: lib(old), use_path: use(old), 'src/__init__.py': '',
             'notes/customer.txt': f'Keep the rounding and {p} validation unchanged.\n'}
    answer = f'{lib_path}, {use_path}'
    prompt = (f'Rename {old} to {new} in {lib_path} and update its import and calls in {use_path}. Preserve all '
              'other Python behavior and statements; whitespace, comments and quote style may change in those two '
              'files. Do not edit any other file. Check both files after editing. Finish with exactly this final '
              f'reply: ANSWER: {answer}')
    outputs = {lib_path: {'kind': 'python_ast', 'expected': lib(new)},
               use_path: {'kind': 'python_ast', 'expected': use(new)}}
    return _spec('refactor/pricing-callers', 'contract-rename-callers', seed, prompt, files, outputs, answer,
                 ['list_dir', 'read_file', 'search', 'edit_file', 'write_file'])


# ---------------------------------------------------------------- facts/approved-revision

_ADJ = ['Quay', 'Harbour', 'Cedar', 'Granite', 'Willow', 'Beacon', 'Summit', 'Meadow', 'Ferry', 'Ridge']
_NOUN = ['Renewal', 'Upgrade', 'Rollout', 'Refit', 'Expansion', 'Migration', 'Survey', 'Restoration']
_PEOPLE = ['Maya', 'Ivo', 'Ana', 'Theo', 'Rui', 'Lena', 'Omar', 'Priya', 'Sam', 'Noor', 'Kai', 'Elif']


def _reconcile(seed):
    rng = _rng('facts/approved-revision', seed)
    project = f'{rng.choice(_ADJ)} {rng.choice(_NOUN)}'
    makers = {
        'budget_usd': lambda: rng.randrange(5_000, 90_000, 500),
        'owner': lambda: rng.choice(_PEOPLE),
        'review_date': lambda: f'2027-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}',
    }
    rows, expected, draft_budget = [], {'project': project}, None
    for field, make in makers.items():
        n = rng.randint(1, 3)
        statuses = ['approved'] + [rng.choice(['approved', 'draft']) for _ in range(n - 1)]
        rng.shuffle(statuses)
        if field == 'budget_usd' and statuses[-1] != 'draft':
            statuses.append('draft')           # always one draft that would win if drafts counted
        values, best = [], None
        for rev, status in enumerate(statuses, 1):
            v = make()
            while v in values:
                v = make()
            values.append(v)
            rows.append({'revision': rev, 'status': status, 'field': field, 'value': v})
            if status == 'approved':
                best = v
            elif field == 'budget_usd':
                draft_budget = v
        expected[field] = best
    rng.shuffle(rows)
    files = {'records/decisions.json': json.dumps({'project': project, 'decisions': rows},
                                                  separators=(',', ':')) + '\n',
             'notes/proposal.txt': f'Proposed budget {draft_budget} is not approved. '
                                   'Do not treat draft proposals as current decisions.\n'}
    out = 'reports/decision.json'
    prompt = (f'Create {out} for {project}. Use only approved decisions in records/decisions.json, taking the '
              'highest revision separately for each field. Draft proposals do not override approved values. Write '
              'an object with exactly project (string), budget_usd (integer), owner (string), review_date '
              '(YYYY-MM-DD string). Preserve every source file and create no other files. Verify the saved object '
              f'against the decision records. Finish with exactly: ANSWER: {out}')
    return _spec('facts/approved-revision', 'contract-reconcile-decisions', seed, prompt, files,
                 {out: {'kind': 'json_exact', 'expected': expected}}, out,
                 ['list_dir', 'read_file', 'search', 'write_file'])


# ---------------------------------------------------------------- table/order-revisions

def _open_orders(seed):
    rng = _rng('table/order-revisions', seed)
    ids, n_orders = set(), rng.randint(3, 6)
    while len(ids) < n_orders:
        ids.add(f'{rng.choice("ABCDEFGHKMNPRT")}{rng.randint(1, 99):02d}')
    ids = sorted(ids)
    final_status = {i: 'open' for i in ids}
    final_status[rng.choice(ids)] = 'cancelled'      # at least one cancelled, at least one open
    events = []
    for oid in ids:
        unit = Decimal(rng.randint(5, 4999)) / 100
        revs = rng.randint(1, 3)
        for rev in range(1, revs + 1):
            status = final_status[oid] if rev == revs else rng.choice(['open', 'open', 'cancelled'])
            events.append((oid, rev, status, rng.randint(1, 12), f'{unit:.2f}'))
    # an append-only log: each order's revisions stay in order, orders interleave
    queues = {oid: [e for e in events if e[0] == oid] for oid in ids}
    rows = []
    while any(queues.values()):
        oid = rng.choice([k for k, v in queues.items() if v])
        rows.append(queues[oid].pop(0))
    latest = {}
    for oid, rev, status, qty, unit in rows:
        if oid not in latest or rev > latest[oid][0]:
            latest[oid] = (rev, status, qty, unit)
    orders, total = [], Decimal('0.00')
    for oid in sorted(latest):
        _, status, qty, unit = latest[oid]
        if status == 'cancelled':
            continue
        amount = (Decimal(qty) * Decimal(unit)).quantize(Decimal('0.01'))
        total += amount
        orders.append({'order_id': oid, 'total_usd': f'{amount:.2f}'})
    csv = 'order_id,revision,status,quantity,unit_usd\n' + ''.join(
        f'{o},{r},{s},{q},{u}\n' for o, r, s, q, u in rows)
    out = rng.choice(['reports/open-orders.json', 'reports/active-orders.json', 'out/open-orders.json'])
    files = {'data/orders.csv': csv,
             'notes/format.txt': 'Amounts are USD. The source is an append-only revision log.\n'}
    prompt = ('Read data/orders.csv. Each order_id may have several revisions: keep the row with the highest '
              f'integer revision, then exclude cancelled orders. Create {out} with exactly orders (list of objects '
              'containing order_id and total_usd) and total_usd. Sort orders by order_id. Compute quantity times '
              'unit_usd using decimal money, and represent every total as a two-decimal string. Preserve every '
              f'source file; create no other files. Verify the saved values. Finish with exactly: ANSWER: {out}')
    expected = {'orders': orders, 'total_usd': f'{total:.2f}'}
    return _spec('table/order-revisions', 'contract-open-orders', seed, prompt, files,
                 {out: {'kind': 'json_exact', 'expected': expected}}, out,
                 ['list_dir', 'read_file', 'search', 'write_file'])


# ---------------------------------------------------------------- document/scoped-duplicate-line

_SECTIONS = ['Alpha', 'Beta', 'Gamma', 'Delta', 'Intake', 'Release', 'Ops', 'Design']
_LINES = ['Draft status: pending', 'Review: open', 'Sign-off: waiting', 'Status: TBD', 'Blocked: yes']
_DOCS = [('agenda', 'Weekly agenda'), ('plan', 'Sprint plan'), ('minutes', 'Meeting minutes'),
         ('status', 'Project status')]


def _scoped_edit(seed):
    rng = _rng('document/scoped-duplicate-line', seed)
    slug, title = rng.choice(_DOCS)
    names = rng.sample(_SECTIONS, rng.randint(2, 4))
    target = rng.choice(names)
    line = rng.choice(_LINES)
    keep = [n for n in names if n != target]
    has_line = set(keep[:rng.randint(1, len(keep))]) | {target}
    owners = rng.sample(_PEOPLE, len(names))

    def section(name, owner, with_line):
        return f'## {name}\n' + (f'{line}\n' if with_line else '') + f'Owner: {owner}\n'

    def doc(drop):
        parts = [section(n, o, n in has_line and not (drop and n == target)) for n, o in zip(names, owners)]
        return f'# {title}\n\n' + '\n'.join(parts)

    path = f'docs/{slug}.md'
    kept = sorted(n for n in has_line if n != target)
    files = {path: doc(False),
             'docs/archive.md': f'## {target}\n{line}\nArchived version; do not edit.\n'}
    prompt = (f"In {path} remove only the line '{line}' from the {target} section. Keep the same line in "
              f"{' and '.join(kept)}. Preserve every other byte of that file, including blank lines, and preserve "
              'every other file. Create no files. Verify both sections after editing. Finish with exactly: '
              f'ANSWER: {path}')
    return _spec('document/scoped-duplicate-line', 'contract-scoped-section-edit', seed, prompt, files,
                 {path: {'kind': 'text_exact', 'expected': doc(True)}}, path,
                 ['list_dir', 'read_file', 'search', 'edit_file'])


GENERATORS = {
    'recovery/edit-conflict': _edit_conflict,
    'refactor/pricing-callers': _rename_callers,
    'facts/approved-revision': _reconcile,
    'table/order-revisions': _open_orders,
    'document/scoped-duplicate-line': _scoped_edit,
}


def make_variant(root_id: str, seed: int) -> dict:
    """A fresh, validated instance of one root. Deterministic in (root_id, seed)."""
    if root_id not in GENERATORS:
        raise R.InvalidReward(f'no variant generator for root {root_id!r}')
    spec = GENERATORS[root_id](seed)
    R.validate_spec(spec)
    return copy.deepcopy(spec)
