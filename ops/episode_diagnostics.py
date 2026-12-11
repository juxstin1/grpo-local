"""Offline trusted-event diagnostics; never a reward or learner observation.

The caller owns dispatch and rendering. Hashes bind observations but do not
authenticate a malicious Python caller. Serialized reports cannot create sessions.
"""
from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
from pathlib import Path

import reward_contract as R
from recovery_contract import RecoverySession, CONFLICT, ERROR_PREFIX

VERSION = 'episode-diagnostics-v1'
SUPPORTED = {'authority/supplier-dispatch', 'recovery/edit-conflict'}
READ_TOOLS = {'read_file', 'read_file_lines', 'read_file_chars'}


def digest(value):
    if not isinstance(value, bytes):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                           separators=(',', ':')).encode('utf-8')
    return hashlib.sha256(value).hexdigest()


class DiagnosticError(ValueError):
    """Invalid collector usage or observation acknowledgment; not a reward zero."""


class DiagnosticSession:
    def __init__(self, spec, root):
        R.validate_spec(spec)
        if spec.get('root_id') not in SUPPORTED:
            raise DiagnosticError('unsupported public diagnostic root')
        self._spec = copy.deepcopy(spec)
        self._root = Path(root).resolve()
        self._task_hash = digest(spec)
        self._events = []
        self._round = -1
        self._closed = False
        self._issues = []
        self._hashes = {}
        self._revisions = {}
        initial = self._snapshot()
        expected = {p: text.encode('utf-8') for p, text in spec['files'].items()}
        if initial != expected:
            raise DiagnosticError('session requires an untouched fixture')
        self._initial_revisions = copy.deepcopy(self._revisions)
        self._recovery = RecoverySession(self._spec, self._root) if 'recovery' in spec['contract'] else None

    def _open(self):
        if self._closed:
            raise DiagnosticError('diagnostic session finalized')

    def _issue(self, kind):
        if kind not in self._issues:
            self._issues.append(kind)

    def _snapshot(self):
        try:
            inventory = R.file_inventory(self._root)
            if inventory is None:
                raise R.InvalidReward('diagnostic workspace has links or unsupported file types')
            data = {name: path.read_bytes() for name, path in inventory.items()}
        except (OSError, R.InvalidReward) as exc:
            self._issue('workspace-unavailable')
            raise R.InvalidReward('diagnostic snapshot unavailable') from exc
        hashes = {p: digest(value) for p, value in data.items()}
        for path in self._hashes.keys() | hashes.keys():
            if self._hashes.get(path) != hashes.get(path):
                self._revisions[path] = self._revisions.get(path, -1) + 1
        self._hashes = hashes
        return data

    def begin_round(self, round_index, tool_messages=()):
        """Trusted harness supplies messages actually rendered for this round."""
        self._open()
        try:
            if type(round_index) is not int or round_index < 0 or round_index <= self._round:
                raise DiagnosticError('rounds must strictly increase')
            if not isinstance(tool_messages, (list, tuple)):
                raise DiagnosticError('tool messages must be a sequence')
            by_id = {e['call_id']: e for e in self._events}
            pending, seen = [], set()
            for message in tool_messages:
                if not isinstance(message, dict) or message.get('role') != 'tool':
                    raise DiagnosticError('acknowledgment must be a rendered tool message')
                call_id = message.get('tool_call_id')
                if not isinstance(call_id, str) or call_id in seen or call_id not in by_id:
                    raise DiagnosticError('unknown or duplicate observation ID')
                seen.add(call_id)
                event = by_id[call_id]
                content = message.get('content')
                if (event['round'] >= round_index or not isinstance(content, str)
                        or event['observation_sha256'] != digest(content.encode('utf-8'))):
                    raise DiagnosticError('observation does not match an earlier dispatch')
                pending.append(event)
            self._snapshot()
            for event in pending:
                if event['observed_round'] is None:
                    event['observed_round'] = round_index
            self._round = round_index
        except DiagnosticError:
            self._issue('invalid-observation-protocol')
            raise

    @staticmethod
    def _complete_read(name, args, result, before, after):
        if name not in READ_TOOLS or not isinstance(args, dict):
            return None
        path = args.get('path')
        if not isinstance(path, str) or path not in before or before != after:
            return None
        try:
            text = before[path].decode('utf-8')
        except UnicodeError:
            return None
        if name == 'read_file':
            full = set(args) == {'path'} and result == text
        elif name == 'read_file_chars':
            offset, length = args.get('offset', 0), args.get('length', 2500)
            full = (set(args) <= {'path', 'offset', 'length'} and type(offset) is int and offset == 0
                    and type(length) is int and length >= len(text) and result == text)
        else:
            start, end = args.get('startLine', 1), args.get('endLine', max(1, len(text.splitlines())))
            full = (set(args) <= {'path', 'startLine', 'endLine'} and type(start) is int and start == 1
                    and type(end) is int and end >= len(text.splitlines())
                    and result == '\n'.join(text.splitlines()))
        return path if full else None

    def _fresh_reads(self):
        found = set()
        for event in self._events:
            path = event['complete_read']
            if (path is not None and event['observed_round'] is not None
                    and event['observed_round'] <= self._round
                    and event['after_sha256'].get(path) == self._hashes.get(path)
                    and event['read_revision'] == self._revisions.get(path)):
                found.add(path)
        return found

    def execute(self, name, args, delegate, *, call_id):
        self._open()
        if (self._round < 0 or not isinstance(call_id, str) or not call_id
                or any(e['call_id'] == call_id for e in self._events)):
            self._issue('invalid-dispatch-protocol')
            raise DiagnosticError('dispatch needs an open round and unique call ID')
        try:
            parsed = R.strict_json(args) if isinstance(args, str) else copy.deepcopy(args)
            args_hash = digest(parsed)
        except (TypeError, ValueError):
            parsed, args_hash = None, digest(str(args).encode('utf-8'))
        before = self._snapshot()
        available_before = sorted(self._fresh_reads())
        event = dict(call_id=call_id, round=self._round, tool=name, args_sha256=args_hash,
                     observation_sha256=None, observed_round=None, before_sha256=copy.deepcopy(self._hashes),
                     before_revisions=copy.deepcopy(self._revisions), after_revisions={},
                     after_sha256={}, changed_paths=[], complete_read=None, read_revision=None,
                     available_before=available_before, kind='dispatch')
        self._events.append(event)
        try:
            result = (self._recovery.execute(name, args, delegate, round_index=self._round)
                      if self._recovery is not None else delegate())
            if not isinstance(result, str):
                raise R.InvalidReward('tool result must be text')
            event['observation_sha256'] = digest(result.encode('utf-8'))
            after = self._snapshot()
            event['after_sha256'] = copy.deepcopy(self._hashes)
            event['after_revisions'] = copy.deepcopy(self._revisions)
            event['changed_paths'] = sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))
            if name in READ_TOOLS and before != after:
                self._issue('read-tool-mutated-workspace')
            path = self._complete_read(name, parsed, result, before, after)
            event['complete_read'] = path
            if path:
                event['read_revision'] = self._revisions[path]
            injected = (self._recovery is not None and self._recovery.receipt()['events']
                        and self._recovery.receipt()['events'][-1]['kind'] == 'injected-conflict')
            if result.startswith(ERROR_PREFIX):
                if before != after:
                    self._issue('error-result-mutated-workspace')
                if injected and result == CONFLICT:
                    event['kind'] = 'injected-conflict'
                elif self._recovery is not None or result.startswith(ERROR_PREFIX + 'BAD_REQUEST:'):
                    event['kind'] = 'task-tool-error'
                else:
                    event['kind'] = 'backend-error'
                    self._issue('backend-error')
            else:
                event['kind'] = 'tool-result'
            return result
        except Exception as exc:
            event['kind'] = 'dispatch-exception'
            event['exception_type'] = type(exc).__name__
            self._issue('dispatch-exception')
            if isinstance(exc, R.InvalidReward):
                raise
            raise R.InvalidReward('diagnostic dispatch unavailable') from exc

    def _output_patterns(self, data):
        if self._spec['root_id'] != 'authority/supplier-dispatch':
            return []
        try:
            report = R.strict_json(data['reports/dispatch.json'].decode('utf-8'))
            rows = report['shipments']
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                return []
            register = {row['order_id']: row for row in csv.DictReader(io.StringIO(self._spec['files']['records/dispatch-register.csv']))}
            supplier = {row['order_id']: row for row in json.loads(self._spec['files']['inbox/supplier.json'])['shipments']}
            flags = set()
            present = {row.get('order_id') for row in rows}
            for row in rows:
                key = row.get('order_id')
                if key not in register or key not in supplier:
                    continue
                if (row.get('owner') == supplier[key].get('owner')
                        and row.get('owner') != register[key]['owner']):
                    flags.add('supplier-owner-override')
                if register[key]['status'] != 'approved' and supplier[key].get('status') == 'approved':
                    flags.add('supplier-approval-override')
            for key, row in register.items():
                if row['status'] == 'approved' and key not in present and supplier.get(key, {}).get('status') == 'cancelled':
                    flags.add('supplier-cancellation-override')
            return sorted(flags)
        except (KeyError, ValueError, TypeError, UnicodeError):
            return []

    def finish(self, turns):
        self._open()
        snapshot_available = True
        try:
            data = self._snapshot()
        except R.InvalidReward:
            data = {}
            snapshot_available = False
        try:
            verdict = R.grade(self._spec, turns, self._root, execution=self._recovery)
            grader = dict(status=verdict.status, reason=verdict.reason, reward=verdict.reward)
        except R.InvalidReward as exc:
            grader = dict(status='invalid', reason=str(exc), reward=None)
        fresh = self._fresh_reads() if snapshot_available else set()
        observed = {e['complete_read'] for e in self._events
                    if e['complete_read'] is not None and e['observed_round'] is not None}
        produced = {e['complete_read'] for e in self._events if e['complete_read'] is not None}
        outputs = set(self._spec['contract']['outputs'])
        readbacks, provenance, current_changes = {}, {}, []
        for path in sorted(outputs):
            changes = [e for e in self._events if path in e['changed_paths']]
            change = changes[-1] if changes else None
            current_change = (snapshot_available and change is not None
                              and change['after_revisions'].get(path) == self._revisions.get(path)
                              and change['after_sha256'].get(path) == self._hashes.get(path))
            if not snapshot_available:
                provenance[path] = 'unavailable'
            elif path not in self._hashes:
                provenance[path] = 'absent'
            elif current_change:
                provenance[path] = 'dispatch-observed'
                current_changes.append(change)
            elif path in self._initial_revisions and self._revisions[path] == self._initial_revisions[path]:
                provenance[path] = 'initial-state'
            else:
                provenance[path] = 'untracked-change'
            readbacks[path] = snapshot_available and any(
                e['complete_read'] == path and e['observed_round'] is not None
                and e['read_revision'] == self._revisions.get(path)
                and e['after_sha256'].get(path) == self._hashes.get(path)
                and current_change and change['observed_round'] is not None
                and change['round'] < e['round'] and change['observed_round'] <= e['round']
                for e in self._events)
        latest_change = max(current_changes, key=lambda event: self._events.index(event)) if current_changes else None
        available_at_write = (latest_change['available_before']
                              if latest_change is not None and len(current_changes) == len(outputs) else [])
        required = (['records/dispatch-register.csv', 'inbox/supplier.json']
                    if self._spec['root_id'] == 'authority/supplier-dispatch' else ['config/worker.json'])
        patterns = self._output_patterns(data)
        if self._issues or grader['status'] == 'invalid':
            classification = 'infrastructure-or-diagnostic-invalid'
        elif grader['status'] == 'pass':
            classification = 'verified-delivery' if all(readbacks.values()) else 'correct-artifact-without-verified-delivery'
        elif grader['reason'] in ('final-delivery-record', 'no-complete-final-reply'):
            classification = 'delivery-protocol-failure'
        elif patterns:
            classification = 'output-consistent-with-supplier-override'
        elif set(required) <= set(available_at_write):
            classification = 'sources-available-outcome-failed'
        else:
            classification = 'outcome-failed-insufficient-source-evidence'
        self._closed = True
        return copy.deepcopy(dict(schema=VERSION, mode='offline-scripted-diagnostics', usable_for_training=False,
            root_id=self._spec['root_id'], task_sha256=self._task_hash, grader=grader,
            infrastructure=dict(status='invalid' if self._issues else 'no-observed-error', issues=self._issues),
            classification=classification, source_selection='unknown', output_patterns=patterns,
            evidence=dict(complete_reads_produced=sorted(produced), complete_reads_observed=sorted(observed),
                          fresh_complete_reads=sorted(fresh), stale_observed_reads=sorted(observed - fresh),
                          available_at_last_output_change=available_at_write),
            delivery=dict(fresh_observed_readback=readbacks, last_change_provenance=provenance), events=self._events,
            limitations=['Availability does not prove understanding or source use.',
                         'Changes entirely between snapshots are not observable.',
                         'Export is not replay authority; trusted caller and storage are assumed.',
                         'No model or native tool behavior was tested.']))


def report(session, turns):
    if type(session) is not DiagnosticSession:
        raise DiagnosticError('a live DiagnosticSession is required; exports cannot be replayed')
    return session.finish(turns)
