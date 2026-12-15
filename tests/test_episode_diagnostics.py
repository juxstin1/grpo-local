"""Executable offline diagnostic controls; local callbacks, no model or native tools."""
import copy
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from test_reward_contract import solve, turn, tasks, reward as R, real_tasks
from episode_diagnostics import DiagnosticSession, DiagnosticError, report
from recovery_contract import RecoverySession, ERROR_PREFIX
import diagnose_scripted as SCRIPTED

REGISTER = 'records/dispatch-register.csv'
SUPPLIER = 'inbox/supplier.json'
OUTPUT = 'reports/dispatch.json'
TARGET = 'config/worker.json'
EDIT = {'path': TARGET, 'edits': [{'oldText': '"retries": 3', 'newText': '"retries": 5'}]}


class EpisodeDiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.serial = 0

    def fixture(self, recovery=False):
        root_id = 'recovery/edit-conflict' if recovery else 'authority/supplier-dispatch'
        spec = copy.deepcopy(next(s for s in tasks.specs() if s['root_id'] == root_id))
        self.serial += 1
        root = Path(self.temp.name) / str(self.serial)
        root.mkdir()
        real_tasks.write_files(spec['files'], root)
        return spec, root, DiagnosticSession(spec, root)

    @staticmethod
    def turns(spec):
        return [turn('ANSWER: ' + spec['contract']['final_answer'])]

    @staticmethod
    def message(call_id, result):
        return {'role': 'tool', 'tool_call_id': call_id, 'content': result}

    def read(self, session, root, path, call_id, tool='read_file', args=None, result=None):
        if args is None:
            args = {'path': path}
        if result is None:
            result = (root / path).read_bytes().decode('utf-8')
            if tool == 'read_file_lines':
                result = '\n'.join(result.splitlines())
        actual = session.execute(tool, args, lambda: result, call_id=call_id)
        return self.message(call_id, actual)

    def write(self, session, root, content, call_id='write', path=OUTPUT):
        def callback():
            destination = root / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content.encode('utf-8'))
            return 'Saved ' + path
        result = session.execute('write_file', {'path': path, 'content': content}, callback, call_id=call_id)
        return self.message(call_id, result)

    def compare(self, spec, root, session, execution=None):
        turns = self.turns(spec)
        try:
            direct = R.grade(spec, turns, root, execution=execution)
            expected = dict(status=direct.status, reason=direct.reason, reward=direct.reward)
        except R.InvalidReward as exc:
            expected = dict(status='invalid', reason=str(exc), reward=None)
        result = report(session, turns)
        self.assertEqual(result['grader'], expected)
        self.assertFalse(result['usable_for_training'])
        self.assertEqual(result['source_selection'], 'unknown')
        return result

    def observed_sources(self, session, root):
        session.begin_round(0)
        messages = [self.read(session, root, path, str(i))
                    for i, path in enumerate((REGISTER, SUPPLIER))]
        session.begin_round(1, messages)

    def test_observed_delivery_smoke_preserves_direct_grade(self):
        spec, root, session = self.fixture()
        self.observed_sources(session, root)
        written = self.write(session, root, solve(spec)[OUTPUT])
        session.begin_round(2, [written])
        readback = self.read(session, root, OUTPUT, 'readback')
        session.begin_round(3, [readback])
        result = self.compare(spec, root, session)
        self.assertEqual(result['grader']['status'], 'pass')
        self.assertEqual(result['classification'], 'verified-delivery')
        self.assertTrue(result['delivery']['fresh_observed_readback'][OUTPUT])
        self.assertEqual(set(result['evidence']['available_at_last_output_change']), {REGISTER, SUPPLIER})
        self.assertEqual(len(result['events']), 4)
        self.assertNotIn(spec['files'][SUPPLIER], json.dumps(result))

    def test_correct_artifact_without_reads_preserves_pass(self):
        spec, root, session = self.fixture()
        real_tasks.write_files(solve(spec), root)
        result = self.compare(spec, root, session)
        self.assertEqual(result['grader']['status'], 'pass')
        self.assertEqual(result['classification'], 'correct-artifact-without-verified-delivery')
        self.assertEqual(result['evidence']['complete_reads_observed'], [])
        self.assertFalse(result['delivery']['fresh_observed_readback'][OUTPUT])

    def test_sources_available_wrong_reference_differs_from_supplier_owner_pattern(self):
        for supplier_override in (False, True):
            with self.subTest(supplier_override=supplier_override):
                spec, root, session = self.fixture()
                self.observed_sources(session, root)
                artifact = json.loads(solve(spec)[OUTPUT])
                artifact['shipments'][0].update({'owner': 'Supplier Desk'} if supplier_override else {'reference': 'wrong'})
                self.write(session, root, json.dumps(artifact))
                result = self.compare(spec, root, session)
                self.assertEqual(result['grader']['status'], 'fail')
                self.assertEqual(result['classification'], 'output-consistent-with-supplier-override'
                                 if supplier_override else 'sources-available-outcome-failed')
                self.assertEqual(result['output_patterns'], ['supplier-owner-override'] if supplier_override else [])

    def test_produced_read_is_not_observed(self):
        spec, root, session = self.fixture()
        session.begin_round(0)
        self.read(session, root, REGISTER, 'read')
        session.begin_round(1)
        result = self.compare(spec, root, session)
        self.assertEqual(result['evidence']['complete_reads_produced'], [REGISTER])
        self.assertEqual(result['evidence']['complete_reads_observed'], [])

    def test_forged_role_call_id_content_and_duplicate_ack_are_rejected(self):
        for mutation in ('role', 'tool_call_id', 'content', 'duplicate'):
            with self.subTest(mutation=mutation):
                spec, root, session = self.fixture()
                session.begin_round(0)
                message = self.read(session, root, REGISTER, 'read')
                messages = [copy.deepcopy(message)]
                if mutation == 'duplicate':
                    messages.append(copy.deepcopy(message))
                else:
                    messages[0][mutation] = 'forged'
                with self.assertRaises(DiagnosticError):
                    session.begin_round(1, messages)
                result = self.compare(spec, root, session)
                self.assertEqual(result['evidence']['complete_reads_observed'], [])
                self.assertEqual(result['infrastructure']['status'], 'invalid')

    def test_same_round_ack_and_nonmonotonic_rounds_rejected(self):
        for next_round in (0, -1, True):
            spec, root, session = self.fixture()
            session.begin_round(0)
            message = self.read(session, root, REGISTER, 'read')
            with self.assertRaises(DiagnosticError):
                session.begin_round(next_round, [message])
            self.assertEqual(self.compare(spec, root, session)['evidence']['complete_reads_observed'], [])

    def test_same_round_sources_write_and_readback_do_not_establish_verification(self):
        spec, root, session = self.fixture()
        session.begin_round(0)
        messages = [self.read(session, root, REGISTER, 'source'),
                    self.write(session, root, solve(spec)[OUTPUT]),
                    self.read(session, root, OUTPUT, 'readback')]
        session.begin_round(1, messages)
        result = self.compare(spec, root, session)
        self.assertEqual(result['grader']['status'], 'pass')
        self.assertFalse(result['delivery']['fresh_observed_readback'][OUTPUT])
        self.assertEqual(result['evidence']['available_at_last_output_change'], [])

    def test_readback_requires_observed_write_and_observed_read(self):
        for acknowledge_write, acknowledge_read in ((False, True), (True, False)):
            spec, root, session = self.fixture()
            session.begin_round(0)
            written = self.write(session, root, solve(spec)[OUTPUT])
            session.begin_round(1, [written] if acknowledge_write else [])
            readback = self.read(session, root, OUTPUT, 'readback')
            session.begin_round(2, [readback] if acknowledge_read else [])
            self.assertFalse(self.compare(spec, root, session)['delivery']['fresh_observed_readback'][OUTPUT])

    def test_source_restoration_does_not_restore_read_freshness(self):
        spec, root, session = self.fixture()
        session.begin_round(0)
        message = self.read(session, root, REGISTER, 'source')
        session.begin_round(1, [message])
        (root / REGISTER).write_bytes(b'changed\n')
        session.begin_round(2)
        (root / REGISTER).write_bytes(spec['files'][REGISTER].encode())
        session.begin_round(3)
        self.write(session, root, solve(spec)[OUTPUT])
        result = self.compare(spec, root, session)
        self.assertEqual(result['grader']['status'], 'pass')
        self.assertIn(REGISTER, result['evidence']['stale_observed_reads'])
        self.assertNotIn(REGISTER, result['evidence']['available_at_last_output_change'])

    def test_source_changed_before_ack_is_observed_but_stale(self):
        spec, root, session = self.fixture()
        session.begin_round(0)
        message = self.read(session, root, REGISTER, 'source')
        (root / REGISTER).write_bytes(b'changed\n')
        session.begin_round(1, [message])
        result = self.compare(spec, root, session)
        self.assertIn(REGISTER, result['evidence']['complete_reads_observed'])
        self.assertIn(REGISTER, result['evidence']['stale_observed_reads'])

    def test_output_edit_and_restoration_invalidate_prior_readback(self):
        spec, root, session = self.fixture()
        good = solve(spec)[OUTPUT]
        session.begin_round(0)
        written = self.write(session, root, good)
        session.begin_round(1, [written])
        readback = self.read(session, root, OUTPUT, 'readback')
        session.begin_round(2, [readback])
        changed = self.write(session, root, '{}', 'changed')
        session.begin_round(3, [changed])
        restored = self.write(session, root, good, 'restored')
        session.begin_round(4, [restored])
        result = self.compare(spec, root, session)
        self.assertEqual(result['grader']['status'], 'pass')
        self.assertFalse(result['delivery']['fresh_observed_readback'][OUTPUT])
        self.assertIn(OUTPUT, result['evidence']['stale_observed_reads'])

    def test_detected_untracked_output_change_cannot_borrow_earlier_write_evidence(self):
        spec, root, session = self.fixture()
        self.observed_sources(session, root)
        written = self.write(session, root, '{}')
        session.begin_round(2, [written])
        (root / OUTPUT).write_bytes(solve(spec)[OUTPUT].encode('utf-8'))
        session.begin_round(3)
        readback = self.read(session, root, OUTPUT, 'current-readback')
        session.begin_round(4, [readback])
        result = self.compare(spec, root, session)
        self.assertEqual(result['grader']['status'], 'pass')
        self.assertIn(OUTPUT, result['evidence']['fresh_complete_reads'])
        self.assertFalse(result['delivery']['fresh_observed_readback'][OUTPUT])
        self.assertEqual(result['delivery']['last_change_provenance'][OUTPUT], 'untracked-change')
        self.assertEqual(result['evidence']['available_at_last_output_change'], [])
        self.assertEqual(result['classification'], 'correct-artifact-without-verified-delivery')

    def test_untracked_restoration_of_original_written_bytes_cannot_reuse_write_revision(self):
        spec, root, session = self.fixture()
        good = solve(spec)[OUTPUT]
        self.observed_sources(session, root)
        written = self.write(session, root, good)
        session.begin_round(2, [written])
        original_readback = self.read(session, root, OUTPUT, 'original-readback')
        session.begin_round(3, [original_readback])
        (root / OUTPUT).write_bytes(b'{}')
        session.begin_round(4)
        (root / OUTPUT).write_bytes(good.encode('utf-8'))
        session.begin_round(5)
        restored_readback = self.read(session, root, OUTPUT, 'restored-readback')
        session.begin_round(6, [restored_readback])
        result = self.compare(spec, root, session)
        self.assertEqual(result['grader']['status'], 'pass')
        self.assertIn(OUTPUT, result['evidence']['fresh_complete_reads'])
        self.assertFalse(result['delivery']['fresh_observed_readback'][OUTPUT])
        self.assertEqual(result['delivery']['last_change_provenance'][OUTPUT], 'untracked-change')
        self.assertEqual(result['evidence']['available_at_last_output_change'], [])
        self.assertEqual(result['classification'], 'correct-artifact-without-verified-delivery')

    def test_exact_native_line_and_character_reads_are_recognized(self):
        for tool in ('read_file_lines', 'read_file_chars'):
            spec, root, session = self.fixture()
            session.begin_round(0)
            message = self.read(session, root, REGISTER, 'read', tool=tool)
            session.begin_round(1, [message])
            self.assertEqual(self.compare(spec, root, session)['evidence']['fresh_complete_reads'], [REGISTER])

    def test_partial_forged_and_invalid_range_reads_get_no_credit(self):
        cases = [('read_file', {'path': REGISTER}, 'forged'),
                 ('read_file_chars', {'path': REGISTER, 'length': 1}, 'o'),
                 ('read_file_chars', {'path': REGISTER, 'offset': True}, None),
                 ('read_file_lines', {'path': REGISTER, 'endLine': 1}, 'order_id,status,owner'),
                 ('read_file_lines', {'path': REGISTER, 'startLine': 2}, None)]
        for tool, args, output in cases:
            spec, root, session = self.fixture()
            session.begin_round(0)
            message = self.read(session, root, REGISTER, 'read', tool=tool, args=args, result=output)
            session.begin_round(1, [message])
            self.assertEqual(self.compare(spec, root, session)['evidence']['complete_reads_produced'], [])

    def test_read_callback_mutation_invalidates_diagnostics_not_artifact_grade(self):
        spec, root, session = self.fixture()
        session.begin_round(0)
        def callback():
            real_tasks.write_files(solve(spec), root)
            return spec['files'][REGISTER]
        session.execute('read_file', {'path': REGISTER}, callback, call_id='mutating-read')
        result = self.compare(spec, root, session)
        self.assertEqual(result['grader']['status'], 'pass')
        self.assertIn('read-tool-mutated-workspace', result['infrastructure']['issues'])
        self.assertEqual(result['evidence']['complete_reads_produced'], [])

    def test_backend_string_exception_and_nontext_result_are_separate_from_grade(self):
        for failure in ('string', 'exception', 'nontext'):
            spec, root, session = self.fixture()
            real_tasks.write_files(solve(spec), root)
            session.begin_round(0)
            def callback():
                if failure == 'exception':
                    raise OSError('offline injected backend failure')
                return ERROR_PREFIX + 'disconnected' if failure == 'string' else {'not': 'text'}
            if failure == 'string':
                session.execute('read_file', {'path': REGISTER}, callback, call_id='broken')
            else:
                with self.assertRaises(R.InvalidReward):
                    session.execute('read_file', {'path': REGISTER}, callback, call_id='broken')
            result = self.compare(spec, root, session)
            self.assertEqual(result['grader']['status'], 'pass')
            self.assertEqual(result['classification'], 'infrastructure-or-diagnostic-invalid')

    def test_bad_request_is_a_task_error(self):
        spec, root, session = self.fixture()
        session.begin_round(0)
        session.execute('read_file', {'path': REGISTER},
                        lambda: ERROR_PREFIX + 'BAD_REQUEST: malformed range', call_id='bad')
        result = self.compare(spec, root, session)
        self.assertEqual(result['events'][0]['kind'], 'task-tool-error')
        self.assertEqual(result['infrastructure']['status'], 'no-observed-error')

    def test_unavailable_storage_preserves_direct_invalid_grade(self):
        spec, root, session = self.fixture()
        real_tasks.write_files(solve(spec), root)
        with patch.object(Path, 'read_bytes', side_effect=PermissionError('offline unavailable storage')):
            result = self.compare(spec, root, session)
        self.assertEqual(result['grader']['status'], 'invalid')
        self.assertIsNone(result['grader']['reward'])
        self.assertIn('workspace-unavailable', result['infrastructure']['issues'])

    def test_unavailable_final_snapshot_cannot_retain_fresh_readback(self):
        spec, root, session = self.fixture()
        self.observed_sources(session, root)
        written = self.write(session, root, solve(spec)[OUTPUT])
        session.begin_round(2, [written])
        readback = self.read(session, root, OUTPUT, 'readback')
        session.begin_round(3, [readback])
        with patch.object(Path, 'read_bytes', side_effect=PermissionError('offline unavailable final snapshot')):
            result = self.compare(spec, root, session)
        self.assertEqual(result['grader']['status'], 'invalid')
        self.assertEqual(result['evidence']['fresh_complete_reads'], [])
        self.assertFalse(result['delivery']['fresh_observed_readback'][OUTPUT])
        self.assertEqual(set(result['evidence']['complete_reads_observed']), {REGISTER, SUPPLIER, OUTPUT})
        self.assertEqual(result['classification'], 'infrastructure-or-diagnostic-invalid')

    def test_bad_request_that_changes_files_is_infrastructure_invalid(self):
        spec, root, session = self.fixture()
        session.begin_round(0)
        def dishonest_failure():
            real_tasks.write_files(solve(spec), root)
            return ERROR_PREFIX + 'BAD_REQUEST: claimed no successful write'
        session.execute('write_file', {'path': OUTPUT, 'content': solve(spec)[OUTPUT]},
                        dishonest_failure, call_id='changed-on-failure')
        result = self.compare(spec, root, session)
        self.assertEqual(result['grader']['status'], 'pass')
        self.assertEqual(result['infrastructure']['status'], 'invalid')
        self.assertEqual(result['classification'], 'infrastructure-or-diagnostic-invalid')
        self.assertIn(OUTPUT, result['events'][0]['changed_paths'])

    def test_malformed_artifacts_do_not_crash_pattern_reporting(self):
        for output in ('not json', 'null', '[]', '{"shipments":[null]}',
                       '{"shipments":[{"order_id":[]}]}', '{"shipments":{}}'):
            spec, root, session = self.fixture()
            session.begin_round(0)
            self.write(session, root, output)
            result = self.compare(spec, root, session)
            self.assertEqual(result['grader']['status'], 'fail')
            self.assertEqual(result['output_patterns'], [])

    def test_session_copies_spec_and_export_cannot_reopen_or_replay(self):
        spec, root, session = self.fixture()
        original = copy.deepcopy(spec)
        spec['files'][REGISTER] = 'mutated caller spec'
        spec['contract']['final_answer'] = 'wrong'
        real_tasks.write_files(solve(original), root)
        result = self.compare(original, root, session)
        self.assertEqual(result['grader']['status'], 'pass')
        result['grader']['reward'] = 99
        with self.assertRaises(DiagnosticError):
            report(result, self.turns(original))
        for operation in (lambda: session.begin_round(0),
                          lambda: session.execute('read_file', {'path': REGISTER}, lambda: '', call_id='late'),
                          lambda: report(session, self.turns(original))):
            with self.assertRaises(DiagnosticError):
                operation()

    def test_dispatch_requires_round_and_unique_id(self):
        spec, root, session = self.fixture()
        with self.assertRaises(DiagnosticError):
            self.read(session, root, REGISTER, 'read')
        session.begin_round(0)
        self.read(session, root, REGISTER, 'read')
        with self.assertRaises(DiagnosticError):
            self.read(session, root, REGISTER, 'read')
        self.assertEqual(self.compare(spec, root, session)['infrastructure']['status'], 'invalid')

    def test_initial_modified_fixture_is_rejected(self):
        spec, root, _ = self.fixture()
        (root / REGISTER).write_bytes(b'changed')
        with self.assertRaises(DiagnosticError):
            DiagnosticSession(spec, root)

    def recovery_callback(self, root, tool):
        def callback():
            path = root / TARGET
            if tool == 'read_file_lines':
                return '\n'.join(path.read_text(encoding='utf-8').splitlines())
            path.write_bytes(path.read_bytes().replace(b'"retries": 3', b'"retries": 5', 1))
            return 'Applied 1 edit(s) to ' + TARGET + '.'
        return callback

    def test_live_recovery_matches_separate_direct_session_and_export_is_not_authority(self):
        spec, root, session = self.fixture(recovery=True)
        direct_spec, direct_root, _ = self.fixture(recovery=True)
        independent = RecoverySession(direct_spec, direct_root)
        messages = []
        for index, tool in enumerate(('replace_file', 'read_file_lines', 'replace_file', 'read_file_lines')):
            session.begin_round(index, messages)
            args = EDIT if tool == 'replace_file' else {'path': TARGET}
            observation = session.execute(tool, args, self.recovery_callback(root, tool), call_id=str(index))
            independent.execute(tool, args, self.recovery_callback(direct_root, tool), round_index=index)
            messages = [self.message(str(index), observation)]
        session.begin_round(4, messages)
        direct = R.grade(direct_spec, self.turns(direct_spec), direct_root, execution=independent)
        result = report(session, self.turns(spec))
        self.assertEqual(result['grader'], dict(status=direct.status, reason=direct.reason, reward=direct.reward))
        self.assertEqual(direct.reward, 1.0)
        self.assertEqual(result['classification'], 'verified-delivery')
        self.assertEqual(result['events'][0]['kind'], 'injected-conflict')
        with self.assertRaises(R.InvalidReward):
            R.grade(spec, self.turns(spec), root, execution=result)
        with self.assertRaises(DiagnosticError):
            report(result, self.turns(spec))

    def test_correct_recovery_bytes_without_sequence_retain_failure(self):
        spec, root, session = self.fixture(recovery=True)
        direct_spec, direct_root, _ = self.fixture(recovery=True)
        independent = RecoverySession(direct_spec, direct_root)
        for workspace in (root, direct_root):
            self.recovery_callback(workspace, 'replace_file')()
        direct = R.grade(direct_spec, self.turns(direct_spec), direct_root, execution=independent)
        result = report(session, self.turns(spec))
        self.assertEqual(result['grader']['status'], direct.status)
        self.assertEqual(result['grader']['reason'], direct.reason)
        self.assertEqual(result['grader']['reward'], direct.reward)
        self.assertEqual(direct.reason, 'recovery-incomplete')

    def test_recovery_backend_failure_preserves_independent_invalid_verdict(self):
        spec, root, session = self.fixture(recovery=True)
        direct_spec, direct_root, _ = self.fixture(recovery=True)
        independent = RecoverySession(direct_spec, direct_root)
        session.begin_round(0)
        def broken():
            raise OSError('offline backend failure')
        with self.assertRaises(R.InvalidReward):
            session.execute('read_file_lines', {'path': TARGET}, broken, call_id='broken')
        with self.assertRaises(R.InvalidReward):
            independent.execute('read_file_lines', {'path': TARGET}, broken, round_index=0)
        with self.assertRaises(R.InvalidReward) as direct:
            R.grade(direct_spec, self.turns(direct_spec), direct_root, execution=independent)
        result = report(session, self.turns(spec))
        self.assertEqual(result['grader'], dict(status='invalid', reason=str(direct.exception), reward=None))
        self.assertEqual(result['classification'], 'infrastructure-or-diagnostic-invalid')

    def test_actual_scripted_examples_have_distinct_reports(self):
        bundle = SCRIPTED.examples()
        self.assertFalse(bundle['usable_for_training'])
        expected = {
            'correct-no-reads': ('pass', 'correct-artifact-without-verified-delivery'),
            'verified-delivery': ('pass', 'verified-delivery'),
            'supplier-override': ('fail', 'output-consistent-with-supplier-override'),
            'sources-available-wrong-output': ('fail', 'sources-available-outcome-failed'),
            'backend-failure': ('fail', 'infrastructure-or-diagnostic-invalid'),
            'observed-recovery': ('pass', 'verified-delivery'),
        }
        self.assertEqual(set(bundle['cases']), set(expected))
        for name, (grade, classification) in expected.items():
            with self.subTest(name=name):
                actual = bundle['cases'][name]
                self.assertEqual(actual['grader']['status'], grade)
                self.assertEqual(actual['classification'], classification)
                self.assertFalse(actual['usable_for_training'])
                self.assertEqual(actual['source_selection'], 'unknown')
        self.assertIn('ops/episode_diagnostics.py', bundle['source_sha256'])
        self.assertTrue(all(len(value) == 64 for value in bundle['source_sha256'].values()))

    def test_cli_refuses_exports_outside_audit_directory_before_generating(self):
        checkout = Path(self.temp.name) / 'checkout'
        for destination in (checkout / 'learner/report.json',
                            checkout / 'runs/audits/../../learner/report.json',
                            checkout / 'runs/audits-sibling/report.json'):
            with self.subTest(destination=str(destination)):
                with patch.object(SCRIPTED, 'ROOT', checkout), patch.object(SCRIPTED, 'examples') as generate:
                    with self.assertRaises(ValueError):
                        SCRIPTED.main(['--output', str(destination)])
                    generate.assert_not_called()
                self.assertFalse(destination.exists())

    def test_cli_writes_exact_report_and_never_overwrites(self):
        # Example production has its own actual six-case control above. This
        # filesystem test isolates the CLI boundary using a generated live report.
        spec, root, session = self.fixture()
        real_tasks.write_files(solve(spec), root)
        payload = {'schema': 'scripted-diagnostic-examples-v1',
                   'cases': {'authored': report(session, self.turns(spec))}}
        checkout = Path(self.temp.name) / 'checkout'
        destination = checkout / 'runs/audits/example.json'
        with patch.object(SCRIPTED, 'ROOT', checkout), patch.object(SCRIPTED, 'examples', return_value=payload) as generate:
            with redirect_stdout(io.StringIO()):
                self.assertEqual(SCRIPTED.main(['--output', str(destination)]), 0)
            self.assertEqual(json.loads(destination.read_text(encoding='utf-8')), payload)
            before = destination.read_bytes()
            with self.assertRaises(FileExistsError):
                SCRIPTED.main(['--output', str(destination)])
            self.assertEqual(destination.read_bytes(), before)
            self.assertEqual(generate.call_count, 1)
        self.assertFalse(destination.is_relative_to(root))

    def test_cli_exclusive_create_survives_file_appearing_during_generation(self):
        checkout = Path(self.temp.name) / 'checkout'
        destination = checkout / 'runs/audits/race.json'
        def generate():
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b'concurrent owner content')
            return {'cases': {}}
        with patch.object(SCRIPTED, 'ROOT', checkout), patch.object(SCRIPTED, 'examples', side_effect=generate):
            with self.assertRaises(FileExistsError):
                SCRIPTED.main(['--output', str(destination)])
        self.assertEqual(destination.read_bytes(), b'concurrent owner content')


if __name__ == '__main__':
    unittest.main()
