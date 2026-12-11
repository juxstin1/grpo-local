"""Leading-only cleanup, frozen v4 contrast and actual v5 tool-loop checks."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import test_training_runtime as fixture
import test_training_pool_v1 as pool_tests
import final_line_v4 as old_final
import final_line_v5 as final
import graded_reward_v5 as graded
from reply_cleanup_v1 import clean_reply

def turn(text):
    return SimpleNamespace(content=text, resp_text=text, action=None, extra=(), truncated=False)

class CleanupTests(unittest.TestCase):
    def test_only_leading_tags_and_adjacent_whitespace_are_removed(self):
        for prefix in ('</think>', '\n</think>\n\n', '<think>\n', '<think>\n\n</think>\n\n', '</think> </think>\n'):
            self.assertEqual(clean_reply(prefix+'ANSWER: x'), 'ANSWER: x')
        for text in (' ANSWER: x', 'ANSWER: x\n</think>', 'text </think>\nANSWER: x', 'ANSWER: x<think>', 'text <think>note</think>\nANSWER: x'):
            self.assertEqual(clean_reply(text), text)

    def test_idempotent_and_preserves_internal_whitespace(self):
        cleaned = clean_reply('</think>\n\nA  B\n\nANSWER: x\n')
        self.assertEqual(cleaned, 'A  B\n\nANSWER: x\n')
        self.assertEqual(clean_reply(cleaned), cleaned)

    def test_nonempty_balanced_blocks_are_preserved(self):
        for text in ('<think>reason</think>ANSWER: x', '<think>ANSWER: x</think>', '<think><think>nested</think></think>ANSWER: x'):
            self.assertEqual(clean_reply(text), text)
        self.assertTrue(final.final_format_ok([turn('<think>reason</think>ANSWER: x')], 'x'))
        self.assertFalse(final.final_format_ok([turn('<think>ANSWER: x</think>')], 'x'))

    def test_wrong_missing_duplicate_and_trailing_tag_answers_still_fail(self):
        for text in ('</think>', '<think>', '</think>Done.', '</think>ANSWER: wrong', '</think>ANSWER: x\nANSWER: x', 'ANSWER: x\n</think>', 'text </think>\nANSWER: x', '<think>ANSWER: x</think>ANSWER: x'):
            with self.subTest(text=text):
                self.assertFalse(final.final_format_ok([turn(text)], 'x'))

    def test_frozen_v4_and_untouched_raw_record(self):
        record = turn('</think>\n\nANSWER: x')
        before = copy.deepcopy(vars(record))
        self.assertFalse(old_final.final_format_ok([record], 'x'))
        self.assertTrue(final.final_format_ok([record], 'x'))
        self.assertEqual(vars(record), before)

    def test_terminal_marker_is_removed_exactly_once(self):
        parsed = fixture.runtime.split_reply_v5(fixture.runtime.THINKING_OFF_PREFIX,
            '</think>ANSWER: x<|im_end|><|im_end|>')
        self.assertEqual(parsed.raw, 'ANSWER: x<|im_end|>')
        self.assertFalse(final.final_format_ok([turn(parsed.raw)], 'x'))
        empty = fixture.runtime.split_reply_v5(fixture.runtime.THINKING_OFF_PREFIX,
            '</think>\n\n<|im_end|>')
        self.assertEqual(empty.raw, '')

    def test_cleanup_cannot_hide_bad_mirrors_or_truncation(self):
        record = turn('</think>ANSWER: x')
        record.resp_text = 'ANSWER: x'
        with self.assertRaises(fixture.contract.InvalidReward):
            final.final_format_ok([record], 'x')
        record = turn('</think>ANSWER: x')
        record.truncated = True
        self.assertFalse(final.final_format_ok([record], 'x'))

    def episode(self, text, **kwargs):
        helper = fixture.RuntimeTests()
        self.addCleanup(helper.doCleanups)
        return helper.episode(text, thinking_off=True, policy=kwargs.pop('policy', 'graded-v5'), **kwargs)

    def test_actual_loop_cleans_before_tools_and_scoring_keeps_tokens(self):
        for policy in ('graded-v5', 'strict-v5'):
            result, native = self.episode('</think>\n\nANSWER: {path}', hidden=True, policy=policy)
            self.assertEqual(result['reward'], 1)
            native.execute.assert_called_once()
            self.assertTrue(result['reply_records'][0]['generated'].startswith('<think>'))
            self.assertTrue(result['reply_records'][-1]['generated'].startswith('</think>'))
            self.assertTrue(result['reply_records'][-1]['raw_scorer_text'].startswith('</think>'))
            self.assertTrue(result['reply_records'][-1]['scorer_text'].startswith('ANSWER:'))
            self.assertFalse(result['reply_records'][-1]['implicit_think'])
            self.assertEqual(result['seqs'][0]['gen_ids'], [0])
            self.assertEqual(result['seqs'][0]['lp_q4'], [-.25])

    def test_actual_loop_wrong_work_missing_answer_and_trailing_tag(self):
        self.assertEqual(self.episode('</think>ANSWER: {path}', edit=False)[0]['reward'], 0)
        self.assertEqual(self.episode('</think>Done.')[0]['reward'], .9)
        self.assertEqual(self.episode('ANSWER: {path}\n</think>')[0]['reward'], .9)

class V5PoolTests(pool_tests.TrainingPoolTests):
    def setUp(self):
        super().setUp()
        self.score_start = len(pool_tests.SCORE_ROWS)
        substitution = patch.object(pool_tests, 'G2', graded)
        substitution.start()
        self.addCleanup(substitution.stop)

    def tearDown(self):
        for row in pool_tests.SCORE_ROWS[self.score_start:]:
            if row['scorer'] == 'v2':
                row['scorer'] = 'v5'
                row['scorer_version'] = graded.VERSION
