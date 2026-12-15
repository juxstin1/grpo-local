"""Unmasked transport and replay admission, without model libraries."""
import copy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import test_training_runtime as fixture

Q = fixture.Q
R = Q.training_runtime


class SamplingPolicyTests(unittest.TestCase):
    def response(self, ids=(7,), probability=-.25):
        return dict(tokens=list(ids), completion_probabilities=[dict(id=i, logprob=probability) for i in ids],
                    stop_type='eos', timings={'predicted_per_second': 1})

    def call(self, response, need_lp=True):
        with patch.object(Q, 'NEED_LP', [need_lp]), patch.object(Q.requests, 'post') as post:
            post.return_value.json.return_value = response
            value = Q.complete([100, 101], 4)
            return value, post.call_args.kwargs['json']

    def test_training_and_eval_have_no_ban_and_preserve_raw_probabilities(self):
        for need_lp in (True, False):
            with self.subTest(need_lp=need_lp):
                value, request = self.call(self.response(), need_lp)
                self.assertNotIn('logit_bias', request)
                self.assertFalse(request['post_sampling_probs'])
                self.assertEqual(request['samplers'], ['temperature'])
                self.assertEqual(request['temperature'], 1.0)
                self.assertEqual(value['sampling_policy'], R.sampling_metadata())
                self.assertEqual(value['gen_ids'], [7])
                self.assertEqual(value['lp_q4'], [-.25] if need_lp else [])

    def test_think_tags_remain_in_raw_sampled_tokens(self):
        for need_lp in (True, False):
            with self.subTest(need_lp=need_lp):
                result, _ = self.call(self.response((248068, 248069)), need_lp)
                self.assertEqual(result['gen_ids'], [248068, 248069])

    def test_conditioned_prob_or_bad_logprob_is_never_mislabeled_raw(self):
        for probability in (None, 1.1, float('nan'), float('inf'), True):
            with self.subTest(probability=probability), self.assertRaises(R.InvalidReward):
                self.call(self.response(probability=probability))
        response = self.response()
        response['completion_probabilities'] = [dict(id=7, prob=.25)]
        with self.assertRaises(R.InvalidReward):
            self.call(response)

    def test_tokenizer_identity_mismatch_is_invalid(self):
        tok = SimpleNamespace(convert_tokens_to_ids=Mock(return_value=248069))
        R.verify_sampling_tokenizer(tok)
        tok.convert_tokens_to_ids.assert_called_once_with('</think>')
        tok.convert_tokens_to_ids.return_value = 42
        with self.assertRaises(R.InvalidReward):
            R.verify_sampling_tokenizer(tok)

    def test_old_or_corrupt_sequence_cannot_enter_update(self):
        sequence = dict(prompt_ids=[1], gen_ids=[7], lp_q4=[math.log(.25)], sampling_policy=R.sampling_metadata())
        R.validate_sampling_sequence(sequence)
        R.validate_sampling_sequence(dict(sequence, gen_ids=[248069]))
        for update in ({'sampling_policy': None}, {'lp_q4': []},
                       {'lp_q4': [float('nan')]}, {'lp_q4': [.1]}):
            with self.subTest(update=update), self.assertRaises(R.InvalidReward):
                R.validate_sampling_sequence(dict(sequence, **update))

    def test_actual_train_step_rejects_old_sequences_before_model_or_optimizer(self):
        import builtins
        from types import ModuleType
        original = builtins.__import__
        def stub_import(name, *args, **kwargs):
            return ModuleType('torch') if name == 'torch' else original(name, *args, **kwargs)
        sequence = dict(prompt_ids=[1], gen_ids=[7], lp_q4=[-.2])
        groups = [[dict(reward=r, seqs=[copy.deepcopy(sequence)]) for r in (0, 1)]]
        model, optim = Mock(), Mock()
        with patch('builtins.__import__', side_effect=stub_import), self.assertRaises(R.InvalidReward):
            Q.train_step(model, optim, groups)
        model.assert_not_called()
        self.assertEqual(optim.mock_calls, [])
