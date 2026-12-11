"""Offline Mission4 admission, actual episode dispatch/reward, and channel controls."""
import builtins
from contextlib import ExitStack
import copy
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tests'))
sys.path.insert(0, str(ROOT/'ops'))
import test_pipeline_contract as fixture
import test_training_pool_v1 as pool_tests
import training_runtime as runtime
import final_line_v4 as final
import graded_reward_v4 as graded
import reward_contract as contract

Q = fixture.Q
PREFIX = '<|im_start|>assistant\n'
REGISTRY = ROOT/'suite-training/v1/registry.json'


def turn(text, **kwargs):
    return SimpleNamespace(content=text, resp_text=text, action=None, extra=(), truncated=False, **kwargs)


class RuntimeTests(unittest.TestCase):
    def test_00_smoke_actual_training_episode(self):
        result, native = self.episode('Goal: Complete with ANSWER: {path}.\n\nANSWER: {path}')
        self.assertEqual(result['reward'], 1)
        self.assertEqual(result['reward_components']['work_reward'], .9)
        self.assertEqual(result['reward_components']['format_reward'], .1)
        self.assertEqual(result['reward_policy'], 'graded-v4')
        self.assertIsNotNone(result['instance_id'])
        native.execute.assert_called_once()

    def episode(self, final_text, *, edit=True, truncated=False, hidden=False, bare=False, thinking_off=False,
                tool_final=False, policy='graded-v4'):
        f = fixture.PipelineContractTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        admitted, _ = runtime.admission(REGISTRY)
        spec = next(s for s in admitted.tasks
                    if s['root_id']=='document/scoped-duplicate-line')
        output = next(iter(spec['contract']['outputs']))
        solution = pool_tests.solve(spec)
        args = {'path':output, 'edits':[{'oldText':spec['files'][output], 'newText':solution[output]}]}
        call = '<tool_call><function=replace_file>' + ''.join(
            '<parameter='+k+'>'+ (json.dumps(v) if not isinstance(v,str) else v)+'</parameter>'
            for k,v in args.items()) + '</function></tool_call>'
        def execute(ws, name, args, counters):
            args = json.loads(args) if isinstance(args,str) else args
            target = ws.root/args['path']
            data = target.read_bytes()
            for e in args['edits']:
                data = data.replace(e['oldText'].encode(),e['newText'].encode(),1)
            target.write_bytes(data)
            return 'Applied edit'
        f.native.execute = Mock(side_effect=execute)
        f.native.recover_from_reasoning = Mock(side_effect=AssertionError('hidden recovery invoked'))
        final_text = final_text.format(path=spec['contract']['final_answer'])
        replies = []
        if edit:
            replies.append(('<think>' if hidden and thinking_off else '' if hidden or bare or thinking_off else '</think>') + call)
        replies.append(('' if bare or thinking_off else '</think>')+final_text+(call if tool_final else ''))
        prompt = runtime.THINKING_OFF_PREFIX if thinking_off else PREFIX + ('' if bare else '<think>\n')
        tokenizer = SimpleNamespace(decode=lambda ids, **kw: prompt if ids[0]>=100 else replies[ids[0]])
        completions = [dict(gen_ids=[i],lp_q4=[-.25],tps=1,stop_type='limit' if truncated and i==len(replies)-1 else 'eos')
                       for i in range(len(replies))]
        with ExitStack() as stack:
            stack.enter_context(patch.object(Q,'MAX_ROUNDS',2))
            stack.enter_context(patch.object(Q,'render',return_value=[100]))
            stack.enter_context(patch.object(Q,'complete',side_effect=completions))
            stack.enter_context(patch.object(Q,'NEED_LP',[True]))
            result = Q.episode(f.M,tokenizer,'contract_v1',spec,'runtime-test',reward_policy=policy,
                               training_input=admitted)
        self.assertEqual(result['seqs'][0]['gen_ids'],[0])
        self.assertEqual(result['seqs'][0]['lp_q4'],[-.25])
        self.assertEqual(result['reply_records'][0]['generated'],replies[0])
        f.native.recover_from_reasoning.assert_not_called()
        return result, f.native

    def test_three_rewards_reach_actual_episode_and_aggregation(self):
        results = [self.episode('ANSWER: {path}', edit=False)[0],
                   self.episode('Done.')[0], self.episode('ANSWER: {path}')[0]]
        self.assertEqual([r['reward'] for r in results],[0,.9,1])
        summary = runtime.summarize(results)
        self.assertAlmostEqual(summary['reward_mean'],1.9/3)
        items, dead = runtime.group_advantages([results])
        self.assertEqual(dead,0)
        self.assertEqual(items[0][0],results[0]['seqs'][0])
        self.assertAlmostEqual(items[0][1],-1.9/3)
        self.assertAlmostEqual(items[-1][1],1-1.9/3)

    def test_hidden_calls_never_dispatch_and_no_work_means_zero(self):
        result,native = self.episode('ANSWER: {path}',hidden=True)
        self.assertEqual(result['reward'],0)
        native.execute.assert_not_called()
        self.assertFalse(result['reply_records'][0]['valid_split'])

    def test_actual_episode_format_controls(self):
        for text,kw in [('ANSWER: {path}',{'truncated':True}),
                        (' ANSWER: {path}',{}), ('ANSWER: {path}\nANSWER: {path}',{}),
                        ('ANSWER: {path}',{'tool_final':True})]:
            with self.subTest(text=text,kw=kw):
                result,_=self.episode(text,**kw)
                self.assertEqual(result['reward'],.9)
                self.assertFalse(result['reward_components']['final_format_ok'])
        self.assertEqual(self.episode('ANSWER: {path}',bare=True)[0]['reward'],1)
        self.assertEqual(self.episode('ANSWER: {path}',policy='strict-v4')[0]['reward'],1)
        self.assertEqual(self.episode('Done.',policy='strict-v4')[0]['reward'],0)

    def test_reply_split_boundaries(self):
        for prefix,text in [(PREFIX,'ANSWER: x'),(PREFIX,'<think>r</think>ANSWER: x'),
                            (PREFIX+'<think>\n','r</think>ANSWER: x<|im_end|>')]:
            result=runtime.split_reply(prefix,text)
            self.assertTrue(result.valid)
            self.assertEqual(result.content,'ANSWER: x')
        for prefix,text in [(PREFIX,'r</think>ANSWER: x'),(PREFIX,'<think>ANSWER: x'),
                            (PREFIX,'<think><think>r</think></think>ANSWER: x'),
                            (PREFIX,'text<think>r</think>ANSWER: x'),
                            (PREFIX+'<think>\n','r</think>ok</think>ANSWER: x')]:
            result=runtime.split_reply(prefix,text)
            self.assertFalse(result.valid)
            self.assertEqual(result.content,'')
        with self.assertRaises(contract.InvalidReward):
            runtime.split_reply('unknown template','ANSWER: x')
        self.assertIn('<|im_end|>',runtime.split_reply(PREFIX,'literal <|im_end|> middle').raw)

    def test_thinking_off_preflight_rejects_open_or_unknown_prefix(self):
        for prompt in (PREFIX, runtime.THINKING_OFF_PREFIX):
            runtime.require_thinking_off(prompt)
        for prompt in (PREFIX+'<think>', PREFIX+'<think>\n', PREFIX+'<think>\n  ', 'unknown'):
            with self.subTest(prompt=prompt), self.assertRaises(contract.InvalidReward):
                runtime.require_thinking_off(prompt)

    def test_thinking_off_split_preserves_generated_text(self):
        for text in ('ANSWER: x', ' ANSWER: x', '<tool_call>body</tool_call>'):
            result=runtime.split_reply(runtime.THINKING_OFF_PREFIX,text+'<|im_end|>')
            self.assertTrue(result.valid)
            self.assertEqual(result.content,text)
            self.assertEqual(result.raw,text)
            self.assertEqual(result.reasoning,'')
        for text in ('<think>ANSWER: x', '</think>ANSWER: x', '<think><think>x</think></think>ANSWER: x'):
            result=runtime.split_reply(runtime.THINKING_OFF_PREFIX,text)
            self.assertFalse(result.valid)
            self.assertEqual(result.content,'')
            self.assertEqual(result.raw,text)

    def test_thinking_off_actual_episode_and_hidden_tool_control(self):
        for policy in ('graded-v4','strict-v4'):
            result,native=self.episode('ANSWER: {path}',thinking_off=True,policy=policy)
            self.assertEqual(result['reward'],1)
            native.execute.assert_called_once()
        result,native=self.episode('ANSWER: {path}',thinking_off=True,hidden=True)
        self.assertEqual(result['reward'],0)
        native.execute.assert_not_called()

    def test_actual_renderer_explicitly_disables_thinking(self):
        # The pipeline fixture stubs this module; execute the real render source
        # with a recording tokenizer to test the actual kwargs without model imports.
        import ast
        source=(ROOT/'ops/q4_bf16_gap2.py').read_text(encoding='utf-8')
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='render')
        namespace={}
        exec(compile(ast.get_source_segment(source,node),'real-render','exec'),namespace)
        tokenizer=SimpleNamespace(apply_chat_template=Mock(return_value=[7,8]))
        messages=[{'role':'user','content':'test'}]
        self.assertEqual(namespace['render'](tokenizer,messages,None),[7,8])
        tokenizer.apply_chat_template.assert_called_once_with(messages,tools=None,
            add_generation_prompt=True,tokenize=True,enable_thinking=False)

    def test_final_line_mentions_duplicates_and_malformed_records(self):
        for text in ['ANSWER: x','Goal: Complete with ANSWER: x.\nANSWER: x',
                     '<think>reason</think>ANSWER: x','<think>Goal: ANSWER: x\n</think>\nANSWER: x']:
            self.assertTrue(final.final_format_ok([turn(text)],'x'),text)
        for text in ['ANSWER: x\nANSWER: x',' answer : x\nANSWER: x',
                     '<think>\nANSWER: wrong\n</think>\nANSWER: x',
                     '<think>ANSWER: x</think>','<think>ANSWER: x',
                     ' ANSWER: x','ANSWER: x\nmore','<tool_call>x</tool_call>\nANSWER: x']:
            self.assertFalse(final.final_format_ok([turn(text)],'x'),text)
        for bad in [None,3,'\ud800']:
            with self.assertRaises(contract.InvalidReward):
                final.final_format_ok([turn(bad)],'x')
        value=turn('ANSWER: x');value.resp_text='ANSWER: y'
        with self.assertRaises(contract.InvalidReward):
            final.final_format_ok([value],'x')

    def test_registry_required_before_runtime_and_precheck_is_offline(self):
        with patch.object(sys,'argv',['grpo_q4','--run','unused','--allow-model-run']), \
             patch.object(Q,'gym',side_effect=AssertionError('model runtime entered')):
            with self.assertRaises(contract.InvalidReward):
                Q.main()
        with patch.object(sys,'argv',['grpo_q4','--run','unused','--prep-check',
                                     '--training-registry',str(REGISTRY)]), \
             patch.object(Q,'gym',side_effect=AssertionError('model runtime entered')), \
             patch('sys.stdout',new_callable=io.StringIO) as output:
            Q.main()
        metadata=json.loads(output.getvalue())
        self.assertEqual(metadata['instances'],192)
        self.assertEqual(metadata['policy'],'graded-v5')
        self.assertIn(str(ROOT/'ops/final_line_v5.py'),metadata['source_sha256'])
        self.assertIn(str(ROOT/'ops/final_line_v4.py'),metadata['source_sha256'])
        with patch.object(runtime.pool,'bindings',return_value={}):
            with self.assertRaises(contract.InvalidReward):
                runtime.admission(REGISTRY)

    def test_invalid_rewards_and_empty_groups_are_not_training_data(self):
        for reward in [None,True,-1,.1,.5,float('nan'),float('inf')]:
            with self.assertRaises(contract.InvalidReward):
                runtime.group_advantages([[{'reward':reward,'seqs':[]}]])
        with self.assertRaises(contract.InvalidReward):
            runtime.group_advantages([[]])

    def test_unregistered_or_mutated_tasks_cannot_enter_training(self):
        admitted,_=runtime.admission(REGISTRY)
        admitted.validate_member(admitted.tasks[0])
        for spec in [Q.contract_tasks.specs()[0],dict(admitted.tasks[0],prompt='changed')]:
            with self.assertRaises(contract.InvalidReward):
                Q.episode({},None,'contract_v1',spec,'blocked',reward_policy='graded-v4',training_input=admitted)
        with self.assertRaises(contract.InvalidReward):
            Q.episode({},None,'contract_v1',admitted.tasks[0],'blocked',reward_policy='graded-v4')

    def test_train_step_accepts_partial_uniform_and_mixed_groups(self):
        stub=ModuleType('torch')
        original=builtins.__import__
        def imports(name,*a,**kw):
            return stub if name=='torch' else original(name,*a,**kw)
        sequence=dict(prompt_ids=[1],gen_ids=[2],lp_q4=[-.2])
        uniform=[dict(reward=.9,seqs=[sequence]) for _ in range(2)]
        mixed=[dict(reward=r,seqs=[sequence]) for r in (.9,1)]
        with patch('builtins.__import__',side_effect=imports),patch.object(Q,'MAX_TRAIN_TOKENS',1):
            result=Q.train_step(Mock(),Mock(),[uniform,mixed])
        self.assertEqual(result['dead_groups'],1)
        self.assertEqual(result['skipped_long'],2)
        self.assertFalse(result['stepped'])


class V4PoolTests(pool_tests.TrainingPoolTests):
    """Replay all independent pool controls with v4 alongside frozen v3."""
    def setUp(self):
        super().setUp()
        self.score_start = len(pool_tests.SCORE_ROWS)
        substitution=patch.object(pool_tests,'G2',graded)
        substitution.start()
        self.addCleanup(substitution.stop)

    def tearDown(self):
        for row in pool_tests.SCORE_ROWS[self.score_start:]:
            if row['scorer'] == 'v2':
                row['scorer'] = 'v4'
                row['scorer_version'] = graded.VERSION
