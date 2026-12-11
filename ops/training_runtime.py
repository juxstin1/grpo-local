"""Offline admission and channel parsing for the explicit public training pool."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import training_pool_v1 as pool
import training_curriculum
from reward_contract import InvalidReward
from final_line_v3 import thinking_balanced
import math

POLICY = 'graded-v5'
SPLIT_VERSION = 'leading-cleanup-prefix-v3'
THINKING = False
CLOSE_THINK_ID = 248069
SAMPLING_VERSION = 'thinking-off-unmasked-v2'
ASSISTANT_PREFIX = '<|im_start|>assistant\n'
THINKING_OFF_PREFIX = ASSISTANT_PREFIX + '<think>\n\n</think>\n\n'
ROOT = Path(__file__).resolve().parents[1]


class AdmittedStream(pool.TaskStream):
    def __init__(self, registry_path):
        self.curriculum = None
        if registry_path is not None and pool.read_json(registry_path).get('schema') == training_curriculum.SCHEMA:
            self.tasks = training_curriculum.load_registry(registry_path)
            self.index = 0
            self.curriculum = training_curriculum.Schedule(self.tasks)
        else:
            super().__init__(registry_path)
        self.identities = {s['instance_id']:pool.digest(pool.canonical(s)) for s in self.tasks}

    def next(self):
        if self.curriculum is not None:
            result = self.curriculum.next()
            self.index += 1
            return result
        return super().next()

    def validate_member(self, spec):
        if self.identities.get(spec.get('instance_id')) != pool.digest(pool.canonical(spec)):
            raise InvalidReward('task is not an unchanged member of the admitted training pool')


def admission(registry_path):
    stream = AdmittedStream(registry_path)
    paths = [Path(registry_path).absolute(), Path(registry_path).absolute().parent/'tasks.json']
    paths += [ROOT/'ops'/name for name in (
        'training_runtime.py', 'grpo_q4.py', 'grpo_eval.py', 'training_pool_v1.py',
        'training_curriculum.py', 'reward_profile.py',
        'bounded_sampling.py', 'dynamic_sampling.py',
        'actor_training.py', 'portable_objectives.py', 'portable_advantages.py',
        'workplace_env.py', 'workplace_training.py',
        'graded_reward.py', 'graded_reward_v4.py', 'graded_reward_v5.py', 'final_line_v3.py', 'final_line_v4.py',
        'final_line_v5.py', 'reply_cleanup_v1.py', 'reward_contract.py', 'reward_contract_v4.py', 'reward_contract_v5.py', 'recovery_contract.py',
        'work_contract.py', 'q4_bf16_gap2.py')]
    paths += [ROOT/'prompts/work-contract-v1.md', ROOT/'suite-v2/tasks.json']
    metadata = dict(policy=POLICY, reasoning_split=SPLIT_VERSION, thinking=THINKING,
                    sampling=sampling_metadata(), instances=len(stream.tasks),
                    registry=str(paths[0]), work_weight=0.9, format_weight=0.1,
                    source_sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    if stream.curriculum is not None:
        metadata['curriculum'] = dict(schema=training_curriculum.SCHEMA,
                                     open_orders_cycle=list(training_curriculum.MIX))
    return stream, metadata


def sampling_metadata():
    return dict(version=SAMPLING_VERSION, banned_token_ids=[],
                probability_space='pre-sampling', temperature=1.0)


def verify_sampling_tokenizer(tokenizer):
    if tokenizer.convert_tokens_to_ids('</think>') != CLOSE_THINK_ID:
        raise InvalidReward('closing-think token ID differs from admitted sampling policy')


def validate_sampling_sequence(sequence):
    if sequence.get('sampling_policy') != sampling_metadata():
        raise InvalidReward('sequence sampling policy missing or mismatched; old rollouts cannot be reused')
    probabilities = sequence['lp_q4']
    if len(probabilities) != len(sequence['gen_ids']) or any(
            not math.isfinite(value) or value > 0 for value in probabilities):
        raise InvalidReward('invalid unmasked rollout log probabilities')


def summarize(episodes):
    if not episodes:
        raise InvalidReward('no valid episodes')
    rewards = [e['reward'] for e in episodes]
    if any(type(r) not in (int, float) or not math.isfinite(r) or r not in (0, 0.9, 1) for r in rewards):
        raise InvalidReward('unexpected graded reward')
    return dict(valid_attempts=len(rewards), reward_mean=sum(rewards)/len(rewards),
                by_family={f:[e['reward'] for e in episodes if e.get('family') == f]
                           for f in sorted({e.get('family', '') for e in episodes})},
                reward_counts={str(r):rewards.count(r) for r in (0.0, 0.9, 1.0)},
                full_reward=sum(r == 1 for r in rewards),
                work_verified=sum(r >= 0.9 for r in rewards))


def group_advantages(groups):
    items, dead = [], 0
    for group in groups:
        summarize(group)
        rewards = [e['reward'] for e in group]
        if len(set(rewards)) == 1:
            dead += 1
            continue
        mean = sum(rewards)/len(rewards)
        items.extend((sequence, episode['reward']-mean)
                     for episode in group for sequence in episode['seqs'])
    return items, dead


@dataclass(frozen=True)
class Reply:
    reasoning: str
    content: str
    raw: str
    valid: bool


def require_thinking_off(prompt):
    """Launch preflight: reject the implicit-open prefix before model sampling."""
    if prompt.rstrip().endswith('<think>'):
        raise InvalidReward('thinking must be disabled: rendered prompt has an open <think> prefix')
    if not prompt.endswith((ASSISTANT_PREFIX, THINKING_OFF_PREFIX)):
        raise InvalidReward('unsupported thinking-off assistant prefix')


def split_reply_v5(prompt, generated):
    from reply_cleanup_v1 import clean_reply
    require_thinking_off(prompt)
    return split_reply(prompt, clean_reply(generated))


def split_reply(prompt, generated):
    """Use the rendered assistant prefix; retain all sampled text for scoring.

    Only one leading reasoning block is supported. No tool or answer is recovered
    from an unclosed block. Unknown template prefixes are infrastructure-invalid.
    """
    prefix = ASSISTANT_PREFIX
    if prompt.endswith(prefix + '<think>\n') or prompt.endswith(prefix + '<think>'):
        implicit = True
    elif prompt.endswith((prefix, THINKING_OFF_PREFIX)):
        implicit = False
    else:
        raise InvalidReward('unsupported rendered assistant prefix')
    text = generated.removesuffix('<|im_end|>')
    raw = ('<think>\n' if implicit else '') + text
    if not thinking_balanced(raw):
        return Reply('', '', raw, False)
    if raw.startswith('<think>'):
        reasoning, content = raw[len('<think>'):].split('</think>', 1)
        if '<think>' in content or '</think>' in content:
            return Reply(reasoning, '', raw, False)
        return Reply(reasoning, content, raw, True)
    if '<think>' in raw or '</think>' in raw:
        return Reply('', '', raw, False)
    return Reply('', text, raw, True)
