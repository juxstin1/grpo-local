"""Several tool calls in one message: all run, in order, all results go back (Bionic parity).
The single-call path must be byte-identical to before."""
import json

import agent as A
import tools as T
from schema import Action, Turn

TWO = ('{"name": "read_file_lines", "arguments": {"path": "a.h", "startLine": 30, "endLine": 40}}\n'
       '{"name": "read_file_lines", "arguments": {"path": "b.h", "startLine": 100, "endLine": 120}}')


def test_parse_actions_two_calls_in_order():
    acts = T.parse_actions(TWO)
    assert [(a.name, a.arguments["path"]) for a in acts] == [("read_file_lines", "a.h"), ("read_file_lines", "b.h")]


def test_parse_actions_single_call_unchanged():
    one = '{"name": "shell_command", "arguments": {"command": "grep -rn x ."}}'
    assert T.parse_actions(one) == [T.parse_action(one)]
    assert T.parse_actions("ANSWER: 42") == []


def test_nested_objects_are_not_calls():
    body = {"name": "replace_file", "arguments": {"path": "x.json", "edits": [
        {"oldText": "", "newText": json.dumps({"name": "read_file_lines", "arguments": {"path": "q"}})}]}}
    acts = T.parse_actions(json.dumps(body))
    assert len(acts) == 1 and acts[0].name == "replace_file"


def test_turn_observation_single_is_byte_identical():
    t = Turn(action=Action("read_file_lines", {"path": "a.h"}), obs="line 1")
    assert A.turn_observation(t, 3, 24) == A.observation_text("read_file_lines", {"path": "a.h"}, "line 1", 3, 24)


def test_turn_observation_multi_has_every_result_counter_last():
    t = Turn(action=Action("read_file_lines", {"path": "a.h"}), obs="AAA",
             extra=[(Action("read_file_lines", {"path": "b.h"}), "BBB")])
    out = A.turn_observation(t, 3, 24)
    assert out.count("<tool_response>") == 2 and out.index("AAA") < out.index("BBB")
    single_last = A.observation_text("read_file_lines", {"path": "b.h"}, "BBB", 3, 24)
    assert out.endswith(single_last)


def test_episode_runs_both_calls_and_returns_both(monkeypatch, tmp_path):
    from config import Config
    from eval import make_task
    import repo_gen
    task = make_task(repo_gen.make_specs(42000, "repo_q")[0])
    replies = iter([{"content": TWO, "reasoning": "", "finish_reason": "stop"},
                    {"content": "ANSWER: done", "reasoning": "", "finish_reason": "stop"}])
    seen, ran = [], []
    monkeypatch.setattr(A, "wait_healthy", lambda base: True)
    monkeypatch.setattr(A, "chat_once", lambda cfg, msgs, *a, **k: (seen.append([dict(m) for m in msgs]), next(replies))[1])
    monkeypatch.setattr(A, "run_action", lambda ws, action, enabled: (ran.append(action.arguments["path"]), f"R:{action.arguments['path']}")[1])

    class WS:
        root = tmp_path
    cfg = Config()
    cfg.serve.base, cfg.episode.max_turns, cfg.episode.compact = "http://127.0.0.1:9", 5, False
    ep = A.run_episode(cfg, task, WS())
    assert ran == ["a.h", "b.h"]
    assert len(ep.turns[0].extra) == 1
    last_user = seen[1][-1]["content"]
    assert "R:a.h" in last_user and "R:b.h" in last_user
    assert ep.answer == "done"
