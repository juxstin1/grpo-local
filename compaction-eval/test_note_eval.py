"""Offline checks for note_eval: the scorer against notes whose answer is known.

  ..\\.venv\\Scripts\\python.exe test_note_eval.py
"""

from __future__ import annotations

from pathlib import Path

import note_eval as E

E.load_tree(Path(E.DEFAULT_TREE))
STATES = E.build_states([5100], 32768, "facts")
FRESH, CARRY = STATES


def note_for(state: dict, idx: list[int], extra: str = "") -> str:
    keys = state["gt"]["keys"]
    return "Facts:\n" + "\n".join(f"- {keys[i]['project']}: {keys[i]['text']}" for i in idx) + extra


def res(note: str, finish: str = "stop") -> dict:
    return {"note": note, "finish": finish}


def test_states_are_sane() -> None:
    assert FRESH["lines"][0] == 1 and CARRY["lines"][0] == FRESH["lines"][1] + 1
    assert FRESH["seen"] and not FRESH["carry"]
    assert CARRY["carry"] == FRESH["seen"], "carry note = gold window-1 facts"
    for s in STATES:     # trace fits the trigger: the gym would fire here, not later
        assert s["trace_tokens"] <= E.notes.compact_trigger_tokens(32768)
        assert "<previous_handoff>" in s["prompt"] if s["kind"] == "carry" else True


def test_gold_note_is_perfect() -> None:
    sc = E.score(CARRY, res(note_for(CARRY, CARRY["seen"] + CARRY["carry"])))
    assert sc["recall_seen"] == 1.0 and sc["recall_carry"] == 1.0 and sc["perfect"], sc


def test_empty_and_done_none_score_zero() -> None:
    for note in ("", "Facts:\nDone: None. No project metrics extracted yet."):
        sc = E.score(FRESH, res(note))
        assert sc["recall_seen"] == 0.0 and not sc["perfect"], sc


def test_dropping_carried_facts_is_caught() -> None:
    sc = E.score(CARRY, res(note_for(CARRY, CARRY["seen"])))
    assert sc["recall_seen"] == 1.0 and sc["recall_carry"] == 0.0 and not sc["perfect"], sc


def test_decoy_is_flagged() -> None:
    d = CARRY["gt"]["decoys"][CARRY["decoys_seen"][0]]
    sc = E.score(CARRY, res(note_for(CARRY, CARRY["seen"] + CARRY["carry"], f"\n- {d['text']}")))
    assert sc["decoys"] and not sc["perfect"], sc


def test_over_cap_fails() -> None:
    sc = E.score(FRESH, res(note_for(FRESH, FRESH["seen"]), finish="length"))
    assert sc["over_cap"], sc


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print(f"ok {name}")
    print(f"{n} passed")
