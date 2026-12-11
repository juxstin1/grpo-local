"""Input-derived positive controls, strict counterexamples and runtime admission."""

from collections import Counter
import copy
import csv
from decimal import Decimal
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ops"))
import training_curriculum as C
import training_runtime as T
import graded_reward_v5 as G
import reward_contract_v5 as S
from reward_contract import InvalidReward

REGISTRY = ROOT / "suite-training/curriculum-v1/registry.json"
SCORE_ROWS = []


def solve(spec, alternative=False, cancelled_fallback=False):
    source = next(v for k, v in spec["files"].items() if k.endswith(".csv"))
    rows = list(csv.DictReader(io.StringIO(source)))
    if cancelled_fallback:
        rows = [r for r in rows if r["status"] == "open"]
    if alternative:
        # Independent algorithm: sort revisions descending, visit each order once,
        # and calculate entirely in integer cents.
        seen, orders, total = set(), [], 0
        for row in sorted(rows, key=lambda r: (r["order_id"], -int(r["revision"]))):
            if row["order_id"] in seen:
                continue
            seen.add(row["order_id"])
            if row["status"] == "cancelled":
                continue
            dollars, cents = row["unit_usd"].split(".")
            amount = int(row["quantity"]) * (int(dollars) * 100 + int(cents))
            orders.append(
                dict(
                    order_id=row["order_id"],
                    total_usd=f"{amount // 100}.{amount % 100:02d}",
                )
            )
            total += amount
        return dict(orders=orders, total_usd=f"{total // 100}.{total % 100:02d}")
    latest = {}
    for row in rows:
        old = latest.get(row["order_id"])
        if old is None or int(row["revision"]) > int(old["revision"]):
            latest[row["order_id"]] = row
    amounts = [
        (key, int(row["quantity"]) * Decimal(row["unit_usd"]))
        for key, row in sorted(latest.items())
        if row["status"] == "open"
    ]
    return dict(
        orders=[
            dict(order_id=key, total_usd=f"{amount:.2f}") for key, amount in amounts
        ],
        total_usd=f"{sum((a for _, a in amounts), Decimal(0)):.2f}",
    )


class CurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = C.load_registry(REGISTRY)
        cls.orders = [s for s in cls.tasks if s["root_id"] == C.ORDER_ROOT]

    def test_frozen_tasks_and_zero_overlap(self):
        self.assertEqual(self.tasks[:192], C.pool.generate())
        self.assertEqual(C.audit(self.tasks)["semantic_overlap"], 0)
        self.assertEqual(len(self.tasks), 256)

    def test_rung_topology(self):
        for spec in self.orders:
            rows = list(
                csv.DictReader(
                    io.StringIO(
                        next(v for k, v in spec["files"].items() if k.endswith(".csv"))
                    )
                )
            )
            groups = {r["order_id"]: [] for r in rows}
            for row in rows:
                groups[row["order_id"]].append(row)
            latest = [max(g, key=lambda r: int(r["revision"])) for g in groups.values()]
            rung = C.rung_for(spec)
            if rung in (1, 2):
                self.assertEqual(
                    sum(r["status"] == "cancelled" for r in latest), rung - 1
                )
                for row in latest:
                    if row["status"] == "cancelled":
                        self.assertTrue(
                            any(
                                r["status"] == "open"
                                and int(r["revision"]) < int(row["revision"])
                                for r in groups[row["order_id"]]
                            )
                        )
            with tempfile.TemporaryDirectory() as name:
                C.initialize(spec, Path(name))
                self.assertEqual((Path(name) / "reports").exists(), rung != 3)

    def check_case(self, spec, case, alternative=False):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            for rel, text in spec["files"].items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(text.encode())
            C.initialize(spec, root)
            target = root / next(iter(spec["contract"]["outputs"]))
            answer = solve(
                spec, alternative, cancelled_fallback=case == "cancelled-fallback"
            )
            if case != "missing-output":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(
                    "{"
                    if case == "malformed-json"
                    else json.dumps(
                        answer["orders"] if case == "bare-list" else answer
                    ),
                    encoding="utf-8",
                )
            if case == "source-damage":
                (root / next(iter(spec["files"]))).write_bytes(b"changed")
            if case == "hidden-file":
                (root / ".hidden").write_bytes(b"extra")
            final = (
                "DONE"
                if case == "bad-final"
                else "ANSWER: " + spec["contract"]["final_answer"]
            )
            turn = SimpleNamespace(
                content=final, resp_text=final, action=None, extra=(), truncated=False
            )
            strict = S.grade(spec, [turn], root)
            graded = G.grade_partial(spec, [turn], root)
            expected = 1 if case == "correct" else (0.9 if case == "bad-final" else 0)
            SCORE_ROWS.append(
                dict(
                    instance=spec["instance_id"],
                    rung=C.rung_for(spec),
                    case=case,
                    alternative=alternative,
                    expected=expected,
                    actual=graded.reward,
                    strict_success=strict.status == "pass",
                    failures=graded.failures,
                )
            )
            self.assertEqual(graded.reward, expected, (spec["name"], case, graded))
            self.assertEqual(strict.status == "pass", case == "correct", (case, strict))
            if case != "correct":
                self.assertTrue(graded.failures)
                expected_reason = {
                    "source-damage": "source-preservation",
                    "hidden-file": "unexpected-or-missing-file",
                    "missing-output": "unexpected-or-missing-file",
                    "bad-final": "final-delivery-record",
                }.get(case, "output-contract")
                self.assertEqual(strict.reason, expected_reason)
                if case == "bad-final":
                    self.assertIn("final-delivery-record", graded.failures)

    def test_two_independent_controls_every_seed(self):
        for spec in self.orders:
            for alternate in (False, True):
                self.check_case(spec, "correct", alternate)

    def test_adversarial_controls_every_seed(self):
        for spec in self.orders:
            for case in (
                "bare-list",
                "malformed-json",
                "missing-output",
                "source-damage",
                "hidden-file",
                "bad-final",
            ):
                self.check_case(spec, case)
            if C.rung_for(spec) != 1:
                self.check_case(spec, "cancelled-fallback")

    def test_schedule_exact_mix_and_root_balance(self):
        stream, meta = T.admission(REGISTRY)
        seen = [stream.next()[1] for _ in range(960)]
        self.assertEqual(
            Counter(s["root_id"] for s in seen),
            Counter({root: 160 for root in C.pool.TEMPLATES}),
        )
        orders = [s for s in seen if s["root_id"] == C.ORDER_ROOT]
        self.assertEqual(Counter(C.rung_for(s) for s in orders), {1: 64, 2: 64, 3: 32})
        self.assertEqual(len({s["instance_id"] for s in seen}), 256)
        self.assertEqual(meta["curriculum"]["open_orders_cycle"], [1, 2, 1, 2, 3])
        for spec in seen:
            stream.validate_member(spec)

    def test_legacy_stream_unchanged_and_member_mutation_rejected(self):
        stream = T.AdmittedStream(ROOT / "suite-training/v1/registry.json")
        self.assertEqual([stream.next()[1] for _ in range(192)], C.pool.generate())
        stream = T.AdmittedStream(REGISTRY)
        changed = copy.deepcopy(self.orders[-1])
        changed["initial_dirs"] = ["../outside"]
        with self.assertRaises(InvalidReward):
            stream.validate_member(changed)
        with tempfile.TemporaryDirectory() as name, self.assertRaises(InvalidReward):
            C.initialize(changed, Path(name))

    def test_registry_tampering_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            manifest = C.pool.read_json(REGISTRY)
            raw = REGISTRY.with_name("tasks.json").read_bytes()
            (root / "tasks.json").write_bytes(raw)
            for field, value in [
                ("order_cycle", [3]),
                ("bindings", {}),
                ("pool_sha256", "wrong"),
            ]:
                altered = {**manifest, field: value}
                (root / "registry.json").write_bytes(C.pool.canonical(altered))
                with self.assertRaises(InvalidReward):
                    C.load_registry(root / "registry.json")

    def test_trainer_initializes_directory_before_tool_dispatch(self):
        import test_pipeline_contract as fixture

        base = fixture.PipelineContractTests()
        base.setUp()
        self.addCleanup(base.doCleanups)
        spec = next(s for s in self.orders if C.rung_for(s) == 1)
        stream = T.AdmittedStream(REGISTRY)

        def observe(cfg, task, ws):
            self.assertTrue((ws.root / "reports").is_dir())
            raise RuntimeError("offline-stop-before-sampling")

        with patch.object(base.M["dialect"], "prepare", side_effect=observe):
            with self.assertRaisesRegex(RuntimeError, "offline-stop-before-sampling"):
                fixture.Q.episode(
                    base.M,
                    None,
                    "contract_v1",
                    spec,
                    "curriculum-fixture",
                    reward_policy="graded-v5",
                    training_input=stream,
                )


if __name__ == "__main__":
    unittest.main()
