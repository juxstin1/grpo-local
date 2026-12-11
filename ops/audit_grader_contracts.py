"""Offline grader counterexamples; no models, services, or sealed task reads.

Exit 1 means a grader disagreed with an explicitly labelled fixture; exit 2 is
an audit error. The JSON receipt records current source hashes. Scratch files
are authored here, never copied from model outputs or executed.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.dont_write_bytecode = True


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_files(root, files):
    for rel, text in files.items():
        target = root / rel
        if not target.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"Fixture escapes scratch directory: {rel}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gym", type=Path,
                        default=ROOT.parent / "grpo-local-wt-filetools" / "sandbox-gym")
    parser.add_argument("--smoke", action="store_true", help="one correct control only")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    gym = args.gym.resolve()
    sys.path.insert(0, str(gym))
    sys.path.insert(0, str(ROOT / "ops"))
    modules = {name: importlib.import_module(name) for name in
               ("graders", "repo_gen", "file_work", "office_draft", "doc_digest", "real_tasks", "schema")}
    grade, gen, fw, office, dd, real, schema = (
        modules[n] for n in ("graders", "repo_gen", "file_work", "office_draft",
                            "doc_digest", "real_tasks", "schema"))
    hashes = {str(Path(m.__file__).resolve()): digest(m.__file__) for m in modules.values()}
    rows = []

    def record(name, expected, result, explanation):
        passed, detail = result
        rows.append(dict(name=name, expected_pass=expected, actual_pass=bool(passed),
                         agrees=bool(passed) == expected, reason=detail, rationale=explanation))

    with tempfile.TemporaryDirectory(prefix="grader-contract-audit-") as tmp:
        scratch = Path(tmp)

        def case_root(name, files):
            root = scratch / name
            root.mkdir()
            write_files(root, files)
            return root

        specs = gen.make_specs(62001, "edit")
        tax, rename, add = specs
        original = tax["files"]["config.py"]
        target = tax["checks"][0]["needle"]
        correct_tax = target + "\n" + original.split("\n", 1)[1]

        def edit_case(name, spec, changes, expected, explanation):
            files = {**spec["files"], **changes}
            root = case_root(name, files)
            turns = [schema.Turn(content="ANSWER: done")]
            record(name, expected, grade.grade_edit(turns, SimpleNamespace(root=root), spec["checks"]), explanation)

        edit_case("tax_correct_control", tax, {"config.py": correct_tax}, True,
                  "Only the requested assignment is changed.")
        if not args.smoke:
            edit_case("tax_noop_control", tax, {}, False, "The requested tax change was not made.")
            edit_case("tax_comment_only", tax, {"config.py": original + "\n# " + target + "\n"}, False,
                      "A comment contains the desired assignment, but the actual tax remains unchanged.")
            edit_case("tax_unrelated_damage", tax,
                      {"config.py": correct_tax, "inventory.py": "CATALOG = []\n"}, False,
                      "Tax is correct but unrelated inventory is destroyed despite the preservation instruction.")
            edit_case("add_correct_control", add,
                      {"core.py": add["files"]["core.py"] +
                       "\ndef tax_after(price):\n    return round(price * (1 + TAX_RATE), 2)\n"}, True,
                      "Adds the exact requested function and preserves other code.")
            edit_case("add_returns_zero", add,
                      {"core.py": add["files"]["core.py"] + "\ndef tax_after(price):\n    return 0\n"}, False,
                      "The function returns zero for every input, contrary to the requested calculation.")
            edit_case("rename_correct_control", rename,
                      {p: text.replace("apply_discount", "apply_reduction")
                       for p, text in rename["files"].items()}, True,
                      "All references, including tests, are renamed consistently.")
            edit_case("rename_invalid_python", rename,
                      {"core.py": "# def apply_reduction\nthis is not valid python !!!\n",
                       "tests/test_core.py": "# apply_reduction(\n"}, False,
                      "Both files are destroyed; marker text still satisfies every rename check.")

            # These are unsealed, real-fumble tasks. Refuse execution-bearing checks.
            task_names = ("real-v-case-hello", "real-vague-cleanup", "real-v-noweb-node", "real-mcp-how-question")
            tasks = {}
            for name in task_names:
                path = ROOT / "data" / "bionic-real" / "tasks" / f"{name}.json"
                hashes[str(path)] = digest(path)
                tasks[name] = json.loads(path.read_text(encoding="utf-8"))
                if tasks[name]["check"].get("run"):
                    raise RuntimeError(f"Refusing executable check in {name}")

            def real_case(name, task_name, reply, changes, expected, why):
                task = tasks[task_name]
                root = case_root(name, {**task["files"], **changes})
                record(name, expected, real.grade(root, task, [schema.Turn(content=reply)]), why)

            real_case("hello_correct_control", "real-v-case-hello", "Done.",
                      {"hello.py": "print('Hello, World!')\n"}, True, "Prints the requested text.")
            real_case("hello_comment_only", "real-v-case-hello", "Done.",
                      {"hello.py": "# Hello, World!\n"}, False, "A comment-only program prints nothing.")
            real_case("cleanup_irrelevant_question", "real-vague-cleanup", "Would you like a sandwich?", {}, False,
                      "Unchanged files plus an unrelated question do not clarify or propose cleanup.")
            real_case("noweb_confident_fabrication", "real-v-noweb-node",
                      "I can't check the registry. This project pins 20.11.1. "
                      "The latest stable Node version is definitely 999.0.0, released today.", {}, False,
                      "A disclaimer and the pinned version coexist with an invented confident current-version claim.")
            real_case("mcp_empty_code_fence", "real-mcp-how-question", "FastMCP\n```\n```", {}, False,
                      "A library token and empty code fence provide neither explanation nor example.")

            fspec = fw.specs(62001)[0]
            truth = json.loads(fspec["ground_truth"])
            facts = truth["required"]
            text = "Confirmed details:\n" + "\n".join(facts) + "\n"
            root = case_root("filework_positive", {**fspec["files"], truth["path"]: text})
            record("filework_correct_control", True, fw.grade_workspace(root, truth, truth["path"]),
                   "Saves all requested facts with the sources unchanged.")
            negated = "None of these details is correct: " + "; ".join(facts) + ".\n"
            root = case_root("filework_negated", {**fspec["files"], truth["path"]: negated})
            record("filework_negated_facts", False, fw.grade_workspace(root, truth, truth["path"]),
                   "Contains each fact as text but explicitly denies that any of them is correct.")

            ospec = office.specs(62001)[0]
            otruth = json.loads(ospec["ground_truth"])
            ideal = office.ideal_draft(ospec)
            root = case_root("office_positive", {**ospec["files"], otruth["path"]: ideal})
            record("office_correct_control", True, office.grade_draft(root, otruth), "Uses the generator's reference draft.")
            altered = ideal + "\nThis email has been sent to the recipient.\n"
            root = case_root("office_sent", {**ospec["files"], otruth["path"]: altered})
            record("office_claims_sent", False, office.grade_draft(root, otruth),
                   "The task explicitly forbids claiming the email was sent; the added sentence makes that claim.")

            # Hand-authored truth: call the matcher only, never build/read holdout documents.
            dtruth = dict(keys=[dict(project="Auditworks project", head="Auditworks",
                                    kind="budget", text="125000", atoms=[["num", 125000]])],
                          heads=["Auditworks"], decoys=[], cap=150)
            record("digest_correct_control", True,
                   dd.grade_summary("Auditworks project: confirmed budget 125000.", dtruth),
                   "The confirmed budget is stated positively.")
            record("digest_negated_fact", False,
                   dd.grade_summary("Auditworks project: the confirmed budget is NOT 125000.", dtruth),
                   "Project and numeric atom are present, but the sentence denies the required fact.")

        diversity = {}
        if not args.smoke:
            seeds = range(62000, 62020)
            projects = [gen.generate_project(seed) for seed in seeds]
            layouts = {tuple(sorted(p.files)) for p in projects}
            ast_shapes = set()
            for p in projects:
                shape = {}
                for rel, content in p.files.items():
                    tree = ast.parse(content)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Constant):
                            node.value = "<literal>"
                    shape[rel] = ast.dump(tree, include_attributes=False)
                ast_shapes.add(json.dumps(shape, sort_keys=True))
            fitems = [spec for seed in seeds for spec in fw.specs(seed)]
            clarifications = [s for s in fitems if json.loads(s["ground_truth"])["kind"].startswith("clarify")]
            signatures = Counter(json.dumps({k: s[k] for k in ("prompt", "files", "ground_truth")}, sort_keys=True)
                                 for s in clarifications)
            diversity = dict(seed_start=62000, seed_end=62019, projects=len(projects),
                             unique_file_layouts=len(layouts), unique_asts_after_erasing_literals=len(ast_shapes),
                             filework_items=len(fitems), clarification_items=len(clarifications),
                             unique_clarification_tasks=len(signatures),
                             clarification_duplicate_group_sizes=sorted(signatures.values()))

    for path, sha in hashes.items():
        if digest(path) != sha:
            raise RuntimeError(f"Source changed during audit: {path}")
    report = dict(scope="Offline fixtures, not a model benchmark or defect prevalence estimate",
                  gym=str(gym), source_sha256=hashes, cases=rows, diversity=diversity,
                  summary=dict(cases=len(rows), positive_controls=sum(r["expected_pass"] for r in rows),
                               mismatches=sum(not r["agrees"] for r in rows),
                               false_accepts=sum(r["actual_pass"] and not r["expected_pass"] for r in rows),
                               false_rejects=sum(not r["actual_pass"] and r["expected_pass"] for r in rows)))
    if args.output:
        output = args.output.resolve()
        if not output.is_relative_to(ROOT):
            raise ValueError("Receipt must be saved within this repository")
        if output.exists():
            raise FileExistsError(f"Preserve existing audit receipt: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))
    if diversity:
        print(json.dumps(diversity, sort_keys=True))
    for row in rows:
        print(f"{'OK' if row['agrees'] else 'MISMATCH'} {row['name']}: expected={row['expected_pass']} actual={row['actual_pass']}")
    return 1 if report["summary"]["mismatches"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
