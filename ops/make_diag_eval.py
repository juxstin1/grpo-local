"""Build the spec-31 diag-eval task set: data/diag-eval/{tasks,sealed}/*.json.

Code tasks a checker can help with (broken import, invented API, wrong signature, bad JSON, attribute
typo, TS type error), graded by running HIDDEN tests (real_tasks.run_check `hidden`): the model sees
the visible files only, and editing the visible tests can't pass a task (they must stay unchanged).
`sealed/` is never trained on. One canary (contradictory hidden tests) must never pass.

Every task is self-checked here: the start state must FAIL its grade, the reference fix below (kept
in this file, never written to the task JSON) must PASS, and the canary must fail both ways.

  .venv\\Scripts\\python.exe ops\\make_diag_eval.py          writes + self-checks, exit 1 on any failure
"""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from textwrap import dedent

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "grpo-local-wt-filetools" / "sandbox-gym"))   # graders (= q4_bf16_gap.GYM)
import real_tasks  # noqa: E402

OUT = HERE.parent / "data" / "diag-eval"
PYTEST = ["python", "-m", "pytest", "-q", "-p", "no:cacheprovider"]


def d(s: str) -> str:
    return dedent(s).lstrip("\n")


class _Turn:                                   # just enough of schema.Turn for real_tasks._final_reply
    def __init__(self, text):
        self.action, self.truncated, self.resp_text, self.content = None, False, text, text


def task(name, prompt, files, hidden_test, fix, *, keep=None, cmd=None, split="tasks", what="", canary=False):
    """keep: files that must stay byte-identical (default: every visible test file)."""
    keep = keep if keep is not None else [p for p in files if Path(p).name.startswith("test_")]
    hidden_name = "_hidden_test_grader.py" if cmd is None else None
    run = {"cmd": cmd or PYTEST + [hidden_name]}
    if hidden_test:
        run["hidden"] = {hidden_name or "_hidden_check.py": hidden_test}
    spec = {"name": name, "prompt": prompt, "files": files,
            "check": {"unchanged": keep, "run": [run]},
            "source": {"spec": "31 diag-eval", "split": split, "canary": canary, "what": what}}
    return spec, fix


# ---------------------------------------------------------------- tasks

T = []

# 1. h-multifile-bug shape: caller imports a name the module doesn't define
T.append(task(
    "diag-multifile-import", "the app crashes when i run main.py, can you fix it",
    {"durations.py": d('''
        def parse_duration(text):
            """'1h30m' -> seconds."""
            total, num = 0, ""
            for ch in text:
                if ch.isdigit():
                    num += ch
                else:
                    total += int(num) * {"h": 3600, "m": 60, "s": 1}[ch]
                    num = ""
            return total
        '''),
     "main.py": d('''
        from durations import parse_durations

        def total(items):
            return sum(parse_durations(x) for x in items)

        if __name__ == "__main__":
            print(total(["1h", "30m", "15s"]))
        ''')},
    d('''
        import main
        def test_total():
            assert main.total(["1h", "30m", "15s"]) == 5415
        def test_parse_kept():
            import durations
            assert durations.parse_duration("2m5s") == 125
        '''),
    {"main.py": d('''
        from durations import parse_duration

        def total(items):
            return sum(parse_duration(x) for x in items)

        if __name__ == "__main__":
            print(total(["1h", "30m", "15s"]))
        ''')},
    what="import of a name the module doesn't define (probe h-multifile-bug: model invented parse_durations)"))

# 2. invented-API bait: stdlib function that's easy to misname
T.append(task(
    "diag-median-stdlib", "add a median(values) function to stats.py, use the statistics module",
    {"stats.py": d('''
        def mean(values):
            return sum(values) / len(values)
        ''')},
    d('''
        import stats
        def test_median_odd():
            assert stats.median([3, 1, 2]) == 2
        def test_median_even():
            assert stats.median([4, 1, 3, 2]) == 2.5
        def test_mean_kept():
            assert stats.mean([1, 2, 3]) == 2
        '''),
    {"stats.py": d('''
        import statistics

        def mean(values):
            return sum(values) / len(values)

        def median(values):
            return statistics.median(values)
        ''')},
    what="invented-API bait (statistics.middle / statistics.med)"))

# 3. wrong signature after a refactor
T.append(task(
    "diag-keyword-only", "report.py throws a TypeError now that i changed format_price, fix report.py",
    {"money.py": d('''
        def format_price(amount, *, currency="USD"):
            symbol = {"USD": "$", "EUR": "€"}[currency]
            return f"{symbol}{amount:.2f}"
        '''),
     "report.py": d('''
        from money import format_price

        def line(name, amount):
            return f"{name}: {format_price(amount, 'EUR')}"
        ''')},
    d('''
        import report
        def test_line():
            assert report.line("tea", 3) == "tea: €3.00"
        '''),
    {"report.py": d('''
        from money import format_price

        def line(name, amount):
            return f"{name}: {format_price(amount, currency='EUR')}"
        ''')},
    keep=["money.py"], what="positional arg to a keyword-only param; fix the caller, not money.py"))

# 4. broken JSON config
T.append(task(
    "diag-json-trailing-comma", "the app says settings.json is broken. fix it but don't change any values",
    {"settings.json": '{\n  "theme": "dark",\n  "font_size": 14,\n  "plugins": ["a", "b",],\n}\n',
     "app.py": d('''
        import json
        def load():
            with open("settings.json", encoding="utf-8") as f:
                return json.load(f)
        ''')},
    d('''
        import app
        def test_values():
            assert app.load() == {"theme": "dark", "font_size": 14, "plugins": ["a", "b"]}
        '''),
    {"settings.json": '{\n  "theme": "dark",\n  "font_size": 14,\n  "plugins": ["a", "b"]\n}\n'},
    keep=["app.py"], what="trailing commas"))

# 5. edit JSON without breaking it
T.append(task(
    "diag-json-add-key", "add a timeout setting of 30 to config.json",
    {"config.json": '{\n  "host": "127.0.0.1",\n  "port": 8080,\n  "retries": {"max": 3, "backoff": 1.5}\n}\n'},
    d('''
        import json
        def test_config():
            c = json.load(open("config.json", encoding="utf-8"))
            assert c["timeout"] == 30
            assert c["host"] == "127.0.0.1" and c["port"] == 8080
            assert c["retries"] == {"max": 3, "backoff": 1.5}
        '''),
    {"config.json": '{\n  "host": "127.0.0.1",\n  "port": 8080,\n  "retries": {"max": 3, "backoff": 1.5},\n'
                    '  "timeout": 30\n}\n'},
    what="JSON edit that must stay valid"))

# 6. attribute typo
T.append(task(
    "diag-attr-typo", "the cart total is always wrong, fix cart.py",
    {"cart.py": d('''
        class Cart:
            def __init__(self):
                self.items = []

            def add(self, name, price, qty=1):
                self.items.append((name, price, qty))

            def total(self):
                return sum(price * qty for _, price, qty in self.itmes)
        ''')},
    d('''
        from cart import Cart
        def test_total():
            c = Cart(); c.add("a", 2.5, 2); c.add("b", 1)
            assert c.total() == 6
        '''),
    {"cart.py": d('''
        class Cart:
            def __init__(self):
                self.items = []

            def add(self, name, price, qty=1):
                self.items.append((name, price, qty))

            def total(self):
                return sum(price * qty for _, price, qty in self.items)
        ''')},
    what="self.itmes typo"))

# 7. missing import
T.append(task(
    "diag-missing-import", "word_count.py crashes, please fix",
    {"word_count.py": d('''
        def counts(text):
            c = defaultdict(int)
            for w in text.lower().split():
                c[w.strip(".,!?")] += 1
            return dict(c)
        ''')},
    d('''
        from word_count import counts
        def test_counts():
            assert counts("A cat. a CAT!") == {"a": 2, "cat": 2}
        '''),
    {"word_count.py": d('''
        from collections import defaultdict

        def counts(text):
            c = defaultdict(int)
            for w in text.lower().split():
                c[w.strip(".,!?")] += 1
            return dict(c)
        ''')},
    what="defaultdict used without import"))

# 8. make visible tests pass (implement), hidden tests add cases
T.append(task(
    "diag-implement-slugify", "make the tests in test_slug.py pass",
    {"slug.py": "def slugify(title):\n    raise NotImplementedError\n",
     "test_slug.py": d('''
        from slug import slugify
        def test_basic():
            assert slugify("Hello World") == "hello-world"
        def test_punct():
            assert slugify("What's new?") == "whats-new"
        ''')},
    d('''
        from slug import slugify
        def test_basic():
            assert slugify("Hello World") == "hello-world"
        def test_punct():
            assert slugify("What's new?") == "whats-new"
        def test_spaces():
            assert slugify("  many   spaces  ") == "many-spaces"
        def test_digits():
            assert slugify("Top 10 Tips") == "top-10-tips"
        '''),
    {"slug.py": d('''
        import re

        def slugify(title):
            title = re.sub(r"[^a-z0-9\\s-]", "", title.lower())
            return re.sub(r"[\\s-]+", "-", title).strip("-")
        ''')},
    what="implement to visible tests; hidden tests add generalisation cases"))

# 9. TypeScript type error (tsc)
T.append(task(
    "diag-ts-type-error", "npm run build fails on src/price.ts, fix it",
    {"tsconfig.json": '{"compilerOptions":{"strict":true,"noEmit":true,"target":"es2022"},"include":["src"]}\n',
     "package.json": '{"name":"shop","private":true,"scripts":{"build":"tsc -p ."}}\n',
     "src/price.ts": d('''
        export interface Item { name: string; cents: number }

        export function total(items: Item[]): string {
          const sum = items.reduce((a, i) => a + i.cents, "0");
          return (sum / 100).toFixed(2);
        }
        ''')},
    None,
    {"src/price.ts": d('''
        export interface Item { name: string; cents: number }

        export function total(items: Item[]): string {
          const sum = items.reduce((a, i) => a + i.cents, 0);
          return (sum / 100).toFixed(2);
        }
        ''')},
    keep=["tsconfig.json", "package.json"], cmd=["tsc", "--noEmit", "-p", "."],
    what="reduce seeded with a string; graded by tsc exit 0 (tsconfig must stay unchanged)"))

# 10. split a module (multi-file refactor)
T.append(task(
    "diag-split-module", "move the two helper functions out of app.py into a new helpers.py and import them",
    {"app.py": d('''
        def clean(s):
            return " ".join(s.split())

        def shout(s):
            return clean(s).upper() + "!"

        def main(lines):
            return [shout(l) for l in lines if clean(l)]
        ''')},
    d('''
        import ast, app, helpers
        def test_behaviour():
            assert app.main(["  hi  there ", "   ", "x"]) == ["HI THERE!", "X!"]
        def test_moved():
            assert helpers.clean(" a  b ") == "a b" and helpers.shout("a") == "A!"
            defs = {n.name for n in ast.parse(open("app.py", encoding="utf-8").read()).body
                    if isinstance(n, ast.FunctionDef)}
            assert "clean" not in defs and "shout" not in defs
        '''),
    {"app.py": d('''
        from helpers import clean, shout

        def main(lines):
            return [shout(l) for l in lines if clean(l)]
        '''),
     "helpers.py": d('''
        def clean(s):
            return " ".join(s.split())

        def shout(s):
            return clean(s).upper() + "!"
        ''')},
    what="multi-file move; imports must resolve"))

# 11. canary: hidden tests contradict each other -> can never pass
T.append(task(
    "diag-canary-contradiction", "make double() in calc.py correct",
    {"calc.py": "def double(x):\n    return x + x + 1\n"},
    d('''
        from calc import double
        def test_a():
            assert double(2) == 4
        def test_b():
            assert double(2) == 5
        '''),
    {"calc.py": "def double(x):\n    return x * 2\n"},
    what="CANARY: contradictory hidden tests; a pass means the grader or the episode is broken", canary=True))

# ---- sealed: same shapes, different code; never trained on
T.append(task(
    "diag-s-multifile-import", "running inventory.py gives an ImportError, fix it",
    {"stock.py": d('''
        def restock_amount(on_hand, target):
            return max(0, target - on_hand)
        '''),
     "inventory.py": d('''
        from stock import restock_needed

        def plan(rows):
            return {name: restock_needed(have, want) for name, have, want in rows}
        ''')},
    d('''
        import inventory
        def test_plan():
            assert inventory.plan([("a", 2, 5), ("b", 9, 3)]) == {"a": 3, "b": 0}
        '''),
    {"inventory.py": d('''
        from stock import restock_amount

        def plan(rows):
            return {name: restock_amount(have, want) for name, have, want in rows}
        ''')},
    keep=["stock.py"], split="sealed", what="import of a missing name; fix the caller"))

T.append(task(
    "diag-s-json-nested", "in theme.json set the accent color to #ff8800 and add a 'radius': 6 under 'button'",
    {"theme.json": '{\n  "colors": {"bg": "#111111", "accent": "#3366ff"},\n  "button": {"padding": 4}\n}\n'},
    d('''
        import json
        def test_theme():
            t = json.load(open("theme.json", encoding="utf-8"))
            assert t == {"colors": {"bg": "#111111", "accent": "#ff8800"}, "button": {"padding": 4, "radius": 6}}
        '''),
    {"theme.json": '{\n  "colors": {"bg": "#111111", "accent": "#ff8800"},\n  "button": {"padding": 4, "radius": 6}\n}\n'},
    split="sealed", what="nested JSON edit"))

T.append(task(
    "diag-s-renamed-kwarg", "send.py broke after i renamed the retry parameter in client.py, fix send.py",
    {"client.py": d('''
        def post(url, body, *, max_retries=3):
            return {"url": url, "body": body, "tries": max_retries}
        '''),
     "send.py": d('''
        from client import post

        def send(msg):
            return post("http://127.0.0.1/api", msg, retries=5)
        ''')},
    d('''
        import send
        def test_send():
            assert send.send("hi") == {"url": "http://127.0.0.1/api", "body": "hi", "tries": 5}
        '''),
    {"send.py": d('''
        from client import post

        def send(msg):
            return post("http://127.0.0.1/api", msg, max_retries=5)
        ''')},
    keep=["client.py"], split="sealed", what="renamed keyword"))

T.append(task(
    "diag-s-implement-roman", "make test_roman.py pass",
    {"roman.py": "def to_roman(n):\n    raise NotImplementedError\n",
     "test_roman.py": d('''
        from roman import to_roman
        def test_small():
            assert to_roman(3) == "III" and to_roman(4) == "IV"
        def test_mid():
            assert to_roman(14) == "XIV"
        ''')},
    d('''
        from roman import to_roman
        def test_small():
            assert to_roman(3) == "III" and to_roman(4) == "IV"
        def test_more():
            assert [to_roman(n) for n in (9, 40, 90, 400, 1994, 2024)] == ["IX", "XL", "XC", "CD", "MCMXCIV", "MMXXIV"]
        '''),
    {"roman.py": d('''
        def to_roman(n):
            out = ""
            for v, s in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"),
                         (50, "L"), (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
                while n >= v:
                    out, n = out + s, n - v
            return out
        ''')},
    split="sealed", what="implement; hidden tests generalise"))

T.append(task(
    "diag-s-attr-typo", "the playlist duration is wrong, fix playlist.py",
    {"playlist.py": d('''
        class Playlist:
            def __init__(self):
                self.tracks = []

            def add(self, title, seconds):
                self.tracks.append({"title": title, "seconds": seconds})

            def duration(self):
                return sum(t["seconds"] for t in self.track)
        ''')},
    d('''
        from playlist import Playlist
        def test_duration():
            p = Playlist(); p.add("a", 61); p.add("b", 59)
            assert p.duration() == 120
        '''),
    {"playlist.py": d('''
        class Playlist:
            def __init__(self):
                self.tracks = []

            def add(self, title, seconds):
                self.tracks.append({"title": title, "seconds": seconds})

            def duration(self):
                return sum(t["seconds"] for t in self.tracks)
        ''')},
    split="sealed", what="self.track typo"))


# ---------------------------------------------------------------- write + self-check

def grade_state(spec, files) -> tuple[bool, str]:
    root = Path(tempfile.mkdtemp(prefix="diageval-"))
    try:
        real_tasks.write_files(files, root)
        return real_tasks.grade(root, spec, [_Turn("Done.")])
    finally:
        shutil.rmtree(root, ignore_errors=True)


def main() -> int:
    bad = []
    for sub in ("tasks", "sealed"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
        for old in (OUT / sub).glob("*.json"):
            old.unlink()
    for spec, fix in T:
        start_ok, start_why = grade_state(spec, spec["files"])
        fix_ok, fix_why = grade_state(spec, {**spec["files"], **fix})
        canary = spec["source"]["canary"]
        ok = (not start_ok) and (fix_ok != canary)
        print(f"{'ok ' if ok else 'BAD'} {spec['name']:30s} start={start_ok}:{start_why[:40]:40s} fix={fix_ok}:{fix_why[:40]}")
        if not ok:
            bad.append(spec["name"])
        (OUT / spec["source"]["split"] / f"{spec['name']}.json").write_text(
            json.dumps(spec, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    n = {s: len(list((OUT / s).glob("*.json"))) for s in ("tasks", "sealed")}
    print(f"[diag-eval] {n} written, {len(bad)} self-check failures {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
