"""Training tasks from real material (data/real-pool-v1): environments, grader, controls, selftest.

TRAINING pool, not eval (data/local-jobs-v1/v2 stay held out). Untrusted code and data only ever run inside
networkless Docker sandboxes, never on the Windows host.

Environments (task["env"]):
  juce  shell image grpo-juce-sandbox:1 (g++, CMake, Ninja, JUCE 9.0.2 at /opt/JUCE). The episode's build dir is
        a volume prebuilt from the BROKEN start state (`-k 0`), so no object or dep file holds the answer.
        Grader image grpo-juce-real-<repo>:1 = original prebuilt (+ data/real-pool-v1/harness/<repo>/ behaviour
        tests); the model never sees it.
  work  shell image grpo-work-sandbox:1 (PostgreSQL 16, sqlite3, python3; ops/work_sandbox/Dockerfile).
        task["db"] = {"engine": "postgres"|"sqlite", "seed": <seeds/...>, "setup": <SQL>, "database"|"path"}.
        Postgres: the data dir is a per-episode volume; every shell call is wrapped in pg-up/pg-down so psql
        works inside it. SQLite: the .db file sits in the workspace.

  python ops/real_pool.py image <repo>            # JUCE grader image
  python ops/real_pool.py base <task.json>        # build the task's start-state volume / db file
  python ops/real_pool.py controls <task.json>    # start fails, refs pass, near misses fail
  python ops/real_pool.py selftest <task.json>    # no model: drive the real Bionic shell tool, then grade
"""
from __future__ import annotations

import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from contextvars import ContextVar
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import jobs_checks  # noqa: E402  (file checks + reply check)
if __package__:
    from .real_pool_research import ResearchSession
else:
    from real_pool_research import ResearchSession

DATA = ROOT / "data" / "real-pool-v1"
REPOS, SEEDS, HARNESS = DATA / "repos", DATA / "seeds", DATA / "harness"
WORK = ROOT / "runs" / "real-pool"
JUCE_IMAGE = "grpo-juce-sandbox:1"
WORK_IMAGE = "grpo-work-sandbox:1"
PGDATA = "/var/lib/postgresql/data"
SKIP = {"SOURCE.json"}
BINARY = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".wav", ".ttf", ".otf", ".pdf", ".zip"}
FIXED_MTIME = 1577836800  # 2020-01-01: JUCE task files are stamped with it so prebuilt objects are newer
SQLITE_SIDE = ("-wal", "-shm", "-journal")
EPISODE_IMAGES: ContextVar[dict[str, str] | None] = ContextVar("real_pool_images", default=None)


# --- helpers --------------------------------------------------------------------------------------------

class InvalidGrade(RuntimeError):
    """The verifier did not complete. Never assign a reward or count a negative control."""


def _image(tag: str) -> str:
    pins = EPISODE_IMAGES.get()
    if pins is None:  # Existing image preparation and development controls.
        return tag
    image = pins.get(tag)
    if not isinstance(image, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
        raise InvalidGrade(f"Missing local CPU sandbox image ID for {tag}")
    return image


def _docker(args: list[str], timeout: int, stdin: str | None = None) -> tuple[int, str]:
    p = subprocess.run(["docker", *args], capture_output=True, text=True, errors="replace", timeout=timeout,
                       input=stdin, encoding="utf-8")
    return p.returncode, p.stdout + p.stderr


def _verify_docker(args: list[str], timeout: int, stdin: str | None = None) -> tuple[int, str]:
    if EPISODE_IMAGES.get() is not None and args[0] == "run":
        args = ["run", "--pull=never", *args[1:]]
    try:
        code, out = _docker(args, timeout=timeout, **({"stdin": stdin} if stdin is not None else {}))
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise InvalidGrade(f"Docker unavailable or timed out: {type(exc).__name__}") from exc
    if code < 0 or code in (124, 125, 126, 127, 137, 143):
        raise InvalidGrade(f"Docker verifier exited {code}: {out[-300:]}")
    return code, out


def _require_count(label: str, expected: int, results: list) -> None:
    if len(results) != expected:
        raise InvalidGrade(f"{label}: expected {expected} results, received {len(results)}")


def _host(p: Path) -> str:
    return str(Path(p).resolve())


def load(task_path: Path | str) -> tuple[dict, dict]:
    task = json.loads(Path(task_path).read_text(encoding="utf-8"))
    ctl = json.loads((DATA / "controls" / f"{task['name']}.json").read_text(encoding="utf-8"))
    return task, ctl


def env_of(task: dict) -> str:
    return task.get("env") or ("juce" if "real_compile" in task["check"] else "work")


def repo_meta(repo: str) -> dict:
    return json.loads((REPOS / repo / "SOURCE.json").read_text(encoding="utf-8"))


def repo_files(repo: str) -> dict[str, str]:
    """Text files of the prepped repo, keyed by workspace path '<repo>/<rel>' (CRLF/LF bytes kept)."""
    out = {}
    base = REPOS / repo
    for p in sorted(base.rglob("*")):
        if p.is_file() and p.name not in SKIP and p.suffix.lower() not in BINARY:
            with open(p, encoding="utf-8", newline="") as f:
                out[f"{repo}/{p.relative_to(base).as_posix()}"] = f.read()
    return out


def repo_binaries(repo: str) -> dict[str, str]:
    """Binary files of the prepped repo (base64), keyed like repo_files."""
    import base64
    base = REPOS / repo
    return {f"{repo}/{p.relative_to(base).as_posix()}": base64.b64encode(p.read_bytes()).decode("ascii")
            for p in sorted(base.rglob("*")) if p.is_file() and p.suffix.lower() in BINARY}


def write_binaries(root: Path, binaries: dict[str, str]) -> None:
    import base64
    for rel, b64 in binaries.items():
        (Path(root) / rel).parent.mkdir(parents=True, exist_ok=True)
        (Path(root) / rel).write_bytes(base64.b64decode(b64))


def _apply(files: dict[str, str], edits: list[dict]) -> dict[str, str]:
    out = dict(files)
    for e in edits:
        text = out[e["file"]]
        assert text.count(e["old"]) == 1, (e["file"], e["old"][:60], text.count(e["old"]))
        out[e["file"]] = text.replace(e["old"], e["new"])
    return out


def _write_ws(files: dict[str, str], name: str, binaries: dict[str, str] | None = None) -> Path:
    ws = WORK / "ws" / name
    if ws.exists():
        shutil.rmtree(ws)
    write_inputs(ws, files, binaries)
    return ws


def write_inputs(ws: Path, files: dict[str, str], binaries: dict[str, str] | None = None) -> None:
    """Materialize a task only in a new workspace."""
    ws.mkdir(parents=True, exist_ok=False)
    for rel, text in files.items():
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(text, encoding="utf-8", newline="\n")
    write_binaries(ws, binaries or {})


def _stamp(ws_root: Path, repo: str) -> None:
    for p in (Path(ws_root) / repo).rglob("*"):
        if p.is_file():
            os.utime(p, (FIXED_MTIME, FIXED_MTIME))


def base_volume(task: dict) -> str:
    return f"jr-base-{task['name']}"


def _fresh_volume(vol: str) -> None:
    _docker(["volume", "rm", "-f", vol], 60)
    _docker(["volume", "create", vol], 60)


def drop_volume(vol: str | None) -> None:
    if vol:
        _docker(["volume", "rm", "-f", vol], 60)


def _copy_volume(src: str, dst: str, *, allocated: bool = False) -> None:
    code, _ = _verify_docker(["volume", "inspect", src], 60)
    if code:
        raise InvalidGrade(f"Missing base volume: {src}")
    if not allocated:
        _fresh_volume(dst)
    code, out = _verify_docker(["run", "--rm", "--network", "none", "-v", f"{src}:/from:ro", "-v", f"{dst}:/to",
                                _image(WORK_IMAGE), "sh", "-c", "cp -a /from/. /to/"], 600)
    if code:
        raise InvalidGrade(f"Copying base volume failed: {out[-300:]}")


# --- JUCE env -------------------------------------------------------------------------------------------

def image_name(repo: str) -> str:
    return f"grpo-juce-real-{repo}:1"


def image(repo: str) -> None:
    ctx = WORK / "ctx" / repo
    if ctx.exists():
        shutil.rmtree(ctx)
    ctx.mkdir(parents=True)
    shutil.copytree(REPOS / repo, ctx / repo, ignore=shutil.ignore_patterns(*SKIP))
    harness = HARNESS / repo
    extra = ""
    if harness.is_dir():
        shutil.copytree(harness, ctx / "harness")
        extra = (f"COPY harness /grader/harness\n"
                 f"RUN echo 'add_subdirectory(/grader/harness ${{CMAKE_BINARY_DIR}}/grader_harness)' "
                 f">> /work/{repo}/CMakeLists.txt\n")
    (ctx / "Dockerfile").write_text(
        f"FROM {JUCE_IMAGE}\n"
        f"COPY {repo} /work/{repo}\n" + extra +
        f"RUN cd /work/{repo} && cmake -S . -B build -G Ninja > /tmp/configure.log 2>&1 "
        f"&& cmake --build build\n"
        f"WORKDIR /work/{repo}\n", encoding="ascii")
    t0 = time.time()
    subprocess.run(["docker", "build", "--network", "none", "-t", image_name(repo), str(ctx)], check=True)
    print(f"[built] {image_name(repo)} in {time.time() - t0:.0f}s", flush=True)


def compile_check(ws: Path, repo: str, rels: list[str], harness: str | None = None,
                  run: str | None = None) -> tuple[bool, str]:
    """Overlay the candidate's allowed files on the original tree in the grader image, rebuild, and run the
    behaviour test if any. Only files the task may change are copied, so nothing else the model wrote runs."""
    meta = repo_meta(repo)
    WORK.mkdir(parents=True, exist_ok=True)
    cand = Path(tempfile.mkdtemp(prefix="cand-", dir=WORK))
    try:
        for rel in rels:
            (cand / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ws / rel, cand / rel)
        # Build both targets in one checked step. The image already has an old harness
        # binary, which must never run if relinking the candidate failed.
        targets = meta["target"] + (f" {harness}" if harness else "")
        cmd = (f"cp -r /cand/. /work/ && cd /work/{repo} || exit 20; "
               f"cmake --build build --target {targets} 2>&1 || "
               "{ rc=$?; [ \"$rc\" -eq 1 ] && exit 10; exit 20; }; ")
        if harness:
            cmd += (f"{run or './build/grader_harness/' + harness} 2>&1 || "
                    "{ case $? in 126|127|137|143) exit 20;; *) exit 11;; esac; }; ")
        cmd += "printf '\\nGRPO_BUILD_COMPLETE\\n'"
        code, out = _verify_docker(["run", "--rm", "--network", "none", "-v", f"{_host(cand)}:/cand:ro",
                                    _image(image_name(repo)), "sh", "-c", cmd], timeout=900)
    finally:
        shutil.rmtree(cand, ignore_errors=True)
    if code == 10:
        return False, out[-2000:]
    if code == 11 and harness:
        return False, "harness:\n" + out[-2000:]
    if code != 0 or out.splitlines().count("GRPO_BUILD_COMPLETE") != 1:
        raise InvalidGrade(f"JUCE verifier exited {code}: {out[-300:]}")
    return True, ""


def juce_base(task: dict) -> None:
    """Prebuild the START state (-k 0, all targets) into the task's base volume."""
    repo = task["check"]["real_compile"]["repo"]
    ws = _write_ws(task["files"], f"{task['name']}--base", task.get("binary_files"))
    _stamp(ws, repo)
    vol = base_volume(task)
    _fresh_volume(vol)
    # The files the task is about are left uncompiled, so the model's first build shows their real
    # errors/warnings instead of "no work to do".
    drop = "; ".join(f"find build -name '{Path(rel).name}.o' -delete" for rel in task["check"].get("may_change", []))
    cmd = (f"cd /work/{repo} && cmake -S . -B build -G Ninja > /dev/null 2>&1 && "
           f"cmake --build build -- -k 0 > /dev/null 2>&1; echo PREBUILT; du -sh build; "
           f"{drop}; cmake --build build 2>&1 | grep -E 'warning|error' | head -4; {drop}")
    _, out = _docker(["run", "--rm", "--network", "none", "-v", f"{_host(ws)}:/work",
                      "-v", f"{vol}:/work/{repo}/build", JUCE_IMAGE, "sh", "-c", cmd], timeout=1200)
    print(out[-2000:], flush=True)


# --- work env (databases, docs, research) ---------------------------------------------------------------

def _sqlite_cache(task: dict) -> Path:
    return WORK / "cache" / f"{task['name']}.db"


def db_base(task: dict) -> None:
    db = task.get("db")
    if not db:
        return
    seed_dir = SEEDS / Path(db["seed"]).parent
    seed_name = Path(db["seed"]).name
    if db["engine"] == "postgres":
        vol = base_volume(task)
        _fresh_volume(vol)
        script = (f"runuser -u postgres -- initdb -D {PGDATA} -A trust -U postgres > /dev/null && pg-up > /dev/null && "
                  f"psql -X -q -v ON_ERROR_STOP=1 -f /seed/{seed_name} > /dev/null && "
                  f"psql -X -q -v ON_ERROR_STOP=1 -d {db['database']} -f - && pg-down > /dev/null && echo BASE_OK")
        code, out = _docker(["run", "--rm", "-i", "--network", "none", "-v", f"{vol}:{PGDATA}",
                             "-v", f"{_host(seed_dir)}:/seed:ro", WORK_IMAGE, "sh", "-c", script],
                            600, stdin=db.get("setup", ""))
    else:
        cache = _sqlite_cache(task)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.unlink(missing_ok=True)
        script = (f"sqlite3 -bail /out/{cache.name} < /seed/{seed_name} && "
                  f"sqlite3 -bail /out/{cache.name} && echo BASE_OK")
        code, out = _docker(["run", "--rm", "-i", "--network", "none", "-v", f"{_host(cache.parent)}:/out",
                             "-v", f"{_host(seed_dir)}:/seed:ro", WORK_IMAGE, "sh", "-c", script],
                            600, stdin=db.get("setup", ""))
    assert code == 0 and "BASE_OK" in out, out[-2000:]
    print(f"[base] {task['name']} {db['engine']} ok", flush=True)


def db_sql(task: dict, ws: Path, vol: str | None, sql: str) -> tuple[int, str]:
    """Run SQL against the episode's database state (grader/controls side, not the model's tool)."""
    db = task["db"]
    if db["engine"] == "postgres":
        if not vol:
            raise InvalidGrade("No Postgres episode volume")
        script = (f"pg-up > /dev/null || exit 20; psql -X -At -v ON_ERROR_STOP=1 -d {db['database']} -f -; rc=$?; "
                  "pg-down > /dev/null || exit 20; exit $rc")
        return _verify_docker(["run", "--rm", "-i", "--network", "none", "-v", f"{vol}:{PGDATA}", _image(WORK_IMAGE),
                               "sh", "-c", script], 300, stdin=sql)
    return _verify_docker(["run", "--rm", "-i", "--network", "none", "-v", f"{_host(ws)}:/work", _image(WORK_IMAGE),
                           "sqlite3", "-bail", f"/work/{db['path']}"], 300, stdin=sql)


_PG_HASH = "SELECT '{t}=' || md5(coalesce(string_agg(x::text, E'\\n' ORDER BY x::text), '')) FROM {t} x;"
_SQLITE_HASH = """
import hashlib, sqlite3, sys
con = sqlite3.connect('file:' + sys.argv[1] + '?mode=ro', uri=True)
for t in sys.argv[2:]:
    rows = sorted(repr(r) for r in con.execute('SELECT * FROM "%s"' % t))
    print(t + '=' + hashlib.md5('\\n'.join(rows).encode()).hexdigest())
"""


def _parse_hashes(out: str, tables: list[str]) -> dict[str, str]:
    pairs = [line.partition("=") for line in out.splitlines() if line.strip()]
    _require_count("table hashes", len(tables), pairs)
    if {key for key, _, _ in pairs} != set(tables) or any(
            not re.fullmatch("[0-9a-f]{32}", digest) for _, _, digest in pairs):
        raise InvalidGrade("Malformed table hash output")
    return {key: digest for key, _, digest in pairs}


def db_state(task: dict, ws: Path, vol: str | None) -> tuple[dict[str, str], list[str]]:
    """(table hashes, expect-query outputs) for the database in its current state."""
    db, chk = task["db"], task["check"]
    tables = list(chk.get("db_tables", {})) or db.get("hash_tables", [])
    queries = [e["sql"] for e in chk.get("db_expect", [])]
    if db["engine"] == "postgres":
        sep = "SELECT '#--#';"
        sql = "".join(_PG_HASH.format(t=t) for t in tables) + "".join(sep + q.rstrip(";") + ";" for q in queries)
        code, out = db_sql(task, ws, vol, sql)
    else:
        tmp = Path(tempfile.mkdtemp(prefix="db-", dir=WORK))
        try:
            for suffix in ("",) + SQLITE_SIDE:
                src = Path(ws) / (db["path"] + suffix)
                if src.is_file():
                    shutil.copyfile(src, tmp / (Path(db["path"]).name + suffix))
            name = Path(db["path"]).name
            code, out = _verify_docker(["run", "--rm", "-i", "--network", "none", "-v", f"{_host(tmp)}:/db",
                                        _image(WORK_IMAGE), "python3", "-", f"/db/{name}", *tables], 300, stdin=_SQLITE_HASH)
            if code:
                if code == 1 and "sqlite3." in out:
                    return {}, ["ERROR unreadable database"] * len(queries)
                raise InvalidGrade(f"SQLite hash verifier exited {code}: {out[-300:]}")
            outs = []
            for q in queries:
                c2, o2 = _verify_docker(["run", "--rm", "-i", "--network", "none", "-v", f"{_host(tmp)}:/db",
                                         _image(WORK_IMAGE), "sqlite3", "-bail", "-readonly", f"/db/{name}"], 300, stdin=q)
                if c2 not in (0, 1):
                    raise InvalidGrade(f"SQLite query verifier exited {c2}")
                outs.append(o2.strip() if c2 == 0 else f"ERROR {o2.strip()[:200]}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return _parse_hashes(out, tables), outs
    if code == 3:  # psql ON_ERROR_STOP, e.g. candidate failed to create the view
        return {}, [f"ERROR {out.strip()[:300]}"] * len(queries)
    if code != 0:
        raise InvalidGrade(f"Postgres verifier exited {code}: {out[-300:]}")
    head, *rest = out.split("#--#")
    _require_count("Postgres queries", len(queries), rest)
    return _parse_hashes(head, tables), [r.strip() for r in rest]


# --- env dispatch ---------------------------------------------------------------------------------------

def build_base(task: dict) -> None:
    if env_of(task) == "juce":
        juce_base(task)
    else:
        db_base(task)


def shell_image(task: dict) -> str:
    return _image(task.get("image") or (JUCE_IMAGE if env_of(task) == "juce" else WORK_IMAGE))


def needs_volume(task: dict) -> bool:
    return env_of(task) == "juce" or task.get("db", {}).get("engine") == "postgres"


def prepare(ws_root: Path, task: dict, vol: str | None, *, allocated: bool = False) -> None:
    """After the task files are written into the workspace: give the episode its start state."""
    if env_of(task) == "juce":
        repo = task["check"]["real_compile"]["repo"]
        _stamp(ws_root, repo)
        (Path(ws_root) / repo / "build").mkdir(parents=True, exist_ok=True)
    db = task.get("db")
    if db and db["engine"] == "sqlite":
        shutil.copyfile(_sqlite_cache(task), Path(ws_root) / db["path"])
    if needs_volume(task):
        assert vol
        _copy_volume(base_volume(task), vol, allocated=allocated)


def make_runner(Runner, task: dict, vol: str | None):
    """The model's shell: the gym Runner (networkless docker), pointed at this task's sandbox."""
    if env_of(task) == "juce":
        at = f"/work/{task['check']['real_compile']['repo']}/build"

        class JuceRunner(Runner):
            def shell(self, workdir, cwd, command, timeout_ms):
                return self._docker_proc(workdir, cwd, ["sh", "-c", command], timeout_ms,
                                         extra_mounts=[(vol, at)])
        return JuceRunner("docker", image=_image(JUCE_IMAGE))
    if task.get("db", {}).get("engine") == "postgres":
        wrap = ('pg-up >/dev/null 2>&1 || exit 125; sh -c "$1"; rc=$?; '
                'pg-down >/dev/null 2>&1 || exit 125; exit $rc')

        class PgRunner(Runner):
            def shell(self, workdir, cwd, command, timeout_ms):
                return self._docker_proc(workdir, cwd, ["sh", "-c", wrap, "sh", command], timeout_ms,
                                         extra_mounts=[(vol, PGDATA)])
        return PgRunner("docker", image=_image(WORK_IMAGE))
    return Runner("docker", image=shell_image(task))


# --- grader ---------------------------------------------------------------------------------------------

def _file_failures(ws: Path, task: dict) -> list[str]:
    """Keep training preservation stricter than the historical held-out text grader."""
    chk = task["check"]
    absent = set(chk.get("expect_absent", []))
    editable = set(chk.get("may_change", []))
    expected = chk.get("expect_equal", {})
    failures = []
    for rel, value in task["files"].items():
        if rel in absent or (rel in editable and rel not in expected):
            continue
        path = ws / rel
        if path.is_file() and path.read_bytes() != expected.get(rel, value).encode("utf-8"):
            failures.append(f"changed-bytes:{rel}")
    if task.get("job") == "cleanup":
        # Keep parents that become empty after the required deletions.
        files = set(task["files"]) | set(task.get("binary_files", {}))
        removed = set(chk["dirs_absent"])
        parents = {d.as_posix() for f in files for d in Path(f).parents if d != Path(".")}
        keep = {d for d in parents if not any(d == r or d.startswith(r + "/") for r in removed)}
        actual = {d.relative_to(ws).as_posix() for d in ws.rglob("*") if d.is_dir()}
        failures.extend("deleted-dir:" + d for d in sorted(keep - actual))
        failures.extend("unexpected-dir:" + d for d in sorted(actual - keep))
    return failures


def _same_except(base: str, candidate: str, spec: dict) -> bool:
    if "ignore" in spec:
        # The include repair permits one insertion. Existing includes must stay in order.
        before, after = base.splitlines(keepends=True), candidate.splitlines(keepends=True)
        return len(after) == len(before) + 1 and any(
            re.match(spec["ignore"], line) and after[:i] + after[i + 1:] == before
            for i, line in enumerate(after))

    def mask(text: str) -> str:
        pattern = spec["mask"].replace(r"\n", r"\r?\n")
        return re.sub(pattern, "<MASKED>", text, count=1, flags=re.S | re.M)
    return mask(base) == mask(candidate)


def grade(ws: Path, task: dict, reply: str | None, vol: str | None = None,
          *, research: ResearchSession | None = None) -> dict:
    """jobs_checks.grade (files + reply) plus the pool's keys:
      same_except   {rel: {"base": text, "ignore"?: line-regex, "mask"?: block-regex}}  the rest must be identical
      real_compile  {"repo", "harness"?}   builds in the grader image (may_change files only), runs the harness
      db_expect     [{"sql", "out"}]       query output on the final database must equal out
      db_tables     {table: hash}          table contents must equal the reference state's"""
    ws = Path(ws)
    chk = dict(task["check"])
    se = chk.pop("same_except", {})
    rc = chk.pop("real_compile", None)
    db_expect, db_tables = chk.pop("db_expect", []), chk.pop("db_tables", {})
    run_expect = chk.pop("run_expect", [])
    binaries = task.get("binary_files", {})
    chk["allowed_new"] = chk.get("allowed_new", []) + list(binaries)
    db = task.get("db")
    if db and db["engine"] == "sqlite":
        chk["allowed_new"] = chk.get("allowed_new", []) + [db["path"] + s for s in ("",) + SQLITE_SIDE]
    links = [p.relative_to(ws).as_posix() for p in ws.rglob("*")
             if p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction())]
    if links:
        # Do not follow a link while reading a protected file or copying a test workspace.
        res = jobs_checks.grade(ws, {"files": {}, "check": {"reply_tail": chk.get("reply_tail", [])}}, reply)
        res.update(work_ok=False, work_failures=["unexpected-link:" + f for f in links])
        res["pass"] = False
        return res
    res = jobs_checks.grade(ws, {**task, "check": chk}, reply)
    work = res["work_failures"] + _file_failures(ws, task)
    if task.get("job") == "research":
        if type(research) is not ResearchSession or not research.finish(ws, task):
            work.append("source-not-observed")
    if rc:
        # A missing overlay would leave the grader's original, correct source in the build.
        for rel in chk["may_change"]:
            src = ws / rel
            if (src.is_symlink() or not src.is_file()) and f"missing:{rel}" not in work:
                work.append(f"missing:{rel}")
    absent = set(chk.get("expect_absent", [])) | {r for r in binaries for d in chk.get("dirs_absent", [])
                                                   if r.startswith(d.rstrip("/") + "/")}
    for rel, b64 in binaries.items():
        if rel in absent or rel in chk.get("may_change", []):
            continue
        import base64
        p = Path(ws) / rel
        if not p.is_file():
            work.append(f"deleted:{rel}")
        elif p.read_bytes() != base64.b64decode(b64):
            work.append(f"changed:{rel}")
    for rel, spec in se.items():
        p = Path(ws) / rel
        if p.is_file() and not _same_except(spec["base"], p.read_bytes().decode("utf-8", errors="replace"), spec):
            work.append(f"other-lines-changed:{rel}")
    for rel, spec in chk.get("only_lines", {}).items():
        p = ws / rel
        if p.is_file():
            before = spec["base"].encode().splitlines(keepends=True)
            after = p.read_bytes().splitlines(keepends=True)
            if len(before) != len(after) or any(a != b and i not in spec["lines"]
                                                for i, (a, b) in enumerate(zip(before, after), 1)):
                work.append(f"other-line-bytes-changed:{rel}")
    log = ""
    if rc and not work:
        ok, log = compile_check(ws, rc["repo"], chk["may_change"], rc.get("harness"), rc.get("run"))
        if not ok:
            work.append("harness-failed" if log.startswith("harness:") else "compile-failed")
    if db and db["engine"] == "sqlite" and not (ws / db["path"]).is_file():
        work.append("missing:" + db["path"])
    if db and (db_expect or db_tables) and not work:
        hashes, outs = db_state(task, ws, vol)
        _require_count("database queries", len(db_expect), outs)
        for e, got in zip(db_expect, outs, strict=True):
            if got != e["out"]:
                work.append(f"db:{e.get('label', e['sql'][:40])}: got {got[:60]!r} want {e['out'][:60]!r}")
        for t, h in db_tables.items():
            if hashes.get(t) != h:
                work.append(f"db-table-differs:{t}")
    if run_expect and not work:
        results = run_outputs(task, ws, [e["cmd"] for e in run_expect])
        _require_count("program checks", len(run_expect), results)
        for e, got in zip(run_expect, results, strict=True):
            if got != (e["out"], e.get("exit", 0)):
                work.append(f"run:{e['cmd'][:50]}: exit {got[1]} out {got[0][:60]!r}")
        if not work and task["name"] == "chinook-sqlite-python-api" and not _tracks_probe(task, ws):
            work.append("top-tracks:unseen-genre")
    res.update(work_failures=work, work_ok=not work, compile_log=log)
    res["pass"] = not work and res["reply_ok"]
    return res


def run_outputs(task: dict, ws: Path, cmds: list[str]) -> list[tuple[str, int]]:
    """Run grader commands in the task's shell image on a COPY of the workspace (cwd = workspace root)."""
    tmp = Path(tempfile.mkdtemp(prefix="run-", dir=WORK))
    try:
        shutil.copytree(ws, tmp / "w")
        outs = []
        for cmd in cmds:
            code, out = _verify_docker(["run", "--rm", "--network", "none", "-v", f"{_host(tmp / 'w')}:/work:ro",
                                        "-w", "/work", shell_image(task), "timeout", "60", "sh", "-c", cmd], 120)
            outs.append((out.strip(), code))
        return outs
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _tracks_probe(task: dict, ws: Path) -> bool:
    """Vary the input and expected output together on a fresh copy of the public seed."""
    rock = next(e["out"] for e in task["check"]["run_expect"]
                if e["cmd"] == "python3 top_tracks.py music.db Rock 5")
    tag = secrets.token_hex(8)
    limit = 1 + secrets.randbelow(4)
    factor = 2 + secrets.randbelow(9)
    genre = f"Today's picks {tag}"
    lines = []
    for line in rock.splitlines()[:limit]:
        units, track = line.split("\t", 1)
        lines.append(f"{int(units) * factor}\t{tag} {track}")
    # Changing every track's prefix by the same amount preserves the tie order.
    sql = (f"UPDATE Genre SET Name='Today''s picks {tag}' WHERE Name='Rock';\n"
           f"UPDATE Track SET Name='{tag} ' || Name;\n"
           f"UPDATE InvoiceLine SET Quantity=Quantity*{factor};\n")
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        probe = Path(tmp)
        seed = SEEDS / task["db"]["seed"]
        code, out = _verify_docker(
            ["run", "--rm", "-i", "--network", "none", "-v", f"{_host(seed)}:/seed.sql:ro",
             "-v", f"{_host(probe)}:/work", _image(WORK_IMAGE), "sqlite3", "-bail", "/work/music.db"],
            300, stdin=".read /seed.sql\n" + sql)
        if code or not (probe / "music.db").is_file():
            raise InvalidGrade(f"Could not prepare unseen genre: {out[-300:]}")
        shutil.copyfile(ws / "top_tracks.py", probe / "top_tracks.py")
        cmd = f"python3 top_tracks.py music.db {shlex.quote(genre)} {limit}"
        got = run_outputs(task, probe, [cmd])
        _require_count("unseen genre", 1, got)
        return got[0] == ("\n".join(lines), 0)


# --- controls and selftest ------------------------------------------------------------------------------

def _case_state(task: dict, case: dict, label: str) -> tuple[Path, str | None]:
    """Fresh start state, then the case's file edits and SQL (applied as the grader, not via the model's tool)."""
    files = _apply(task["files"], case.get("edits", []))
    ws = _write_ws(files, f"{task['name']}--{re.sub(r'[^A-Za-z0-9_-]+', '-', label)[:60]}", task.get("binary_files"))
    for rel in case.get("delete", []):                     # cleanup-style refs remove files/folders
        target = ws / rel
        shutil.rmtree(target) if target.is_dir() else target.unlink()
    vol = f"jr-ctl-{task['name']}" if needs_volume(task) else None
    prepare(ws, task, vol)
    if case.get("sql"):
        code, out = db_sql(task, ws, vol, case["sql"])
        assert code == 0 or case.get("sql_may_fail"), (label, out[-500:])
    for rel, text in case.get("write", {}).items():          # stray files a model might leave behind
        (ws / rel).write_text(text, encoding="utf-8", newline="\n")
    return ws, vol


def fill_reference(task: dict, ctl: dict) -> None:
    """Fill check.db_tables (hashes of db.hash_tables) and check.run_expect outputs from the first reference fix."""
    ws, vol = _case_state(task, ctl["refs"][0], "reference")
    try:
        if task.get("db"):
            hashes, outs = db_state({**task, "check": {**task["check"], "db_tables": {}}}, ws, vol)
            for e, got in zip(task["check"].get("db_expect", []), outs, strict=True):
                assert e["out"] is None or e["out"] == got, (e.get("label"), got[:200], e["out"])
                e["out"] = got
            missing = [t for t in task["db"]["hash_tables"] if t not in hashes]
            assert not missing, missing
            task["check"]["db_tables"] = {t: hashes[t] for t in task["db"]["hash_tables"]}
        runs = task["check"].get("run_expect", [])
        for e, (out, code) in zip(runs, run_outputs(task, ws, [e["cmd"] for e in runs]), strict=True):
            assert code == e.get("exit", 0), (e["cmd"], code, out[-300:])
            e["out"] = out
    finally:
        drop_volume(vol)


def _research_probes(ws: Path, task: dict, ctl: dict, call) -> ResearchSession:
    """Scripted tool rounds for controls and selftest. Never supply these to a learner."""
    session = ResearchSession(ws, task)
    for i, command in enumerate(ctl["probe"]):
        result = session.execute("shell_command", {"command": command},
                                 lambda _, args: call(args["command"]), round_index=i)
        session.observe(result, round_index=i + 1)
    return session


def controls(task_path: Path) -> bool:
    task, ctl = load(task_path)
    tail = "\n".join(task["check"].get("reply_tail", []))
    cases = [("start", {}, ctl.get("start_reply", tail), False)]   # question tasks: no answer yet
    cases += [(f"ref:{r['label']}", r, r.get("reply", tail), True) for r in ctl["refs"]]
    cases += [(f"miss:{m['label']}", m, m.get("reply", tail), False) for m in ctl["near_misses"]]
    ok_all = True
    for label, case, reply, want in cases:
        t0 = time.time()
        ws, vol = _case_state(task, case, label)
        try:
            research = None
            if task["job"] == "research" and not case.get("skip_reads"):
                def read(command):
                    code, out = _verify_docker(
                        ["run", "--rm", "--network", "none", "-v", f"{_host(ws)}:/work:ro", "-w", "/work",
                         shell_image(task), *shlex.split(command)], 60)
                    if code:
                        raise InvalidGrade(f"Research probe failed: {out[-300:]}")
                    return out
                research = _research_probes(ws, task, ctl, read)
            r = grade(ws, task, reply, vol, research=research)
        finally:
            drop_volume(vol)
        good = r["pass"] == want
        ok_all &= good
        why = r["work_failures"] + ([] if r["reply_ok"] else [f"reply:{r['reply_got']}"])
        print(f"{'OK ' if good else 'BAD'} {label[:58]:58s} pass={r['pass']!s:5s} {time.time() - t0:5.1f}s {why}",
              flush=True)
        if label == "start" and r["compile_log"]:
            print("    start:", r["compile_log"].splitlines()[:3], flush=True)
    print("[controls PASS]" if ok_all else "[controls FAIL]", flush=True)
    return ok_all


def selftest(task_path: Path) -> bool:
    """No model: drive the REAL Bionic shell tool like an episode would, apply the first reference fix the way a
    model could (file writes + controls' "shell" commands through the tool), then grade."""
    import juce_sandbox as JS
    sys.path.insert(0, str(JS.HERE))
    import q4_bf16_gap as G
    sys.path.insert(0, str(G.GYM))
    from runner import Runner
    import bionic_file_tools as B

    task, ctl = load(task_path)
    ref = ctl["refs"][0]
    ws = _write_ws(task["files"], f"{task['name']}--selftest", task.get("binary_files"))
    vol = f"jr-ep-{task['name']}-selftest" if needs_volume(task) else None
    prepare(ws, task, vol)
    r = make_runner(Runner, task, vol)
    run = lambda cmd, cwd, t: r.shell(ws, cwd, cmd, t)
    cwd = task["check"]["real_compile"]["repo"] if env_of(task) == "juce" else None
    ok = True

    def call(command: str, timeout_ms: int | None = None) -> str:
        t0 = time.time()
        args = {"command": command} | ({"cwd": cwd} if cwd else {}) | ({"timeoutMs": timeout_ms} if timeout_ms else {})
        out = B.shell_command(ws, args, run)
        print(f"[$ {command[:70]}  ({time.time() - t0:.1f}s{', timeoutMs=' + str(timeout_ms) if timeout_ms else ''})]\n"
              + out.strip()[-500:], flush=True)
        return out

    try:
        if env_of(task) == "juce":
            out = call("cmake --build build", 60000)
            ok &= "SHELL_TIMEOUT" not in out
        research = None
        if task["job"] == "research":
            research = _research_probes(ws, task, ctl, call)
        else:
            for cmd in ctl.get("probe", []):
                out = call(cmd)
                ok &= "SHELL_TIMEOUT" not in out and "Builtin tool error" not in out
        fixed = _apply(task["files"], ref.get("edits", []))
        for rel, text in fixed.items():
            if text != task["files"][rel]:
                (ws / rel).write_text(text, encoding="utf-8", newline="\n")   # fresh mtime, like an edit tool
        for cmd in ref.get("shell", []):
            out = call(cmd)
            ok &= "SHELL_TIMEOUT" not in out and "Builtin tool error" not in out
        if env_of(task) == "juce":
            out = call("cmake --build build", 60000)
            ok &= "error" not in out.lower() and "SHELL_TIMEOUT" not in out
            leaked = list((ws / task["check"]["real_compile"]["repo"] / "build").rglob("*"))
            print(f"[host build dir entries: {len(leaked)}]", flush=True)
            ok &= not leaked
        g = grade(ws, task, ref.get("reply", "\n".join(task["check"].get("reply_tail", []))), vol,
                  research=research)
    finally:
        drop_volume(vol)
    print(f"[grade] pass={g['pass']} work={g['work_failures']} reply_ok={g['reply_ok']}", flush=True)
    ok &= g["pass"]
    print("[selftest OK]" if ok else "[selftest FAIL]", flush=True)
    return ok


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    cmd, arg = sys.argv[1], sys.argv[2]
    if cmd == "image":
        image(arg)
    elif cmd == "base":
        build_base(load(arg)[0])
    elif cmd == "controls":
        sys.exit(0 if controls(Path(arg)) else 1)
    elif cmd == "selftest":
        sys.exit(0 if selftest(Path(arg)) else 1)
    else:
        sys.exit(__doc__)
