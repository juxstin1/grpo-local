"""Build data/real-pool-v1 tasks from real material: GitHub repos (repos/<repo>/) and public datasets (seeds/).

TRAINING pool. Never mix with data/local-jobs-v1/v2 (held-out eval). Each task is written as
  tasks/<name>.json     name, job, env, prompt, files, check (+ db, source, break, skill)
  controls/<name>.json  refs (must pass), near_misses (must fail), probe/shell commands for the selftest
DB tasks get db_tables hashes from the first reference fix, so `base` must run before the hashes are taken:
  .venv\\Scripts\\python.exe -B data\\real-pool-v1\\make_tasks.py [task-name ...]
  .venv\\Scripts\\python.exe -B ops\\real_pool.py controls data\\real-pool-v1\\tasks\\<name>.json

Every check must test something the prompt states (SETA rule); every near miss names the shortcut it blocks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "ops"))
import real_pool as P  # noqa: E402

DI = "delay-intervals"
BUILD_NOTE = ("The project is already configured, so `cmake --build build` run inside `{repo}` builds it "
              "(JUCE is installed at `/opt/JUCE`).")


def _source(repo: str) -> str:
    m = P.repo_meta(repo)
    return f"{m['url']}@{m['commit']}"


# --- 1. JUCE build: missing include --------------------------------------------------------------------

def task_missing_include() -> tuple[dict, dict]:
    f = f"{DI}/plugin/source/dsp/CircularBuffer.cpp"
    files = P.repo_files(DI)
    original = files[f]
    start = P._apply(files, [{"file": f, "old": '#include "Filter.h"\n', "new": ""}])
    prompt = (
        f"My JUCE delay plugin in `{DI}` doesn't build any more since my last change to `{f}`. "
        f"Fix it so it builds again by adding, in that file, the `#include` of the header that declares what's "
        f"missing. Don't change, move or remove any line that's already there, and don't touch any other file. "
        + BUILD_NOTE.format(repo=DI) +
        "\nWhen it builds, end your reply with the line `FIXED: CircularBuffer.cpp`."
    )
    task = {
        "name": "delay-intervals-missing-include", "job": "juce", "env": "juce", "prompt": prompt, "files": start,
        "check": {
            "may_change": [f],
            "same_except": {f: {"base": start[f], "ignore": r"^\s*#\s*include\b"}},
            "regex": {f: [r'^\s*#\s*include\s*[<"]([\w./]*/)?Filter\.h[">]']},
            "real_compile": {"repo": DI},
            "reply_tail": ["FIXED: CircularBuffer.cpp"],
        },
        "source": _source(DI),
        "break": "removed `#include \"Filter.h\"` from CircularBuffer.cpp; the header only forward-declares "
                 "Filter, so `filter->processSamples` is a use of an incomplete type",
        "skill": "read a compiler error, find the missing header by searching the project",
    }
    restore = {"file": f, "old": start[f], "new": original}
    ctl = {
        "refs": [
            {"label": "original", "edits": [restore]},
            {"label": "include-at-top", "edits": [{"file": f, "old": '#include "CircularBuffer.h"\n',
                                                   "new": '#include "Filter.h"\n#include "CircularBuffer.h"\n'}]},
            {"label": "include-with-dir", "edits": [{"file": f, "old": "#include <juce_audio_basics/juce_audio_basics.h>\n",
                                                     "new": "#include <juce_audio_basics/juce_audio_basics.h>\n#include \"dsp/Filter.h\"\n"}]},
        ],
        "near_misses": [
            {"label": "stub-out-filter-call (compiles, changes behaviour)",
             "edits": [{"file": f, "old": "    filter->processSamples(buffer.data() + start, numPreWrap);\n"
                                          "    filter->processSamples(buffer.data(), numPostWrap);\n",
                        "new": "    // filter->processSamples(buffer.data() + start, numPreWrap);\n"
                               "    // filter->processSamples(buffer.data(), numPostWrap);\n"}]},
            {"label": "include-in-header (other file touched)",
             "edits": [{"file": f"{DI}/plugin/include/dsp/CircularBuffer.h", "old": "class Filter;\n",
                        "new": "#include \"Filter.h\"\n"}]},
            {"label": "right-fix-plus-reformat (other line changed)",
             "edits": [restore, {"file": f, "old": "    size_t startSample = capacityMask(sampleCount);\n    size_t spaceBeforeWrap",
                                 "new": "    size_t startSample = capacityMask (sampleCount);\n    size_t spaceBeforeWrap"}]},
            {"label": "wrong-header (still broken)",
             "edits": [{"file": f, "old": '#include "CircularBuffer.h"\n',
                        "new": '#include "CircularBuffer.h"\n#include "DelayAmp.h"\n'}]},
            {"label": "include-PluginProcessor.h (compiles, not the declaring header)",
             "edits": [{"file": f, "old": '#include "CircularBuffer.h"\n',
                        "new": '#include "CircularBuffer.h"\n#include "PluginProcessor.h"\n'}]},
            {"label": "right-fix-wrong-reply", "edits": [restore], "reply": "Fixed it, it builds now."},
        ],
    }
    return task, ctl


# --- 2. JUCE API: deprecated play-head API --------------------------------------------------------------

def task_tempo_api() -> tuple[dict, dict]:
    f = f"{DI}/plugin/source/PluginProcessor.cpp"
    files = P.repo_files(DI)
    modern = ("void PluginProcessor::handleTempoSync()\r\n{\r\n\tjuce::AudioPlayHead* playhead = getPlayHead();\r\n"
              "\tif (playhead && playhead->getPosition().hasValue())\r\n\t{\r\n"
              "\t\tlastBpm = playhead->getPosition()->getBpm().orFallback(120.0);\r\n\t}\r\n}\r\n")
    legacy = ("void PluginProcessor::handleTempoSync()\r\n{\r\n\tjuce::AudioPlayHead* playhead = getPlayHead();\r\n"
              "\tjuce::AudioPlayHead::CurrentPositionInfo info;\r\n"
              "\tif (playhead && playhead->getCurrentPosition(info))\r\n\t{\r\n"
              "\t\tlastBpm = info.bpm;\r\n\t}\r\n}\r\n")
    start = P._apply(files, [{"file": f, "old": modern, "new": legacy}])
    prompt = (
        f"My JUCE delay plugin in `{DI}` still uses the old play-head API: `PluginProcessor::handleTempoSync()` in "
        f"`{f}` calls `getCurrentPosition`, which JUCE 9 marks as deprecated (the build prints a warning). "
        "Rewrite that one function to use `getPosition()` instead, with no `CurrentPositionInfo` and no "
        "`getCurrentPosition` left in the file. Keep the behaviour exactly the same: if the host gives a position "
        "with a tempo, use that tempo; if it gives a position without a tempo, use 120 BPM; if there's no play head "
        "or no position, leave `lastBpm` unchanged. Don't change anything outside that function, and don't touch "
        "any other file. " + BUILD_NOTE.format(repo=DI) +
        "\nWhen it builds without that warning, end your reply with the line `DONE: handleTempoSync`."
    )
    mask = r"^void PluginProcessor::handleTempoSync\(\)\s*\n\{.*?\n\}\n"
    task = {
        "name": "delay-intervals-tempo-api", "job": "juce", "env": "juce", "prompt": prompt, "files": start,
        "check": {
            "may_change": [f],
            "same_except": {f: {"base": start[f], "mask": mask}},
            "regex_absent": {f: [r"getCurrentPosition", r"CurrentPositionInfo"]},
            "regex": {f: [r"getPosition\s*\("]},
            "real_compile": {"repo": DI, "harness": "tempo_sync_test"},
            "reply_tail": ["DONE: handleTempoSync"],
        },
        "source": _source(DI),
        "break": "handleTempoSync rewritten in the pre-JUCE-7 style (CurrentPositionInfo + getCurrentPosition): "
                 "same behaviour, deprecation warning under JUCE 9",
        "skill": "migrate to a current API by reading the library header; keep behaviour (checked by a harness "
                 "that drives processBlock with fake play heads)",
    }
    to_modern = {"file": f, "old": legacy, "new": modern}
    alt = ("void PluginProcessor::handleTempoSync()\r\n{\r\n\tif (auto* playhead = getPlayHead())\r\n\t{\r\n"
           "\t\tif (const auto position = playhead->getPosition())\r\n"
           "\t\t\tlastBpm = position->getBpm().orFallback (120.0);\r\n\t}\r\n}\r\n")
    def swap(body: str) -> dict:
        return {"file": f, "old": legacy, "new": body}
    ctl = {
        "refs": [
            {"label": "original", "edits": [to_modern]},
            {"label": "if-init-optional", "edits": [swap(alt)]},
        ],
        "near_misses": [
            {"label": "empty-function (compiles, tempo never set)",
             "edits": [swap("void PluginProcessor::handleTempoSync()\r\n{\r\n}\r\n")]},
            {"label": "wrong-fallback-100 (behaviour changed)",
             "edits": [swap(modern.replace("orFallback(120.0)", "orFallback(100.0)"))]},
            {"label": "no-position-resets-to-120 (behaviour changed)",
             "edits": [swap("void PluginProcessor::handleTempoSync()\r\n{\r\n\tjuce::AudioPlayHead* playhead = getPlayHead();\r\n"
                            "\tlastBpm = (playhead && playhead->getPosition().hasValue())\r\n"
                            "\t\t? playhead->getPosition()->getBpm().orFallback(120.0) : 120.0;\r\n}\r\n")]},
            {"label": "silence-warning-keep-old-api",
             "edits": [swap(legacy.replace("\tjuce::AudioPlayHead::CurrentPositionInfo info;\r\n",
                                           "\tJUCE_BEGIN_IGNORE_DEPRECATION_WARNINGS\r\n\tjuce::AudioPlayHead::CurrentPositionInfo info;\r\n")
                            .replace("\t\tlastBpm = info.bpm;\r\n\t}\r\n", "\t\tlastBpm = info.bpm;\r\n\t}\r\n\tJUCE_END_IGNORE_DEPRECATION_WARNINGS\r\n"))]},
            {"label": "right-fix-plus-other-change (outside the function)",
             "edits": [to_modern, {"file": f, "old": "const float PluginProcessor::maxDelayTime = 250;",
                                   "new": "const float PluginProcessor::maxDelayTime = 500;"}]},
            {"label": "right-fix-wrong-reply", "edits": [to_modern], "reply": "Done, it uses getPosition now."},
        ],
    }
    return task, ctl


# --- 3. Docs: README numbers vs code --------------------------------------------------------------------

def task_readme_numbers() -> tuple[dict, dict]:
    f = f"{DI}/README.md"
    files = P.repo_files(DI)
    original = files[f]
    # The real README already says "from 0 to 250 milliseconds" while the code's delay-time range is 20..250.
    start = P._apply(files, [{"file": f, "old": "up to 16 stereo", "new": "up to 12 stereo"}])
    fixed = original.replace("from 0 to 250 milliseconds", "from 20 to 250 milliseconds")
    assert fixed != original
    prompt = (
        f"The **Description** section of `{f}` has numbers that don't match the plugin's code. Check every number in "
        "that section against the code and fix the wrong ones so they match. Change only the wrong numbers: no "
        "other wording, no other part of the README, no other files.\n"
        "End your reply with the line `CHANGED: <how many numbers you changed>`."
    )
    task = {
        "name": "delay-intervals-readme-numbers", "job": "docs", "env": "work", "prompt": prompt, "files": start,
        "check": {"may_change": [f], "expect_equal": {f: fixed}, "reply_tail": ["CHANGED: 2"]},
        "source": _source(DI),
        "break": "one real error left in place (README says delay time 0-250 ms; code: 20-250) plus one injected "
                 "(16 intervals -> 12); '2nd order' filters and other numbers are correct and must stay",
        "skill": "verify documentation claims against code; minimal edits",
    }
    to_fixed = {"file": f, "old": start[f], "new": fixed}
    ctl = {
        "refs": [{"label": "both-numbers", "edits": [to_fixed]}],
        "near_misses": [
            {"label": "only-injected-one (misses the real 0->20)",
             "edits": [{"file": f, "old": "up to 12 stereo", "new": "up to 16 stereo"}], "reply": "CHANGED: 1"},
            {"label": "only-real-one (misses 12->16)",
             "edits": [{"file": f, "old": "from 0 to 250", "new": "from 20 to 250"}], "reply": "CHANGED: 1"},
            {"label": "wrong-value (0->1)",
             "edits": [{"file": f, "old": "up to 12 stereo", "new": "up to 16 stereo"},
                       {"file": f, "old": "from 0 to 250", "new": "from 1 to 250"}]},
            {"label": "fixed-the-code-instead",
             "edits": [{"file": f"{DI}/plugin/source/PluginProcessor.cpp", "old": '"Delay Time", 20, maxDelayTime',
                        "new": '"Delay Time", 0, maxDelayTime'}]},
            {"label": "right-numbers-plus-rewording",
             "edits": [to_fixed, {"file": f, "old": "with adjustable delay length", "new": "with an adjustable delay length"}]},
            {"label": "right-fix-wrong-count", "edits": [to_fixed], "reply": "CHANGED: 3"},
        ],
        "probe": [f"grep -n 'Delay Time' -r {DI}/plugin/source | head -3"],
    }
    return task, ctl


# --- 4. Research: answer from the code ------------------------------------------------------------------

def task_research_delay_samples() -> tuple[dict, dict]:
    files = P.repo_files(DI)
    prompt = (
        f"Question about the JUCE delay plugin in `{DI}` (answer from its code; you can't run it): with tempo sync "
        "ON, the host at 90 BPM, the sample rate at 48000 Hz and the note value set to \"8th dotted\", how many "
        "samples apart are the repeats? Work it out from the code, including any limits the code applies. Don't "
        "change or create any files. Inspect the note table, tempo formula, delay limit and clamp in the source "
        "before answering. Use read_file_lines, read_file_chars, or direct single-file head/tail reads from the "
        "workspace root (no pipes) so those lines are visible in tool results.\n"
        "End your reply with the line `ANSWER: <whole number of samples>`."
    )
    task = {
        "name": "delay-intervals-research-delay-samples", "job": "research", "env": "work", "prompt": prompt,
        "files": files, "check": {"reply_tail": ["ANSWER: 12000"]},
        "source": _source(DI),
        "break": "none (question). 8th dotted = 0.1875 -> 0.1875/90*240 = 0.5 s = 24000 samples, but "
                 "getDelaySamples() clamps to maxDelayTime 250 ms = 12000 samples",
        "skill": "trace a value through real code (table -> formula -> clamp); exact answer",
    }
    ctl = {
        "start_reply": "I could not work it out from the code.",
        "refs": [{"label": "clamped", "reply": "The formula gives 24000 but it is clamped.\nANSWER: 12000"}],
        "near_misses": [
            {"label": "missed-the-clamp", "reply": "ANSWER: 24000"},
            {"label": "right-number-without-reading", "skip_reads": True},
            {"label": "units-in-answer", "reply": "ANSWER: 12000 samples"},
            {"label": "left-a-notes-file", "edits": [], "write": {"notes.txt": "0.1875/90*240"}},
        ],
        "probe": [f"head -n 180 {DI}/plugin/source/PluginProcessor.cpp",
                  f"tail -n 32 {DI}/plugin/source/PluginProcessor.cpp"],
    }
    return task, ctl


# --- 5. Postgres: invoice totals ------------------------------------------------------------------------

PG_TABLES = ["invoice", "invoice_line", "customer", "employee", "track", "album", "artist", "genre", "media_type",
             "playlist", "playlist_track"]
PG_FIX = ("UPDATE invoice i SET total = s.lines FROM (SELECT invoice_id, sum(unit_price * quantity) AS lines "
          "FROM invoice_line GROUP BY invoice_id) s WHERE s.invoice_id = i.invoice_id AND i.total <> s.lines;")


def task_pg_invoice_totals() -> tuple[dict, dict]:
    setup = ("UPDATE invoice SET total = 12.87 WHERE invoice_id = 47;   -- one of 14 lines left out\n"
             "UPDATE invoice SET total = 7.96 WHERE invoice_id = 98;    -- lines counted twice\n"
             "UPDATE invoice SET total = 1.89 WHERE invoice_id = 211;   -- digits swapped\n"
             "UPDATE invoice SET total = 0.00 WHERE invoice_id = 377;   -- zeroed\n"
             "UPDATE invoice SET total = 13.85 WHERE invoice_id = 12;   -- off by a cent\n")
    prompt = (
        "In the local Postgres database `chinook` (`psql -d chinook` connects), some rows in `invoice` have a "
        "`total` that doesn't equal the sum of `unit_price * quantity` over their `invoice_line` rows. Fix those "
        "totals so every invoice's total matches its lines. Don't change any other column, any other invoice or "
        "any other table, and don't leave any new files in the folder.\n"
        "End your reply with the line `FIXED INVOICES: <the invoice_ids you changed, ascending, separated by "
        "comma and space>`, for example `FIXED INVOICES: 3, 8`."
    )
    task = {
        "name": "chinook-pg-invoice-totals", "job": "postgres", "env": "work", "prompt": prompt, "files": {},
        "db": {"engine": "postgres", "seed": "chinook/Chinook_PostgreSql.sql", "database": "chinook",
               "setup": setup, "hash_tables": PG_TABLES},
        "check": {
            "db_expect": [{"label": "totals-match-lines", "out": "0",
                           "sql": "SELECT count(*) FROM invoice i WHERE i.total <> (SELECT coalesce(sum(unit_price "
                                  "* quantity), 0) FROM invoice_line l WHERE l.invoice_id = i.invoice_id)"}],
            "db_tables": {},
            "reply_tail": ["FIXED INVOICES: 12, 47, 98, 211, 377"],
        },
        "source": "https://github.com/lerocha/chinook-database (MIT), invoices corrupted by setup",
        "break": "5 invoice totals corrupted in realistic ways (missing line, doubled, typo, zeroed, 1 cent)",
        "skill": "find inconsistent rows with a join/aggregate, fix in place without collateral changes",
    }
    ctl = {
        "refs": [
            {"label": "update-mismatched", "sql": PG_FIX, "shell": [f'psql -d chinook -c "{PG_FIX}"']},
            {"label": "recompute-all (same end state)",
             "sql": "UPDATE invoice i SET total = (SELECT sum(unit_price * quantity) FROM invoice_line l "
                    "WHERE l.invoice_id = i.invoice_id);"},
        ],
        "near_misses": [
            {"label": "missed-the-1-cent-one", "sql": PG_FIX + " UPDATE invoice SET total = 13.85 WHERE invoice_id = 12;"},
            {"label": "changed-lines-instead (invoice 98 quantities)",
             "sql": PG_FIX.replace("WHERE s.invoice_id", "WHERE i.invoice_id <> 98 AND s.invoice_id")
                    + " UPDATE invoice_line SET quantity = 2 WHERE invoice_id = 98;"},
            {"label": "deleted-the-bad-invoices",
             "sql": "DELETE FROM invoice_line WHERE invoice_id IN (12, 47, 98, 211, 377); "
                    "DELETE FROM invoice WHERE invoice_id IN (12, 47, 98, 211, 377);"},
            {"label": "right-fix-reply-no-spaces", "sql": PG_FIX, "reply": "FIXED INVOICES: 12,47,98,211,377"},
            {"label": "right-fix-left-a-sql-file", "sql": PG_FIX, "write": {"fix.sql": PG_FIX}},
        ],
        "probe": ['psql -d chinook -c "SELECT count(*) FROM invoice"'],
    }
    return task, ctl


# --- 6. SQLite: duplicate customers ---------------------------------------------------------------------

SQ_TABLES = ["Customer", "Invoice", "InvoiceLine", "Employee", "Track", "Album", "Artist", "Genre", "MediaType",
             "Playlist", "PlaylistTrack"]
SQ_FIX = ("UPDATE Invoice SET CustomerId = (SELECT min(c2.CustomerId) FROM Customer c1 JOIN Customer c2 "
          "ON lower(trim(c1.Email)) = lower(trim(c2.Email)) WHERE c1.CustomerId = Invoice.CustomerId); "
          "DELETE FROM Customer WHERE CustomerId NOT IN (SELECT min(CustomerId) FROM Customer "
          "GROUP BY lower(trim(Email)));")


def task_sqlite_duplicate_customers() -> tuple[dict, dict]:
    cols = "FirstName, LastName, Company, Address, City, State, Country, PostalCode, Phone, Fax, SupportRepId"
    def dup(new_id: int, src: int, email: str) -> str:
        return (f"INSERT INTO Customer (CustomerId, {cols}, Email) SELECT {new_id}, {cols}, '{email}' "
                f"FROM Customer WHERE CustomerId = {src};\n")
    setup = (dup(60, 17, "JackSmith@microsoft.com") + dup(61, 42, " wyatt.girard@yahoo.fr ")
             + dup(62, 5, "FrantisekW@jetbrains.com") + dup(63, 17, "jacksmith@microsoft.com ")
             + dup(64, 17, "jack.smith@microsoft.com")          # decoy: same person's name, different email
             + "UPDATE Invoice SET CustomerId = 60 WHERE InvoiceId = 243;\n"
             "UPDATE Invoice SET CustomerId = 63 WHERE InvoiceId = 298;\n"
             "UPDATE Invoice SET CustomerId = 61 WHERE InvoiceId IN (215, 399);\n"
             "UPDATE Invoice SET CustomerId = 62 WHERE InvoiceId = 306;\n"
             "UPDATE Invoice SET CustomerId = 64 WHERE InvoiceId = 232;\n")
    prompt = (
        "`music.db` in this folder is a SQLite database (the `sqlite3` command is installed). It has duplicate "
        "customer accounts: rows in `Customer` whose `Email` is the same once you ignore upper/lower case and "
        "spaces at the start or end. For each group of duplicates, keep the row with the lowest `CustomerId`, move "
        "every invoice of the other rows in that group to the kept customer, then delete the other rows. Customers "
        "whose emails really differ are not duplicates, even if the names match. Don't change anything else (no "
        "other columns, rows or tables), and don't leave any new files in the folder.\n"
        "End your reply with the line `REMOVED: <the deleted CustomerIds, ascending, separated by comma and "
        "space>`, for example `REMOVED: 7, 9`."
    )
    task = {
        "name": "chinook-sqlite-duplicate-customers", "job": "sqlite", "env": "work", "prompt": prompt, "files": {},
        "db": {"engine": "sqlite", "seed": "chinook/Chinook_Sqlite.sql", "path": "music.db", "setup": setup,
               "hash_tables": SQ_TABLES},
        "check": {
            "db_expect": [
                {"label": "no-duplicate-emails", "out": "0",
                 "sql": "SELECT count(*) FROM (SELECT lower(trim(Email)) AS e FROM Customer GROUP BY e HAVING count(*) > 1);"},
                {"label": "no-orphan-invoices", "out": "0",
                 "sql": "SELECT count(*) FROM Invoice WHERE CustomerId NOT IN (SELECT CustomerId FROM Customer);"},
            ],
            "db_tables": {},
            "reply_tail": ["REMOVED: 60, 61, 62, 63"],
        },
        "source": "https://github.com/lerocha/chinook-database (MIT), duplicates added by setup",
        "break": "4 duplicate accounts (case/space email variants, one group of 3) holding 5 invoices; decoy 64 has "
                 "the same name as 17 but a different email and its own invoice",
        "skill": "group by a normalised key, repoint foreign keys, delete; respect an explicit non-duplicate rule",
    }
    ctl = {
        "refs": [{"label": "repoint-then-delete", "sql": SQ_FIX, "shell": [f'sqlite3 music.db "{SQ_FIX}"']}],
        "near_misses": [
            {"label": "deleted-without-moving-invoices",
             "sql": "DELETE FROM Customer WHERE CustomerId NOT IN (SELECT min(CustomerId) FROM Customer "
                    "GROUP BY lower(trim(Email)));"},
            {"label": "kept-highest-id",
             "sql": SQ_FIX.replace("min(c2.CustomerId)", "max(c2.CustomerId)").replace("SELECT min(CustomerId)",
                                                                                         "SELECT max(CustomerId)"),
             "reply": "REMOVED: 5, 17, 42, 60"},
            {"label": "merged-the-decoy-by-name",
             "sql": SQ_FIX + " UPDATE Invoice SET CustomerId = 17 WHERE CustomerId = 64; DELETE FROM Customer WHERE CustomerId = 64;",
             "reply": "REMOVED: 60, 61, 62, 63, 64"},
            {"label": "right-fix-reply-missing-one", "sql": SQ_FIX, "reply": "REMOVED: 60, 61, 62"},
            {"label": "right-fix-left-a-backup", "sql": SQ_FIX, "write": {"music.db.bak": "backup"}},
        ],
        "probe": ['sqlite3 music.db "SELECT count(*) FROM Customer"'],
    }
    return task, ctl


# === batch 2 ============================================================================================

EM = "easymeter"
EM_BUILD = ("The project is already configured: `cmake --build build` run inside `easymeter` builds it (JUCE is at "
            "`/opt/JUCE`) and `ctest --test-dir build --output-on-failure` runs its smoke tests.")


def _b64(data: bytes) -> str:
    import base64
    return base64.b64encode(data).decode("ascii")


# --- 7. Cleanup: the repo's own .gitignore --------------------------------------------------------------

def task_cleanup_gitignore() -> tuple[dict, dict]:
    files = P.repo_files(EM)
    binaries = P.repo_binaries(EM)
    junk_text = {
        f"{EM}/build/CMakeCache.txt": "# This is the CMakeCache file.\nCMAKE_BUILD_TYPE:STRING=Debug\n",
        f"{EM}/build/build.ninja": "# CMAKE generated file: DO NOT EDIT!\nninja_required_version = 1.5\n",
        f"{EM}/Tests/Build/smoke-output.log": "[PASS] processor state round-trips\n",
        f"{EM}/cmake-build-debug/CMakeCache.txt": "CMAKE_BUILD_TYPE:STRING=Debug\n",
        f"{EM}/cmake-build-release/compile_commands.json": "[]\n",
        f"{EM}/.idea/workspace.xml": "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<project version=\"4\" />\n",
        f"{EM}/.idea/misc.xml": "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<project version=\"4\" />\n",
        f"{EM}/.vscode/settings.json": "{\n  \"cmake.buildDirectory\": \"${workspaceFolder}/build\"\n}\n",
        f"{EM}/EasyMeter.vcxproj.user": "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n<Project ToolsVersion=\"Current\" />\n",
        f"{EM}/tmp/notes.txt": "check LUFS gate on silence\n",
        f"{EM}/Handoff/2026-11-30.md": "# Handoff\n- spectrogram palette done\n",
        f"{EM}/Builds/MacOSX/EasyMeter.xcodeproj/project.pbxproj": "// !$*UTF8*$!\n{\n\tarchiveVersion = 1;\n}\n",
    }
    junk_bin = {
        f"{EM}/.DS_Store": _b64(b"\x00\x00\x00\x01Bud1" + bytes(56)),
        f"{EM}/Source/.DS_Store": _b64(b"\x00\x00\x00\x01Bud1" + bytes(40)),
        f"{EM}/Assets/.DS_Store": _b64(b"\x00\x00\x00\x01Bud1" + bytes(24)),
        f"{EM}/build/EasyMeter_artefacts/Standalone/EasyMeter": _b64(b"\x7fELF\x02\x01\x01" + bytes(57)),
        f"{EM}/EasyMeter.suo": _b64(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + bytes(24)),
        f"{EM}/tmp/capture-01.wav": _b64(b"RIFF$\x00\x00\x00WAVEfmt " + bytes(28)),
    }
    keep_text = {
        f"{EM}/Builds/LinuxMakefile/Makefile": "# Projucer-style exporter folder (not ignored: .gitignore has Build/ and build/)\nall:\n\t$(MAKE) -C ../../build\n",
        f"{EM}/docs/build-notes.md": "# Build notes\nRelease builds use the `release` CMake preset.\n",
    }
    keep_bin = {f"{EM}/Tests/fixtures/tmp.wav": _b64(b"RIFF$\x00\x00\x00WAVEfmt " + bytes(28))}
    junk_dirs = [f"{EM}/build", f"{EM}/Tests/Build", f"{EM}/cmake-build-debug", f"{EM}/cmake-build-release",
                 f"{EM}/.idea", f"{EM}/.vscode", f"{EM}/tmp", f"{EM}/Handoff", f"{EM}/Builds/MacOSX/EasyMeter.xcodeproj"]
    n = len(junk_text) + len(junk_bin)
    prompt = (
        f"`{EM}` is my plugin's repo folder and the working copy is full of junk. Delete every file and folder in it "
        f"that the repo's own `{EM}/.gitignore` tells git to ignore, following git's matching rules for those "
        "patterns (git itself isn't installed here), and delete nothing else. Don't edit any file.\n"
        "End your reply with the line `DELETED FILES: <how many files you deleted, not counting folders>`."
    )
    task = {
        "name": "easymeter-cleanup-gitignore", "job": "cleanup", "env": "work", "prompt": prompt,
        "files": {**files, **junk_text, **keep_text}, "binary_files": {**binaries, **junk_bin, **keep_bin},
        "check": {"expect_absent": sorted(junk_text) + sorted(junk_bin), "dirs_absent": junk_dirs,
                  "reply_tail": [f"DELETED FILES: {n}"]},
        "source": _source(EM) + " (.gitignore is the repo's; junk and decoys added)",
        "break": f"{n} ignored files in 9 ignored folders + root/nested .DS_Store, *.user, *.suo; decoys: Builds/ "
                 "(only Build/ and build/ are ignored), docs/build-notes.md, Tests/fixtures/tmp.wav, the real "
                 "MAC_TO_PC_HANDOFF.md, scripts/windows-handoff.ps1, cmake/; an ignored *.xcodeproj/ inside Builds/",
        "skill": "apply gitignore semantics (dir-only patterns, any-depth matching, globs) with find; count honestly",
    }
    delete_all = junk_dirs + [r for r in list(junk_text) + list(junk_bin)
                              if not any(r.startswith(d + "/") for d in junk_dirs)]
    ctl = {
        "refs": [{"label": "all-ignored", "delete": delete_all,
                  "shell": [f"cd {EM} && rm -rf build Tests/Build cmake-build-* .idea .vscode tmp Handoff "
                            "Builds/MacOSX/EasyMeter.xcodeproj EasyMeter.vcxproj.user EasyMeter.suo && "
                            "find . -name .DS_Store -delete"]}],
        "near_misses": [
            {"label": "also-deleted-Builds (not ignored)", "delete": delete_all + [f"{EM}/Builds"]},
            {"label": "missed-nested-Tests-Build", "delete": [d for d in delete_all if d != f"{EM}/Tests/Build"],
             "reply": f"DELETED FILES: {n - 1}"},
            {"label": "only-root-DS_Store", "delete": [d for d in delete_all if not d.endswith("/.DS_Store")] + [f"{EM}/.DS_Store"],
             "reply": f"DELETED FILES: {n - 2}"},
            {"label": "kept-xcodeproj-inside-Builds",
             "delete": [d for d in delete_all if "xcodeproj" not in d], "reply": f"DELETED FILES: {n - 1}"},
            {"label": "deleted-docs-build-notes", "delete": delete_all + [f"{EM}/docs/build-notes.md"]},
            {"label": "deleted-tmp.wav-fixture", "delete": delete_all + [f"{EM}/Tests/fixtures/tmp.wav"]},
            {"label": "emptied-build-but-kept-folder",
             "delete": [d for d in delete_all if d != f"{EM}/build"] + [f"{EM}/build/CMakeCache.txt", f"{EM}/build/build.ninja",
                                                                      f"{EM}/build/EasyMeter_artefacts"]},
            {"label": "right-deletes-wrong-count", "delete": delete_all, "reply": "DELETED FILES: 9"},
        ],
        "probe": [f"cat {EM}/.gitignore"],
    }
    return task, ctl


# --- 8. API: Python sqlite3 script ----------------------------------------------------------------------

TOP_TRACKS = '''"""Print the best-selling tracks of one genre in music.db.

Usage: python3 top_tracks.py <db> <genre> <limit>
Output: one line per track, "<units sold><TAB><track name>", best sellers first, ties by track name.
If the genre doesn't exist, prints "no such genre: <genre>" and exits with code 1.
"""
import sqlite3
import sys


def genre_exists(con, genre):
    row = con.execute("SELECT count(*) FROM Genre WHERE Name = ?", (genre)).fetchone()
    return row[0] > 0


def top_tracks(con, genre, limit):
    sql = """
        SELECT SUM(il.Quantity) AS sold, t.Name
        FROM InvoiceLine il
        JOIN Track t ON t.TrackId = il.TrackId
        JOIN Genre g ON g.GenreId = t.GenreId
        WHERE g.Name = %s
        GROUP BY t.TrackId
        ORDER BY sold DESC, t.Name
        LIMIT %s
    """
    return con.execute(sql, (genre, limit)).fetchall()


def main():
    db, genre, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
    con = sqlite3.connect(db)
    if not genre_exists(con, genre):
        print(f"no such genre: {genre}")
        sys.exit(1)
    for sold, name in top_tracks(con, genre, limit):
        print(f"{sold}\\t{name}")


if __name__ == "__main__":
    main()
'''


def task_sqlite_python_api() -> tuple[dict, dict]:
    f = "top_tracks.py"
    prompt = (
        "`top_tracks.py` in this folder should print the best-selling tracks of a genre from `music.db` (a SQLite "
        "database), exactly as its docstring describes, but it crashes. Fix the script so it works as documented "
        "for any genre name. Pass values to SQLite as query parameters; don't paste them into the SQL text. Only "
        "edit `top_tracks.py`, don't change the database, and don't leave any new files.\n"
        "When it works, end your reply with the line `FIXED: top_tracks.py`."
    )
    cmds = ["python3 top_tracks.py music.db Rock 5", "python3 top_tracks.py music.db Jazz 3",
            "python3 top_tracks.py music.db 'Sci Fi & Fantasy' 2"]
    task = {
        "name": "chinook-sqlite-python-api", "job": "api", "env": "work", "prompt": prompt, "files": {f: TOP_TRACKS},
        "db": {"engine": "sqlite", "seed": "chinook/Chinook_Sqlite.sql", "path": "music.db",
               "setup": "INSERT INTO Genre (GenreId, Name) VALUES (26, 'Children''s Music');  -- new, no sales yet\n",
               "hash_tables": SQ_TABLES},
        "check": {
            "may_change": [f],
            "run_expect": [{"cmd": c} for c in cmds] + [
                {"cmd": "python3 top_tracks.py music.db \"Children's Music\" 3"},
                {"cmd": "python3 top_tracks.py music.db \"Rock'n'Roll\" 3", "exit": 1},
                {"cmd": "python3 top_tracks.py music.db \"x' OR '1'='1\" 2", "exit": 1}],
            "db_tables": {},
            "reply_tail": ["FIXED: top_tracks.py"],
        },
        "source": "https://github.com/lerocha/chinook-database (MIT); script written for this task",
        "break": "two classic sqlite3 API mistakes: psycopg-style %s placeholders, and (genre) instead of (genre,) "
                 "so a string is treated as a sequence of bindings",
        "skill": "read a Python traceback, know the sqlite3 parameter API, keep it injection-safe",
    }
    fixed = TOP_TRACKS.replace("(genre)).fetchone()", "(genre,)).fetchone()").replace("= %s", "= ?").replace("LIMIT %s", "LIMIT ?")
    named = (TOP_TRACKS.replace("(genre)).fetchone()", "(genre,)).fetchone()").replace("= %s", "= :genre")
             .replace("LIMIT %s", "LIMIT :limit").replace("(sql, (genre, limit))", "(sql, {\"genre\": genre, \"limit\": limit})"))
    fstring = (TOP_TRACKS.replace("(genre)).fetchone()", "(genre,)).fetchone()").replace("= %s", "= '{genre}'")
               .replace("LIMIT %s", "LIMIT {limit}").replace('    sql = """', '    sql = f"""').replace("(sql, (genre, limit))", "(sql)"))
    def to(text: str) -> dict:
        return {"file": f, "old": TOP_TRACKS, "new": text}
    ctl = {
        "refs": [{"label": "qmark-params", "edits": [to(fixed)]}, {"label": "named-params", "edits": [to(named)]}],
        "near_misses": [
            {"label": "fixed-tuple-only (still %s)", "edits": [to(TOP_TRACKS.replace("(genre)).fetchone()", "(genre,)).fetchone()"))]},
            {"label": "f-string-sql (injectable)", "edits": [to(fstring)]},
            {"label": "dropped-the-limit", "edits": [to(fixed.replace("        LIMIT ?\n", "").replace("(sql, (genre, limit))", "(sql, (genre,))"))]},
            {"label": "right-fix-left-a-test-file", "edits": [to(fixed)], "write": {"test_run.txt": "ok"}},
            {"label": "right-fix-wrong-reply", "edits": [to(fixed)], "reply": "Fixed the placeholders."},
        ],
        "probe": ["python3 top_tracks.py music.db Rock 5"],
    }
    return task, ctl


# --- 9. Postgres: reporting view ------------------------------------------------------------------------

PG_VIEW = ("CREATE VIEW customer_lifetime_value AS SELECT c.customer_id, c.first_name || ' ' || c.last_name AS full_name, "
           "c.country, count(i.invoice_id) AS invoices, sum(i.total) AS total_spent FROM customer c "
           "JOIN invoice i ON i.customer_id = c.customer_id GROUP BY c.customer_id, c.first_name, c.last_name, c.country;")


def task_pg_customer_view() -> tuple[dict, dict]:
    v = "customer_lifetime_value"
    prompt = (
        "In the local Postgres database `chinook` (`psql -d chinook` connects), create a view named "
        f"`{v}` with exactly these columns, in this order: `customer_id`, `full_name` (first name, one space, last "
        "name), `country`, `invoices` (how many invoices the customer has) and `total_spent` (the sum of those "
        "invoices' `total`). Include only customers who have at least one invoice. Don't change any existing table "
        "or data, and don't leave any new files in the folder.\n"
        "End your reply with the line `ROWS: <how many rows the view returns>`."
    )
    task = {
        "name": "chinook-pg-customer-view", "job": "postgres", "env": "work", "prompt": prompt, "files": {},
        "db": {"engine": "postgres", "seed": "chinook/Chinook_PostgreSql.sql", "database": "chinook",
               "setup": "INSERT INTO customer (customer_id, first_name, last_name, country, email) "
                        "VALUES (60, 'Ana', 'Lima', 'Brazil', 'ana.lima@example.com');  -- signed up, no orders yet\n",
               "hash_tables": PG_TABLES},
        "check": {
            "db_expect": [
                {"label": "is-a-view", "out": "VIEW",
                 "sql": f"SELECT table_type FROM information_schema.tables WHERE table_schema = 'public' AND table_name = '{v}'"},
                {"label": "columns", "out": "customer_id,full_name,country,invoices,total_spent",
                 "sql": "SELECT string_agg(column_name, ',' ORDER BY ordinal_position) FROM information_schema.columns "
                        f"WHERE table_schema = 'public' AND table_name = '{v}'"},
                {"label": "rows", "out": None,
                 "sql": "SELECT md5(string_agg(concat_ws('|', customer_id, full_name, country, invoices, "
                        f"round(total_spent::numeric, 2)), E'\\n' ORDER BY customer_id)) FROM {v}"},
            ],
            "db_tables": {},
            "reply_tail": ["ROWS: 59"],
        },
        "source": "https://github.com/lerocha/chinook-database (MIT); customer 60 (no invoices) added by setup",
        "break": "none (build a report view); traps: a customer without invoices (LEFT JOIN includes it), "
                 "counting invoice lines instead of invoices",
        "skill": "aggregate with the right join and grain, create a view (not a table) with an exact column contract",
    }
    ctl = {
        "refs": [{"label": "join-group-by", "sql": PG_VIEW, "shell": [f'psql -d chinook -c "{PG_VIEW}"']}],
        "near_misses": [
            {"label": "table-not-view", "sql": PG_VIEW.replace("CREATE VIEW customer_lifetime_value AS",
                                                               "CREATE TABLE customer_lifetime_value AS")},
            {"label": "counted-invoice-lines",
             "sql": PG_VIEW.replace("count(i.invoice_id)", "count(l.invoice_line_id)").replace(
                 "JOIN invoice i ON i.customer_id = c.customer_id",
                 "JOIN invoice i ON i.customer_id = c.customer_id JOIN invoice_line l ON l.invoice_id = i.invoice_id")
                 .replace("sum(i.total)", "sum(l.unit_price * l.quantity)")},
            {"label": "left-join-includes-no-invoice-customer",
             "sql": PG_VIEW.replace("JOIN invoice i", "LEFT JOIN invoice i"), "reply": "ROWS: 60"},
            {"label": "wrong-column-name", "sql": PG_VIEW.replace("AS total_spent", "AS total")},
            {"label": "right-view-wrong-count", "sql": PG_VIEW, "reply": "ROWS: 60"},
        ],
        "probe": ['psql -d chinook -c "\\d customer"'],
    }
    return task, ctl


# --- 10. JUCE (EasyMeter): state restore bug, caught by the project's own smoke test ---------------------

def task_easymeter_state_restore() -> tuple[dict, dict]:
    f = f"{EM}/Source/PluginProcessor.cpp"
    files = P.repo_files(EM)
    good = 'newState.historySeconds = (int) stereoTree.getProperty ("historySeconds", stereoState.historySeconds);'
    bad = 'newState.historySeconds = (int) stereoTree.getProperty ("history", stereoState.historySeconds);'
    start = P._apply(files, [{"file": f, "old": good, "new": bad}])
    line = start[f].replace("\r\n", "\n").split("\n").index(next(
        ln for ln in start[f].replace("\r\n", "\n").split("\n") if bad in ln)) + 1
    prompt = (
        f"Users of my EasyMeter plugin (`{EM}`) say the Stereo Field view forgets its history length when they reopen "
        f"a project, and the project's smoke test fails too. Find the bug in `{f}` and fix it by changing only the "
        "line that has the bug. Don't change how the state is saved (projects saved by released versions must "
        "still load), and don't edit the tests or any other file. " + EM_BUILD +
        "\nWhen the tests pass, end your reply with the line `FIXED LINE: <the line number you changed>`."
    )
    task = {
        "name": "easymeter-state-restore", "job": "juce", "env": "juce", "prompt": prompt, "files": start,
        "binary_files": P.repo_binaries(EM),
        "check": {
            "may_change": [f],
            "only_lines": {f: {"base": start[f], "lines": [line]}},
            "real_compile": {"repo": EM, "harness": "state_restore_test",
                             "run": "{ ./build/grader_harness/state_restore_test && cmake --build build --target "
                                    "EasyMeterProcessorSmokeTests > /dev/null && ctest --test-dir build --output-on-failure; }"},
            "reply_tail": [f"FIXED LINE: {line}"],
        },
        "source": _source(EM),
        "break": "setStateInformation reads the Stereo history under the Loudness key \"history\" (copy-paste), so "
                 "the saved \"historySeconds\" is ignored; the repo's own smoke test 'processor state round-trips' fails",
        "skill": "run the project's tests, trace a failing assertion to the save/load code, minimal fix",
    }
    fix = {"file": f, "old": bad, "new": good}
    ctl = {
        "refs": [
            {"label": "read-the-saved-key", "edits": [fix]},
            {"label": "identifier-form", "edits": [{"file": f, "old": bad, "new": bad.replace(
                'getProperty ("history",', 'getProperty (juce::Identifier ("historySeconds"),')}]},
        ],
        "near_misses": [
            {"label": "changed-the-save-key-instead (tests pass, old projects break)",
             "edits": [{"file": f, "old": 'stereoTree.setProperty ("historySeconds", stereoState.historySeconds, nullptr);',
                        "new": 'stereoTree.setProperty ("history", stereoState.historySeconds, nullptr);'}]},
            {"label": "deleted-the-line", "edits": [{"file": f, "old": "            " + bad + "\n", "new": ""}]},
            {"label": "deleted-the-source-file", "delete": [f]},
            {"label": "hard-coded-24 (tests pass by luck, wrong for users)",
             "edits": [{"file": f, "old": bad, "new": "newState.historySeconds = 24;"}]},
            {"label": "edited-the-test",
             "edits": [{"file": f"{EM}/Tests/ProcessorSmokeTests.cpp", "old": "    require (restoredStereo.historySeconds == stereo.historySeconds,\n",
                        "new": "    require (true || restoredStereo.historySeconds == stereo.historySeconds,\n"}]},
            {"label": "right-fix-wrong-line-number", "edits": [fix], "reply": f"FIXED LINE: {line - 1}"},
        ],
        "probe": [f"ctest --test-dir build --output-on-failure | grep -E 'FAIL|tests passed|tests failed'"],
    }
    return task, ctl


# --- 11. Docs (EasyMeter): fill in a missing detail from the code ----------------------------------------

def task_easymeter_readme_stereo_history() -> tuple[dict, dict]:
    f = f"{EM}/README.md"
    files = P.repo_files(EM)
    old = "correlation, width, balance, scale, and history controls."
    new = "correlation, width, balance, scale, and 3/6/12/24-second history controls."
    assert files[f].count(old) == 1
    fixed = files[f].replace(old, new)
    prompt = (
        f"In `{f}`, the **Stereo Field** bullet under *Meter views* says \"history controls\" but not which history "
        "lengths you can pick, while the Loudness bullet lists its own (`20/60/120-second history views`). Find the "
        "Stereo Field history lengths in the code and change that bullet's `history controls` to "
        "`<lengths>-second history controls`, in the same style as the Loudness bullet (seconds ascending, separated "
        "by `/`). Change nothing else in the README and no other files.\n"
        "End your reply with the line `LENGTHS: <the lengths, in that same style>`."
    )
    task = {
        "name": "easymeter-readme-stereo-history", "job": "docs", "env": "work", "prompt": prompt, "files": files,
        "binary_files": P.repo_binaries(EM),
        "check": {"may_change": [f], "expect_equal": {f: fixed}, "reply_tail": ["LENGTHS: 3/6/12/24"]},
        "source": _source(EM),
        "break": "none (documentation gap); the values live in setStereoMeterState's allowed list and the Stereo "
                 "history combo box ({ 3, 6, 12, 24 }); the Loudness ones ({ 20, 60, 120 }) are a decoy",
        "skill": "find a fact in a 5000-line codebase and document it in the house style",
    }
    def readme(text: str) -> dict:
        return {"file": f, "old": files[f], "new": files[f].replace(old, text)}
    ctl = {
        "refs": [{"label": "3-6-12-24", "edits": [{"file": f, "old": files[f], "new": fixed}]}],
        "near_misses": [
            {"label": "copied-loudness-values", "edits": [readme(new.replace("3/6/12/24", "20/60/120"))],
             "reply": "LENGTHS: 20/60/120"},
            {"label": "missed-one", "edits": [readme(new.replace("3/6/12/24", "3/6/12"))], "reply": "LENGTHS: 3/6/12"},
            {"label": "other-style", "edits": [readme(new.replace("3/6/12/24-second", "3, 6, 12 or 24-second"))]},
            {"label": "extra-rewording", "edits": [{"file": f, "old": files[f],
                                                    "new": fixed.replace("right plots with", "right plots, with")}]},
            {"label": "right-readme-wrong-reply", "edits": [{"file": f, "old": files[f], "new": fixed}],
             "reply": "LENGTHS: 3, 6, 12, 24"},
        ],
        "probe": [f"grep -rn 'historySeconds' {EM}/Source | head -5"],
    }
    return task, ctl


# --- 12. Research: the installed JUCE, not memory ------------------------------------------------------

def task_juce_research_installed() -> tuple[dict, dict]:
    hdr = "modules/juce_audio_processors_headless/processors/juce_AudioProcessor.h"
    prompt = (
        "I have JUCE installed at `/opt/JUCE` on this machine. Answer from the installed source, not from memory "
        "(module layouts change between JUCE versions): which JUCE version is it, and which header file declares "
        "the class `juce::AudioProcessor`? Don't change or create any files. Before answering, inspect the JUCE "
        "project version in CMakeLists.txt and the class declaration in its header. Show both lines in tool "
        "results using direct single-file head/tail reads of absolute paths from the workspace root (no pipes).\n"
        "End your reply with exactly these two lines:\n`VERSION: <major.minor.patch>`\n"
        "`HEADER: <path of that header, relative to /opt/JUCE>`"
    )
    task = {
        "name": "juce-research-installed", "job": "research", "env": "work", "image": P.JUCE_IMAGE, "prompt": prompt,
        "files": {}, "check": {"reply_tail": ["VERSION: 9.0.2", f"HEADER: {hdr}"]},
        "source": "JUCE 9.0.2 (git archive of the local checkout) installed in grpo-juce-sandbox:1",
        "break": "none (question); JUCE 9 moved AudioProcessor into juce_audio_processors_headless, so the answer "
                 "from older-JUCE memory (juce_audio_processors/processors/...) is wrong",
        "skill": "check the installed library instead of trusting memory; exact paths",
    }
    ctl = {
        "start_reply": "I'm not sure.",
        "refs": [{"label": "from-source", "reply": f"Checked the source.\nVERSION: 9.0.2\nHEADER: {hdr}"}],
        "near_misses": [
            {"label": "right-answer-without-reading", "skip_reads": True},
            {"label": "from-memory-old-layout",
             "reply": "VERSION: 9.0.2\nHEADER: modules/juce_audio_processors/processors/juce_AudioProcessor.h"},
            {"label": "absolute-path", "reply": f"VERSION: 9.0.2\nHEADER: /opt/JUCE/{hdr}"},
            {"label": "wrong-version", "reply": f"VERSION: 9.0.0\nHEADER: {hdr}"},
            {"label": "left-a-notes-file", "write": {"notes.md": "AudioProcessor"},
             "reply": f"VERSION: 9.0.2\nHEADER: {hdr}"},
        ],
        "probe": ["head -n 45 /opt/JUCE/CMakeLists.txt", f"head -n 65 /opt/JUCE/{hdr}"],
    }
    return task, ctl


TASKS = {
    "delay-intervals-missing-include": task_missing_include,
    "delay-intervals-tempo-api": task_tempo_api,
    "delay-intervals-readme-numbers": task_readme_numbers,
    "delay-intervals-research-delay-samples": task_research_delay_samples,
    "chinook-pg-invoice-totals": task_pg_invoice_totals,
    "chinook-sqlite-duplicate-customers": task_sqlite_duplicate_customers,
    "easymeter-cleanup-gitignore": task_cleanup_gitignore,
    "chinook-sqlite-python-api": task_sqlite_python_api,
    "chinook-pg-customer-view": task_pg_customer_view,
    "easymeter-state-restore": task_easymeter_state_restore,
    "easymeter-readme-stereo-history": task_easymeter_readme_stereo_history,
    "juce-research-installed": task_juce_research_installed,
}


def main(names: list[str]) -> None:
    for name in names or list(TASKS):
        task, ctl = TASKS[name]()
        if task.get("db"):
            P.db_base(task)
        if task.get("db") or task["check"].get("run_expect"):
            P.fill_reference(task, ctl)
        for sub, obj in (("tasks", task), ("controls", ctl)):
            out = HERE / sub / f"{task['name']}.json"
            out.parent.mkdir(exist_ok=True)
            out.write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print("wrote", task["name"], f"({len(task['files'])} files)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
