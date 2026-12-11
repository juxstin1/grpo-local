# Bionic document tools: spec for sandbox-gym `office_document` / `make_pdf`

Gym implementation: `sandbox-gym/doc_tools.py`. Parity check: `doc_tools_parity.py` (runs
Bionic's own TS + Rust + OfficeCLI; see bottom). Refs below:

- **T** = `llama-studio/src/lib/builtinTools.ts` @ HEAD `0bf8dde` (in the user's dirty main tree the
  same entry sits at :172 because uncommitted `elicit` was inserted above it)
- **O** = `console/src/office.rs` @ `0bf8dde`, **W** = `console/src/web.rs`, **A** = `src/lib/api.ts`,
  **C** = `src/components/chat/ChatContext.tsx`
- **P** = `console/src/pdf.rs`, **T'** = builtinTools.ts on branch `feat/make-pdf-tool`
  (worktree `C:\Users\juxxs\bionic\llama-studio-doc-tools`, not committed)

What the model sees is `out.content` verbatim (C:859). `isError` only colours the UI.

## office_document (Bionic is the reference)

| Item | Value | Where |
|---|---|---|
| name | `office_document` | T:135 |
| description | `Create, inspect, query, edit, or validate a DOCX/XLSX/PPTX/XLSM file under the active project. This uses typed Office document operations, never a shell command. Use apply with add/set/remove/move/swap operations.` | T:136-138 |
| schema | `action` enum create/view/get/query/apply/validate; `path` string (`Active-project-relative Office document path.`); `format` enum docx/xlsx/pptx; `view` enum text/outline/stats/issues/html; `selector` string (`DOM path for get or CSS-like selector for query.`); `operations` array maxItems 100 of objects {command enum add/set/remove/move/swap, parent, path, selector, type, props (object, additionalProperties true), to, after, before, path2}, required [command], additionalProperties false; `timeoutMs` integer 1..60000; required [action, path]; additionalProperties false | T:139-172 (gym: `tools.py` `bionic_schema`, verbatim) |
| TS arg check | `action`/`path` must be non-empty strings, else `office_document requires \`action\` and \`path\`.` (no backend call) | T:174-176 |
| wire body | `JSON.stringify({...args, action, path, requestId: crypto.randomUUID()})` POST `/api/office/run` | T:177-178, A:234-235, A:154 |
| success | `JSON.stringify(OfficeResult, null, 2)` (isError = `!result.ok`) | T:183 |
| OfficeResult | `{ok, exitCode, stdout, stderr, stdoutTruncated, stderrTruncated, timedOut, cancelled, changedPaths, validation: {ok, exitCode, timedOut, cancelled, stdout, stderr} \| null, artifact: {path, kind, sizeBytes} \| null}`; `ok = exit 0 && !timedOut && !cancelled && validation.ok`; `artifact.path` is the canonical absolute path (Windows `\\?\` form) | O:110-143, O:655-684 |
| backend error | non-200 -> `throw new Error(text)` -> `Builtin tool error (backend unavailable?): ${text}` | A:159, T:287 |
| HTTP 400 | `Invalid JSON body: ${serde error}` (deny_unknown_fields, e.g. `unknown field \`foo\`, expected one of \`action\`, ... \`requestId\` at line 1 column 56`, `unknown variant \`pdf\`, expected one of \`docx\`, \`xlsx\`, \`pptx\` at ...`, `invalid type: string "5", expected u64 at ...`, enum given a non-string: `expected value at ...`) | W:571, O:91-108 |
| HTTP 500 | anyhow `{error:#}` | W:420 |
| unavailable | `OFFICECLI_UNAVAILABLE: run \`npm run office:vendor\` before using office_document` / `OFFICECLI_UNAVAILABLE: configured path is not a file` (checked before validation) | O:319-325 |
| validation strings | `BAD_REQUEST: path is required`, `create requires format`, `create path extension must match format`, `view requires view`, `get/query requires selector`, `format is only valid for create`, `requestId must be a UUID`, `apply requires operations`, `operations must contain 1..=100 items`, `operations exceed 262144 bytes`, `operation {i} must be an object` / `requires command` / ``command `{c}` is not allowed`` / ``key `{k}` is not allowed`` (keys in sorted order) / `props must be an object` | O:359-427 |
| path strings | `PATH_ESCAPE: office paths must be plain workspace-relative paths` (absolute, drive, root, leading `.`, any `..`), `BAD_REQUEST: supported extensions are .docx, .xlsx, .pptx, and .xlsm`, `NOT_FOUND`, `PATH_ESCAPE`, `FILE_EXISTS: create never overwrites an existing file`, `NOT_FOUND: parent directory` | O:436-482 |
| apply rollback | backup `.{name}.llama-studio-backup-{uuid}`; failure -> restore; `failed to create/restore/remove office rollback copy: {io error}`; xlsm `MACRO_CHANGED: VBA-related ZIP entries changed; original .xlsm restored` | O:530-587, O:686-690 |
| OfficeCLI argv | create `create <t> --type <fmt> --minimal --json`; apply `batch <t> --stop-on-error --json` (stdin = serde JSON of operations); read `view <t> <mode>` / `get <t> <sel>` / `query <t> <sel>` / `validate <t>` + `--json`; create/apply re-run `validate <t> --json` | O:484-653 |
| limits | timeout default 30000, clamp 1..60000; stdout cap 2 MiB, stderr 512 KiB | O:21-26 |

### OfficeCLI decision

The gym **runs the same OfficeCLI 1.0.153 binary** Bionic vendors (`OFFICECLI_PATH`, else
`$BIONIC_DIR` / `C:\Users\juxxs\bionic\llama-studio` `vendor/officecli/v1.0.153/win-x64/officecli.exe`)
and re-implements only office.rs + the HTTP/serde + TS layers in Python. A python-docx
re-implementation cannot reproduce OfficeCLI's JSON stdout (paraIds, warnings, paths), which is
most of every result. python-docx is used only by the doc_make grader to read the finished file.

Consequences:
- **Pod/Linux:** Bionic vendors win-x64 only. Without OfficeCLI the gym returns Bionic's exact
  unavailable string, so doc_make t4 is unsolvable there. Point `OFFICECLI_PATH` at a linux-x64
  1.0.153 build (iOfficeAI/OfficeCLI releases; not verified) before using t4 on a pod.
- **Residents:** `create` leaves an OfficeCLI resident holding the file (keyed by the exact
  `\\?\` path string). Disk writes from later `batch` calls are deferred. The grader therefore calls
  `doc_tools.office_close()` (canonical path form) before reading with python-docx.
- **sizeBytes:** OfficeCLI's output size varies by a few bytes from run to run (4357/4358/4359
  for identical `create` calls). The parity check masks `artifact.sizeBytes` and counts it separately.
- **Gym cap:** like every gym tool, results go through `Workspace._cap` (14,000 chars). Bionic has
  no cap, so very long `view` results are the one intended difference.

### Bionic behaviours found (mirrored, not fixed)

- If an `apply` fails on a file whose resident is still alive (e.g. right after `create`), the
  rollback copy-back fails: `Builtin tool error (backend unavailable?): failed to restore office
  rollback copy: The process cannot access the file because it is being used by another process.
  (os error 32)`. The backup file is left in the folder.
- Every error goes through the `(backend unavailable?)` wrapper, including plain validation errors
  like `BAD_REQUEST`.

## make_pdf (the gym is the reference, Bionic mirrors it)

| Item | Value | Gym / Bionic |
|---|---|---|
| name | `make_pdf` | tools.py / T':193 |
| description | `Typeset Markdown into a PDF file at path (overwrites).` | tools.py / T':194 |
| schema | `{"type":"object","properties":{"path":{"type":"string","description":"output path ending in .pdf, inside the workspace"},"markdown":{"type":"string","description":"document body as Markdown (#/## headings, paragraphs, - bullets, \| pipe \| tables \|, **bold**)"}},"required":["path","markdown"]}` | agent._openai_tools (derived) / T':195-205 |
| missing arg | `error: make_pdf is missing required argument 'path'. Required: path, markdown` (path checked before markdown) | agent.run_action KeyError / T':208-213 |
| non-string arg | `error: bad arguments for make_pdf: path must be a string` | doc_tools TypeError -> run_action / T':215-217 |
| extension | `error: path must end in .pdf (got {path})` (case-insensitive) | doc_tools / P `make_in` |
| empty | `error: markdown is empty` (whitespace = space, \t, \n, \r, \v, \f) | same |
| too long | `error: markdown is {n} chars; the limit is 20000` (code points) | same |
| jail | `error: path escapes the workspace: {path}` | Workspace.resolve / P `resolve` |
| success | `wrote {path} ({n} page[s], {bytes} bytes)`; parent dirs created; overwrites | same |
| route | POST `/api/pdf/make` `{path, markdown}` -> `{ok, content}` | W:236, A:237 |

Renderer (identical bytes in both): A4 595x842, 72pt margins, Helvetica/Helvetica-Bold base-14
with WinAnsi widths, integer-only layout, uncompressed ASCII, no dates or IDs. Headings 18/14/12pt
bold, body 10/14, bullets indented 14 with a `-` marker, tables with equal-width columns, a grey
bold header row and a grid. Text outside printable Latin-1 becomes `?`, and typographic quotes and
dashes become ASCII. The reportlab renderer it replaced is gone, and the sealed doc_make t1-t3
holdouts are unaffected (the files are specs; tests re-grade the oracle).

## Parity check

```
$env:BIONIC_DIR = "C:\Users\juxxs\bionic\llama-studio-doc-tools"
..\.venv\Scripts\python.exe doc_tools_parity.py      # --no-office / --no-pdf
```

Steps: (1) bundle Bionic's `builtinTools.ts` with Bionic's esbuild into a temp dir and record what
each tool call sends (`doc_tools_parity.mjs collect`). (2) Answer those bodies with Bionic's Rust
(`cargo run --example doc_tools_parity`, which mirrors W `ws_json`) plus the real OfficeCLI.
(3) Feed the answers back through the TS (`finish`). (4) Close residents, wipe the root, and run
the same calls through the gym's `agent.run_action` in the same root. Then compare: tool schemas,
213 make_pdf results plus the SHA-256 of every written PDF, and 52 office_document results
(DOCX/XLSX/PPTX, every validation/path/serde error class, and the rollback failure).
2026-10-02 run: all equal (office: 11-14 results differ only in `sizeBytes`, see above).
