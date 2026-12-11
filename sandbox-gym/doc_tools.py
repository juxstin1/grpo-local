"""Document tools for family doc_make, byte-for-byte with Bionic (llama-studio).

make_pdf(path, markdown)
    Gym is the reference. Bionic port (worktree llama-studio-doc-tools, branch
    feat/make-pdf-tool): console/src/pdf.rs (renderer + jail + strings) behind
    POST /api/pdf/make, tool entry in src/lib/builtinTools.ts. The renderer is a small
    integer-only PDF writer (Helvetica/Helvetica-Bold base-14, WinAnsi, uncompressed ASCII)
    so both sides emit identical bytes, page counts and result strings. No reportlab.

office_document(action, path, format?, view?, selector?, operations?, timeoutMs?)
    Bionic is the reference: src/lib/builtinTools.ts (office_document) -> POST
    /api/office/run -> console/src/office.rs -> OfficeCLI 1.0.153. The gym runs the SAME
    OfficeCLI binary (OFFICECLI_PATH, else $BIONIC_DIR/vendor/officecli/v1.0.153/win-x64)
    and re-implements the office.rs envelope (validation, path jail, backup/restore,
    validate-after-write, result JSON) plus the HTTP/serde and TS formatting around it.
    Spec with file:line refs: docs/bionic-doc-tools-spec.md. Parity: doc_tools_parity.py.

Markdown subset for make_pdf: `#`..`######` headings (levels >3 styled as 3), paragraphs
(one per non-blank line), `-`/`*`/`+`/`1.`/`1)` list items, pipe tables (a `---` separator
row is dropped; the first row is the header), **bold**, `code` (backticks removed).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

# ===================================================================== make_pdf

MAX_MD_CHARS = 20_000
WS = " \t\n\r\x0b\x0c"          # the only whitespace the renderer and checks know about

_ASCII = {"\u2013": "-", "\u2014": "-", "\u2018": "'", "\u2019": "'", "\u201c": '"',
          "\u201d": '"', "\u2022": "-", "\u00a0": " ", "\u2192": "->"}

PAGE_W, PAGE_H, MARGIN = 595, 842, 72
AVAIL = PAGE_W - 2 * MARGIN        # 451
TOP = PAGE_H - MARGIN              # 770
H_STYLE = {1: (18, 22, 12, 6), 2: (14, 18, 10, 4), 3: (12, 15, 8, 4)}  # size, leading, before, after
BODY = (10, 14, 0, 6)
BULLET = (10, 14, 0, 3)
BULLET_INDENT = 14
CELL_SIZE, CELL_LEADING, CELL_PAD = 9, 12, 4
SPACE_W = 278                      # same in both fonts

# Adobe base-14 AFM widths, WinAnsiEncoding codes 32..255 (1/1000 em).
W_REG = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667,
    611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 278, 278, 278, 469, 556, 333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500,
    222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
    350, 556, 350, 222, 556, 333, 1000, 556, 556, 333, 1000, 667, 333, 1000, 350, 611, 350, 350,
    222, 222, 333, 333, 350, 556, 1000, 333, 1000, 500, 333, 944, 350, 500, 667, 278, 333, 556,
    556, 556, 556, 260, 556, 333, 737, 370, 556, 584, 333, 737, 333, 400, 584, 333, 333, 333, 556,
    537, 278, 333, 333, 365, 556, 834, 834, 834, 611, 667, 667, 667, 667, 667, 667, 1000, 722, 667,
    667, 667, 667, 278, 278, 278, 278, 722, 722, 778, 778, 778, 778, 778, 584, 778, 722, 722, 722,
    722, 667, 667, 611, 556, 556, 556, 556, 556, 556, 889, 500, 556, 556, 556, 556, 278, 278, 278,
    278, 556, 556, 556, 556, 556, 556, 556, 584, 611, 556, 556, 556, 556, 500, 556, 500]
W_BOLD = [
    278, 333, 474, 556, 556, 889, 722, 238, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 333, 333, 584, 584, 584, 611, 975, 722, 722, 722, 722, 667,
    611, 778, 722, 278, 556, 722, 611, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 333, 278, 333, 584, 556, 333, 556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556,
    278, 889, 611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500, 389, 280, 389, 584,
    350, 556, 350, 278, 556, 500, 1000, 556, 556, 333, 1000, 667, 333, 1000, 350, 611, 350, 350,
    278, 278, 500, 500, 350, 556, 1000, 333, 1000, 556, 333, 944, 350, 500, 667, 278, 333, 556,
    556, 556, 556, 280, 556, 333, 737, 370, 556, 584, 333, 737, 333, 400, 584, 333, 333, 333, 611,
    556, 278, 333, 333, 365, 556, 834, 834, 834, 611, 722, 722, 722, 722, 722, 722, 1000, 722, 667,
    667, 667, 667, 278, 278, 278, 278, 722, 722, 778, 778, 778, 778, 778, 584, 778, 722, 722, 722,
    722, 667, 667, 611, 556, 556, 556, 556, 556, 556, 889, 556, 556, 556, 556, 556, 278, 278, 278,
    278, 611, 611, 611, 611, 611, 611, 611, 584, 611, 611, 611, 611, 611, 556, 611, 556]


def _clean(s: str) -> str:
    """Typographic marks -> ASCII, tab -> space, anything outside printable Latin-1 -> '?'."""
    for k, v in _ASCII.items():
        s = s.replace(k, v)
    out = []
    for ch in s:
        o = ord(ch)
        if ch == "\t":
            out.append(" ")
        elif o < 32 or 127 <= o < 160 or o > 255:
            out.append("?")
        else:
            out.append(ch)
    return "".join(out)


def _strip_code(s: str) -> str:
    out, i, n = [], 0, len(s)
    while i < n:
        if s[i] == "`":
            j = s.find("`", i + 1)
            if j > i + 1:
                out.append(s[i + 1:j])
                i = j + 1
                continue
        out.append(s[i])
        i += 1
    return "".join(out)


def _runs(s: str) -> list[tuple[str, bool]]:
    """One cleaned line -> [(text, bold)]: `code` unwrapped, **bold** spans."""
    s = _strip_code(s)
    runs, buf, i = [], [], 0
    while i < len(s):
        if s.startswith("**", i):
            k = s.find("**", i + 3)
            if k != -1:
                if buf:
                    runs.append(("".join(buf), False))
                    buf = []
                runs.append((s[i + 2:k], True))
                i = k + 2
                continue
        buf.append(s[i])
        i += 1
    if buf:
        runs.append(("".join(buf), False))
    return runs


def _words_of(runs):
    """Words as lists of (text, bold) segments; ' ' separates words."""
    words, cur = [], []
    for text, b in runs:
        for j, p in enumerate(text.split(" ")):
            if j > 0 and cur:
                words.append(cur)
                cur = []
            if p:
                cur.append((p, b))
    if cur:
        words.append(cur)
    return words


def _cw(ch: str, bold: bool) -> int:
    return (W_BOLD if bold else W_REG)[ord(ch) - 32]


def _units(word) -> int:
    return sum(_cw(c, b) for t, b in word for c in t)


def _regroup(flat):
    segs = []
    for c, b in flat:
        if segs and segs[-1][1] == b:
            segs[-1] = (segs[-1][0] + c, b)
        else:
            segs.append((c, b))
    return segs


def _split_word(word, size: int, limit: int):
    flat = [(c, b) for t, b in word for c in t]
    u = k = 0
    while k < len(flat):
        cu = _cw(*flat[k])
        if k > 0 and (u + cu) * size > limit:
            break
        u += cu
        k += 1
    return _regroup(flat[:k]), _regroup(flat[k:])


def _wrap(words, size: int, avail: int):
    limit = avail * 1000
    lines, cur, cur_u = [], [], 0
    for w in words:
        wu = _units(w)
        if cur and (cur_u + SPACE_W + wu) * size <= limit:
            cur.append(w)
            cur_u += SPACE_W + wu
            continue
        if cur:
            lines.append(cur)
            cur, cur_u = [], 0
        while wu * size > limit:
            head, w = _split_word(w, size, limit)
            lines.append([head])
            wu = _units(w)
        cur, cur_u = [w], wu
    if cur:
        lines.append(cur)
    return lines


def _esc(t: str) -> str:
    out = []
    for c in t:
        o = ord(c)
        if c in "()\\":
            out.append("\\" + c)
        elif o < 32 or o > 126:
            out.append("\\%03o" % o)
        else:
            out.append(c)
    return "".join(out)


def _line_ops(line, x: int, y: int, size: int) -> str:
    runs: list[list] = []
    for i, w in enumerate(line):
        segs = list(w)
        if i < len(line) - 1:
            t, b = segs[-1]
            segs[-1] = (t + " ", b)
        for t, b in segs:
            if runs and runs[-1][1] == b:
                runs[-1][0] += t
            else:
                runs.append([t, b])
    parts = [f"BT {x} {y} Td"]
    for t, b in runs:
        parts.append(f"/{'F2' if b else 'F1'} {size} Tf ({_esc(t)}) Tj")
    parts.append("ET")
    return " ".join(parts)


class _Layout:
    def __init__(self):
        self.pages: list[list[str]] = [[]]
        self.y = TOP

    def new_page(self):
        self.pages.append([])
        self.y = TOP

    def gap(self, n: int):
        if self.y != TOP:
            self.y -= n

    def ensure(self, h: int):
        if self.y - h < MARGIN and self.y != TOP:
            self.new_page()

    def text_block(self, runs, size, leading, before, after, x=MARGIN, avail=AVAIL, marker=False):
        self.gap(before)
        for i, ln in enumerate(_wrap(_words_of(runs), size, avail)):
            self.ensure(leading)
            base = self.y - size
            if i == 0 and marker:
                self.pages[-1].append(_line_ops([[("-", False)]], MARGIN + 4, base, size))
            self.pages[-1].append(_line_ops(ln, x, base, size))
            self.y -= leading
        self.y -= after

    def table(self, rows):
        self.gap(4)
        ncols = max(len(r) for r in rows)
        cw = AVAIL // ncols
        for ri, r in enumerate(rows):
            cells = list(r) + [""] * (ncols - len(r))
            runs = [[(t, True) for t, _ in _runs(_clean(c))] if ri == 0 else _runs(_clean(c))
                    for c in cells]
            wrapped = [_wrap(_words_of(r), CELL_SIZE, cw - 2 * CELL_PAD) for r in runs]
            h = max(1, max(len(w) for w in wrapped)) * CELL_LEADING + 2 * CELL_PAD
            self.ensure(h)
            top, ops = self.y, self.pages[-1]
            if ri == 0:
                ops.append(f"0.85 g {MARGIN} {top - h} {cw * ncols} {h} re f 0 g")
            for ci, lines in enumerate(wrapped):
                x0 = MARGIN + ci * cw
                ops.append(f"{x0} {top - h} {cw} {h} re S")
                for li, ln in enumerate(lines):
                    ops.append(_line_ops(ln, x0 + CELL_PAD,
                                         top - CELL_PAD - CELL_SIZE - li * CELL_LEADING, CELL_SIZE))
            self.y = top - h
        self.y -= 8


def _heading(ln: str):
    n = 0
    while n < len(ln) and ln[n] == "#":
        n += 1
    if not 1 <= n <= 6 or n >= len(ln) or ln[n] not in WS:
        return None
    return n, ln[n:].lstrip(WS)


def _bullet(ln: str):
    s = ln.lstrip(WS)
    if s[:1] in ("-", "*", "+") and s:
        i = 1
    else:
        i = 0
        while i < len(s) and "0" <= s[i] <= "9":
            i += 1
        if i == 0 or i >= len(s) or s[i] not in ".)":
            return None
        i += 1
    if i >= len(s) or s[i] not in WS:
        return None
    return s[i:].lstrip(WS)


def _is_sep(cells: list[str]) -> bool:
    def one(c):
        if c.startswith(":"):
            c = c[1:]
        if c.endswith(":"):
            c = c[:-1]
        return len(c) >= 2 and set(c) == {"-"}
    return bool(cells) and all(one(c) for c in cells)


def _assemble(pages: list[list[str]]) -> bytes:
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"]
    kids = []
    for ops in pages:
        stream = "0.5 w 0.5 G" + "".join("\n" + o for o in ops)
        n = len(objs) + 1
        kids.append(f"{n} 0 R")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {PAGE_W} {PAGE_H}] "
                    f"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {n + 1} 0 R >>")
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(kids)}] /Count {len(pages)} >>"
    out, offs = "%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n"
    out += "".join(f"{o:010d} 00000 n \n" for o in offs)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n"
    return out.encode("ascii")


def render_pdf(markdown: str) -> tuple[bytes, int]:
    """(pdf bytes, page count). Deterministic; mirrored by Bionic console/src/pdf.rs."""
    L, rows = _Layout(), []

    def flush():
        if rows:
            L.table(rows)
            rows.clear()

    for raw in markdown.replace("\r\n", "\n").split("\n"):
        ln = raw.rstrip(WS)
        if ln.lstrip(WS).startswith("|"):
            cells = [c.strip(WS) for c in ln.strip(WS).strip("|").split("|")]
            if not _is_sep(cells):
                rows.append(cells)
            continue
        flush()
        h = _heading(ln)
        b = None if h else _bullet(ln)
        if h:
            size, lead, bef, aft = H_STYLE[min(h[0], 3)]
            L.text_block([(t, True) for t, _ in _runs(_clean(h[1]))], size, lead, bef, aft)
        elif b is not None:
            L.text_block(_runs(_clean(b)), *BULLET, x=MARGIN + BULLET_INDENT,
                         avail=AVAIL - BULLET_INDENT, marker=True)
        elif ln.strip(WS):
            L.text_block(_runs(_clean(ln.strip(WS))), *BODY)
    flush()
    return _assemble(L.pages), len(L.pages)


def render(markdown: str) -> bytes:
    return render_pdf(markdown)[0]


def make_pdf(ws, args: dict) -> str:
    """Tool body: args {path, markdown}. Overwrites (she may fix and re-run).
    Missing key -> KeyError, non-string -> TypeError: agent.run_action turns those into
    `error: make_pdf is missing required argument 'path'. Required: path, markdown` /
    `error: bad arguments for make_pdf: path must be a string` (Bionic emits the same)."""
    path = args["path"]
    if not isinstance(path, str):
        raise TypeError("path must be a string")
    md = args["markdown"]
    if not isinstance(md, str):
        raise TypeError("markdown must be a string")
    if not path.lower().endswith(".pdf"):
        return f"error: path must end in .pdf (got {path})"
    if not md.strip(WS):
        return "error: markdown is empty"
    if len(md) > MAX_MD_CHARS:
        return f"error: markdown is {len(md)} chars; the limit is {MAX_MD_CHARS}"
    f = ws.resolve(path)
    f.parent.mkdir(parents=True, exist_ok=True)
    data, pages = render_pdf(md)
    f.write_bytes(data)
    return f"wrote {path} ({pages} page{'s' if pages != 1 else ''}, {len(data)} bytes)"


# ============================================================== office_document
# Bionic refs (llama-studio @ 0bf8dde): T = src/lib/builtinTools.ts, O = console/src/office.rs,
# W = console/src/web.rs, A = src/lib/api.ts. See docs/bionic-doc-tools-spec.md.

OFFICE_VERSION = "1.0.153"
_DEFAULT_TIMEOUT_MS, _MAX_TIMEOUT_MS = 30_000, 60_000                 # O:21-22
_MAX_STDOUT, _MAX_STDERR = 2 * 1024 * 1024, 512 * 1024               # O:23-24
_MAX_OPS, _MAX_OPS_BYTES = 100, 256 * 1024                           # O:25-26
_ACTIONS = ("create", "view", "get", "query", "apply", "validate")
_FORMATS = ("docx", "xlsx", "pptx")
_VIEWS = ("text", "outline", "stats", "issues", "html")
_FIELDS = ("action", "path", "format", "view", "selector", "operations", "timeoutMs", "requestId")
_OP_KEYS = ("command", "parent", "path", "selector", "type", "props", "to", "after", "before", "path2")
_OP_COMMANDS = ("add", "set", "remove", "move", "swap")
_WIN = sys.platform == "win32"
_SEPS = "/\\" if _WIN else "/"
DEFAULT_BIONIC_DIR = r"C:\Users\juxxs\bionic\llama-studio"


class _Fail(Exception):
    """anyhow error -> HTTP 500 text/plain `{error:#}` (W:420)."""


class _BadBody(Exception):
    """serde_json error -> HTTP 400 `Invalid JSON body: {error}` (W:571)."""


def officecli_candidate() -> str | None:
    """O:228-239 configured_candidate: OFFICECLI_PATH, else the vendored win-x64 build."""
    if "OFFICECLI_PATH" in os.environ:
        return os.environ["OFFICECLI_PATH"]
    for base in dict.fromkeys([os.environ.get("BIONIC_DIR") or DEFAULT_BIONIC_DIR, DEFAULT_BIONIC_DIR]):
        p = Path(base) / "vendor" / "officecli" / f"v{OFFICE_VERSION}" / "win-x64" / "officecli.exe"
        if p.is_file():
            return str(p)
    return None


def office_available() -> bool:
    c = officecli_candidate()
    return bool(c) and os.path.isfile(c)


# --- JS JSON.stringify (compact) + serde_json error positions -----------------------

def _js_num(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if v != v or v in (float("inf"), float("-inf")):
        return "null"
    if float(v).is_integer() and abs(v) < 1e21:
        return str(int(v))
    return repr(float(v))


def js_stringify(v) -> str:
    """JSON.stringify(v) for JSON-shaped values (what api.ts:154 puts on the wire)."""
    if v is None:
        return "null"
    if isinstance(v, (bool, int, float)):
        return _js_num(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(js_stringify(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(json.dumps(str(k), ensure_ascii=False) + ":" + js_stringify(x)
                              for k, x in v.items()) + "}"
    return "null"


def _unexpected(v) -> str:
    """serde::de::Unexpected Display for a JSON value."""
    if v is None:
        return "null"
    if isinstance(v, bool):
        return f"boolean `{'true' if v else 'false'}`"
    if isinstance(v, int):
        return f"integer `{v}`"
    if isinstance(v, float):
        if v.is_integer() and abs(v) < 1e21:
            return f"integer `{int(v)}`"
        return f"floating point `{_rs_float(v)}`"
    if isinstance(v, str):
        return f"string {_rs_debug_str(v)}"
    if isinstance(v, list):
        return "sequence"
    return "map"


def _rs_float(v: float) -> str:
    r = repr(v)
    if "e" in r:
        m, e = r.split("e")
        return f"{m}e{int(e)}"
    return r


def _rs_debug_str(s: str) -> str:
    out = ['"']
    for c in s:
        o = ord(c)
        if c == '"':
            out.append('\\"')
        elif c == "\\":
            out.append("\\\\")
        elif c == "\n":
            out.append("\\n")
        elif c == "\r":
            out.append("\\r")
        elif c == "\t":
            out.append("\\t")
        elif o < 32 or o == 127:
            out.append("\\u{%x}" % o)
        else:
            out.append(c)
    out.append('"')
    return "".join(out)


def _serde_request(payload: dict) -> dict:
    """Deserialize OfficeRequest (O:91-108, deny_unknown_fields, camelCase) from the body
    JSON.stringify(payload) produces, raising _BadBody with serde_json's message."""
    body = "{"
    req: dict = {}
    first = True
    for k, v in payload.items():
        body += ("" if first else ",") + json.dumps(str(k), ensure_ascii=False)
        first = False
        if k not in _FIELDS:
            exp = ", ".join(f"`{f}`" for f in _FIELDS)
            raise _BadBody(f"unknown field `{k}`, expected one of {exp}{_at(body)}")
        vtxt = js_stringify(v)
        body += ":"
        err = _field_error(k, v)
        if err == "expected value":          # serde_json enum from a non-string: at 1st char
            raise _BadBody(err + _at(body + vtxt[:1]))
        if err:
            body += vtxt
            raise _BadBody(err + _at(body))
        body += vtxt
        req[k] = v
    for k in ("action", "path"):
        if k not in req:
            raise _BadBody(f"missing field `{k}`{_at(body + '}')}")
    return req


def _at(prefix: str) -> str:
    return f" at line 1 column {len(prefix.encode('utf-8'))}"


def _field_error(k: str, v) -> str | None:
    if k in ("action", "format", "view"):
        if k != "action" and v is None:
            return None
        allowed = {"action": _ACTIONS, "format": _FORMATS, "view": _VIEWS}[k]
        if isinstance(v, str):
            if v in allowed:
                return None
            return f"unknown variant `{v}`, expected one of " + ", ".join(f"`{a}`" for a in allowed)
        return "expected value"
    if k in ("path", "selector", "requestId"):
        if v is None and k != "path":
            return None
        return None if isinstance(v, str) else f"invalid type: {_unexpected(v)}, expected a string"
    if k == "operations":
        if v is None or isinstance(v, list):
            return None
        return f"invalid type: {_unexpected(v)}, expected a sequence"
    if k == "timeoutMs":
        if v is None:
            return None
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return f"invalid type: {_unexpected(v)}, expected u64"
        if isinstance(v, float) and not (v.is_integer() and abs(v) < 1e21):
            return f"invalid type: {_unexpected(v)}, expected u64"
        iv = int(v)
        if iv < 0:
            return f"invalid value: integer `{iv}`, expected u64"
        if iv >= 2 ** 64:
            return f"invalid type: floating point `{_rs_float(float(iv))}`, expected u64"
        return None
    return None


# --- Rust std::path emulation (O:429-482) -------------------------------------------

def _components(rel: str) -> list[str] | None:
    """Rust Path::components kinds for a relative check: None if any is not Normal."""
    if not rel:
        return []
    if rel[0] in _SEPS:
        return None                                   # RootDir / UNC prefix
    if _WIN and len(rel) >= 2 and rel[1] == ":" and rel[0].isascii() and rel[0].isalpha():
        return None                                   # Prefix(Disk)
    parts = [p for p in _split_seps(rel)]
    out = []
    for i, p in enumerate(parts):
        if p == "":
            continue
        if p == ".":
            if i == 0:
                return None                           # leading CurDir
            continue
        if p == "..":
            return None                               # ParentDir
        out.append(p)
    return out


def _split_seps(s: str) -> list[str]:
    out, cur = [], ""
    for c in s:
        if c in _SEPS:
            out.append(cur)
            cur = ""
        else:
            cur += c
    out.append(cur)
    return out


def _rs_extension(path: str) -> str | None:
    """Path::extension(), ASCII-lowercased (O:429-434)."""
    parts = _split_seps(path)
    while len(parts) > 1 and parts[-1] in ("", "."):
        parts.pop()
    name = parts[-1] if parts else ""
    if name in ("", ".", ".."):
        return None
    if _WIN and len(parts) == 1 and len(name) >= 2 and name[1] == ":" and name[0].isalpha():
        name = name[2:]
        if not name:
            return None
    i = name.rfind(".")
    if i <= 0:
        return None
    return "".join(chr(ord(c) + 32) if "A" <= c <= "Z" else c for c in name[i + 1:])


def _rs_trim_empty(s: str) -> bool:
    return all(c.isspace() and c not in "\x1c\x1d\x1e\x1f" for c in s)


def _canon(p: str) -> str:
    """std::fs::canonicalize: must exist; Windows result carries the \\\\?\\ prefix."""
    os.stat(p)
    r = os.path.realpath(p, strict=True)
    if _WIN and not r.startswith("\\\\?\\"):
        r = "\\\\?\\UNC\\" + r[2:] if r.startswith("\\\\") else "\\\\?\\" + r
    return r


def _join(root: str, rel: str) -> str:
    if _WIN and root.startswith("\\\\?\\"):
        # PathBuf::push onto a verbatim path pushes components with '\' (and drops '.')
        rel = "\\".join(p for p in _split_seps(rel) if p not in ("", "."))
    if root.endswith(("\\", "/")) or not root:
        return root + rel
    return root + ("\\" if _WIN else "/") + rel


def _starts_with(p: str, root: str) -> bool:
    a = [x for x in _split_seps(p) if x not in ("",)]
    b = [x for x in _split_seps(root) if x not in ("",)]
    return a[:len(b)] == b


def _parent(p: str) -> str | None:
    """Path::parent for the strings we build (root + sep + rel); verbatim paths split on '\\' only."""
    seps = "\\" if (_WIN and p.startswith("\\\\?\\")) else _SEPS
    i = max(p.rfind(c) for c in seps)
    return p[:i] if i > 0 else None


def _file_name(p: str) -> str:
    seps = "\\" if (_WIN and p.startswith("\\\\?\\")) else _SEPS
    i = max(p.rfind(c) for c in seps)
    return p[i + 1:]


def _validate_relative(rel: str) -> None:
    if os.path.isabs(rel) or _components(rel) is None:
        raise _Fail("PATH_ESCAPE: office paths must be plain workspace-relative paths")
    if (_rs_extension(rel) or "") not in ("docx", "xlsx", "pptx", "xlsm"):
        raise _Fail("BAD_REQUEST: supported extensions are .docx, .xlsx, .pptx, and .xlsm")


def _resolve_existing(root: str, rel: str) -> str:
    _validate_relative(rel)
    try:
        target = _canon(_join(root, rel))
    except OSError:
        raise _Fail("NOT_FOUND")
    if not _starts_with(target, root):
        raise _Fail("PATH_ESCAPE")
    if not os.path.isfile(target):
        raise _Fail("NOT_FOUND")
    return target


def _resolve_new(root: str, rel: str) -> str:
    _validate_relative(rel)
    joined = _join(root, rel)
    if os.path.exists(joined):
        raise _Fail("FILE_EXISTS: create never overwrites an existing file")
    parent = _parent(joined)
    if parent is None:
        raise _Fail("BAD_REQUEST: destination has no parent")
    try:
        parent = _canon(parent)
    except OSError:
        raise _Fail("NOT_FOUND: parent directory")
    if not _starts_with(parent, root):
        raise _Fail("PATH_ESCAPE")
    name = _file_name(joined)
    if not name:
        raise _Fail("BAD_REQUEST: destination has no filename")
    return _join(parent, name)


# --- request validation (O:359-427) ---------------------------------------------------

def _validate_request(req: dict) -> None:
    if _rs_trim_empty(req["path"]):
        raise _Fail("BAD_REQUEST: path is required")
    a = req["action"]
    if a == "create":
        fmt = req.get("format")
        if fmt is None:
            raise _Fail("BAD_REQUEST: create requires format")
        if _rs_extension(req["path"]) != fmt:
            raise _Fail("BAD_REQUEST: create path extension must match format")
    elif a == "view" and req.get("view") is None:
        raise _Fail("BAD_REQUEST: view requires view")
    elif a in ("get", "query") and not req.get("selector"):
        raise _Fail("BAD_REQUEST: get/query requires selector")
    elif a == "apply":
        _validate_operations(req.get("operations"))
    if a != "create" and req.get("format") is not None:
        raise _Fail("BAD_REQUEST: format is only valid for create")
    rid = req.get("requestId")
    if rid is not None:
        try:
            uuid.UUID(rid)
        except ValueError:
            raise _Fail("BAD_REQUEST: requestId must be a UUID")


def _serde_compact(v) -> str:
    """serde_json::to_vec(&Vec<Value>) (no preserve_order: object keys sorted)."""
    if isinstance(v, dict):
        return "{" + ",".join(json.dumps(k, ensure_ascii=False) + ":" + _serde_compact(v[k])
                              for k in sorted(v)) + "}"
    if isinstance(v, list):
        return "[" + ",".join(_serde_compact(x) for x in v) + "]"
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e21:
        return str(int(v))   # JSON.stringify sent it as an integer
    return json.dumps(v, ensure_ascii=False)


def _validate_operations(ops) -> None:
    if ops is None:
        raise _Fail("BAD_REQUEST: apply requires operations")
    if not ops or len(ops) > _MAX_OPS:
        raise _Fail(f"BAD_REQUEST: operations must contain 1..={_MAX_OPS} items")
    if len(_serde_compact(ops).encode("utf-8")) > _MAX_OPS_BYTES:
        raise _Fail(f"BAD_REQUEST: operations exceed {_MAX_OPS_BYTES} bytes")
    for i, op in enumerate(ops):
        if not isinstance(op, dict):
            raise _Fail(f"BAD_REQUEST: operation {i} must be an object")
        cmd = op.get("command")
        if not isinstance(cmd, str):
            raise _Fail(f"BAD_REQUEST: operation {i} requires command")
        if cmd not in _OP_COMMANDS:
            raise _Fail(f"BAD_REQUEST: operation {i} command `{cmd}` is not allowed")
        for key in sorted(op):                     # serde Map = BTreeMap: sorted iteration
            if key not in _OP_KEYS:
                raise _Fail(f"BAD_REQUEST: operation {i} key `{key}` is not allowed")
        if "props" in op and not isinstance(op["props"], dict):
            raise _Fail(f"BAD_REQUEST: operation {i} props must be an object")


# --- process execution (O:761-884) -----------------------------------------------------

def _exec(exe: str, args: list[str], stdin: bytes | None, timeout_ms: int) -> dict:
    try:
        p = subprocess.Popen([exe, *args], stdin=subprocess.PIPE if stdin is not None else
                             subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as e:
        raise _Fail(f"failed to execute OfficeCLI at {exe}: {_rs_io(e)}")
    bufs = {"out": b"", "err": b""}

    def pump(stream, key):
        bufs[key] = stream.read()
    ts = [threading.Thread(target=pump, args=(p.stdout, "out"), daemon=True),
          threading.Thread(target=pump, args=(p.stderr, "err"), daemon=True)]
    for t in ts:
        t.start()
    if stdin is not None:
        try:
            p.stdin.write(stdin)
            p.stdin.close()
        except OSError as e:
            raise _Fail(f"failed to write OfficeCLI batch input: {e}")
    timed_out = False
    try:
        p.wait(timeout=timeout_ms / 1000)
    except subprocess.TimeoutExpired:
        timed_out = True
        if _WIN:
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.kill()
        p.wait()
    for t in ts:
        t.join()
    p.stdout.close()
    p.stderr.close()
    rc = p.returncode
    if rc is None:
        rc = -1
    elif rc > 0x7FFFFFFF:
        rc -= 1 << 32
    out, err = bufs["out"], bufs["err"]
    return {"stdout": out[:_MAX_STDOUT].decode("utf-8", "replace"),
            "stderr": err[:_MAX_STDERR].decode("utf-8", "replace"),
            "stdoutTruncated": len(out) > _MAX_STDOUT, "stderrTruncated": len(err) > _MAX_STDERR,
            "exitCode": rc, "timedOut": timed_out, "cancelled": False}


def _ok(o: dict) -> bool:
    return not o["timedOut"] and not o["cancelled"] and o["exitCode"] == 0


def _validation(o: dict) -> dict:
    return {"ok": _ok(o), "exitCode": o["exitCode"], "timedOut": o["timedOut"],
            "cancelled": o["cancelled"], "stdout": o["stdout"], "stderr": o["stderr"]}


def _artifact(target: str):
    try:
        size = os.stat(target).st_size
    except OSError:
        return None
    return {"path": target, "kind": _rs_extension(target) or "", "sizeBytes": size}


def _result(o: dict, target: str, changed: list[str], validation) -> dict:
    vok = validation is None or validation["ok"]
    return {"ok": _ok(o) and vok, "exitCode": o["exitCode"], "stdout": o["stdout"],
            "stderr": o["stderr"], "stdoutTruncated": o["stdoutTruncated"],
            "stderrTruncated": o["stderrTruncated"], "timedOut": o["timedOut"],
            "cancelled": o["cancelled"], "changedPaths": changed, "validation": validation,
            "artifact": _artifact(target)}


def _macro_entries(path: str) -> list[tuple[str, bytes]]:
    """O:698-746: exact compressed payloads of ZIP entries whose name contains 'vba'."""
    try:
        data = Path(path).read_bytes()
    except OSError as e:
        raise _Fail(f"failed to read macro-enabled workbook: {_rs_io(e)}")
    le16 = lambda o: int.from_bytes(data[o:o + 2], "little")  # noqa: E731
    le32 = lambda o: int.from_bytes(data[o:o + 4], "little")  # noqa: E731
    out, cur = [], 0
    while cur + 46 <= len(data):
        if data[cur:cur + 4] != b"PK\x01\x02":
            cur += 1
            continue
        csize, nlen, xlen, clen, loff = le32(cur + 20), le16(cur + 28), le16(cur + 30), le16(cur + 32), le32(cur + 42)
        ns, ne = cur + 46, cur + 46 + nlen
        if ne > len(data):
            raise _Fail("invalid ZIP central directory")
        name = data[ns:ne].decode("utf-8", "replace")
        if "vba" in name.lower():
            if loff + 30 > len(data) or data[loff:loff + 4] != b"PK\x03\x04":
                raise _Fail(f"invalid ZIP local header for {name}")
            ds = loff + 30 + le16(loff + 26) + le16(loff + 28)
            de = ds + csize
            if de > len(data):
                raise _Fail(f"invalid ZIP payload for {name}")
            out.append((name, data[ds:de]))
        cur = ne + xlen + clen
    return sorted(out, key=lambda e: e[0])


def _rs_io(e: OSError) -> str:
    """Rust io::Error Display: OS message (FormatMessageW, trailing whitespace trimmed,
    period kept) + ` (os error N)`."""
    code = getattr(e, "winerror", None)
    if _WIN and code:
        import ctypes
        buf = ctypes.create_unicode_buffer(2048)
        n = ctypes.windll.kernel32.FormatMessageW(0x1000 | 0x200, None, code, 0, buf, 2048, None)
        return f"{buf.value[:n].rstrip()} (os error {code})"
    return f"{e.strerror} (os error {e.errno})"


def _copy(src: str, dst: str) -> None:
    """std::fs::copy: CopyFileExW on Windows, so a locked target fails with the same OS
    error code Rust reports (32), not the CRT's errno 13."""
    if _WIN:
        import ctypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        if not k32.CopyFileW(ctypes.c_wchar_p(src), ctypes.c_wchar_p(dst), False):
            code = ctypes.get_last_error()
            raise OSError(None, None, None, code)
        return
    shutil.copyfile(src, dst)


def _restore(backup: str, target: str) -> None:
    """O:686-690. Fails (backup left behind) while an OfficeCLI resident locks target."""
    try:
        _copy(backup, target)
    except OSError as e:
        raise _Fail(f"failed to restore office rollback copy: {_rs_io(e)}")
    try:
        os.remove(backup)
    except OSError as e:
        raise _Fail(f"failed to remove office rollback copy: {_rs_io(e)}")


def _office_run(root_path, req: dict, exe: str) -> dict:
    _validate_request(req)
    try:
        root = _canon(str(root_path))
    except OSError as e:
        raise _Fail(f"cannot canonicalize workspace root: {_rs_io(e)}")
    a = req["action"]
    target = _resolve_new(root, req["path"]) if a == "create" else _resolve_existing(root, req["path"])
    tmo = req.get("timeoutMs")
    tmo = min(max(int(tmo) if tmo is not None else _DEFAULT_TIMEOUT_MS, 1), _MAX_TIMEOUT_MS)
    if a == "create":
        o = _exec(exe, ["create", target, "--type", req["format"], "--minimal", "--json"], None, tmo)
        if not _ok(o):
            if os.path.exists(target):
                _try_remove(target)
            return _result(o, target, [], None)
        v = _validation(_exec(exe, ["validate", target, "--json"], None, tmo))
        if not v["ok"]:
            _try_remove(target)
            return _result(o, target, [], v)
        return _result(o, target, [req["path"]], v)
    if a == "apply":
        ops = req["operations"]
        backup = _join(_parent(target), f".{_file_name(target)}.llama-studio-backup-{uuid.uuid4()}")
        try:
            _copy(target, backup)
        except OSError as e:
            raise _Fail(f"failed to create office rollback copy: {_rs_io(e)}")
        macro = _macro_entries(target) if (_rs_extension(target) == "xlsm") else None
        o = _exec(exe, ["batch", target, "--stop-on-error", "--json"],
                  _serde_compact(ops).encode("utf-8"), tmo)
        if not _ok(o):
            _restore(backup, target)
            return _result(o, target, [], None)
        v = _validation(_exec(exe, ["validate", target, "--json"], None, tmo))
        if not v["ok"]:
            _restore(backup, target)
            return _result(o, target, [], v)
        if macro is not None and macro != _macro_entries(target):
            _restore(backup, target)
            raise _Fail("MACRO_CHANGED: VBA-related ZIP entries changed; original .xlsm restored")
        os.remove(backup)
        return _result(o, target, [req["path"]], v)
    cmd = {"view": "view", "get": "get", "query": "query", "validate": "validate"}[a]
    args = [cmd, target]
    if a == "view":
        args.append(req["view"])
    elif a in ("get", "query"):
        args.append(req["selector"])
    args.append("--json")
    o = _exec(exe, args, None, tmo)
    return _result(o, target, [], _validation(o) if a == "validate" else None)


def _try_remove(p: str) -> None:
    try:
        os.remove(p)
    except OSError:
        pass


def office_http(root, payload: dict) -> tuple[int, object]:
    """POST /api/office/run (W: route + ws_json): (200, OfficeResult dict) or (status, text)."""
    try:
        req = _serde_request(payload)
    except _BadBody as e:
        return 400, f"Invalid JSON body: {e}"
    try:
        exe = officecli_candidate()                                     # O:319-334
        if exe is None:
            raise _Fail("OFFICECLI_UNAVAILABLE: run `npm run office:vendor` before using office_document")
        if not os.path.isfile(exe):
            raise _Fail("OFFICECLI_UNAVAILABLE: configured path is not a file")
        return 200, _office_run(root, req, exe)
    except _Fail as e:
        return 500, str(e)


def office_document(ws, args: dict) -> str:
    """Tool body, exactly what Bionic hands the model (T: office_document.execute ->
    runBuiltinTool; content only -- ChatContext.tsx:859 uses out.content verbatim)."""
    action = args.get("action") if isinstance(args.get("action"), str) else ""
    path = args.get("path") if isinstance(args.get("path"), str) else ""
    if not action or not path:
        return "office_document requires `action` and `path`."
    payload = dict(args)
    payload["action"], payload["path"] = action, path
    payload["requestId"] = str(uuid.uuid4())
    status, body = office_http(ws.root, payload)
    if status != 200:
        return f"Builtin tool error (backend unavailable?): {body}"
    return json.dumps(body, indent=2, ensure_ascii=False)


def office_close(path) -> None:
    """Flush + release an OfficeCLI resident holding `path` (create leaves one running).
    Needed before a non-OfficeCLI reader (python-docx) looks at the file. Not a tool."""
    exe = officecli_candidate()
    if not exe or not os.path.isfile(exe) or not Path(path).exists():
        return
    # Residents are keyed by the exact path string they were opened with; office.rs hands
    # OfficeCLI canonical (on Windows \\?\-prefixed) paths, so close that form first.
    for form in dict.fromkeys([_canon(str(path)), str(path)]):
        try:
            subprocess.run([exe, "close", form], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL, timeout=30)
        except (OSError, subprocess.TimeoutExpired):
            return
    time.sleep(0.3)


def docx_text(path) -> str:
    """Body text of a .docx in document order: paragraphs one per line, table rows as
    `cell | cell` lines. Used by the doc_make DOCX grader."""
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    d = docx.Document(str(path))
    lines = []
    for el in d.element.body.iterchildren():
        tag = el.tag.rsplit("}", 1)[-1]
        if tag == "p":
            lines.append(Paragraph(el, d).text)
        elif tag == "tbl":
            for row in Table(el, d).rows:
                lines.append(" | ".join(c.text for c in row.cells))
    return "\n".join(lines)
