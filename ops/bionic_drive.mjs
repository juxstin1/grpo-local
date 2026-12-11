// Drive Bionic's real chat UI headless, like a person typing, and save each conversation.
//   node ops/bionic_drive.mjs <scenarios.json> [--only name1,name2]
// scenarios.json: [{"name": "reverb", "turns": ["can you build a reverb plugin", "continue"]}, ...]
// Needs the Bionic backend up on 127.0.0.1:8099 with the model started. Opens the UI in a hidden Edge
// window with its own profile (runs/bionic-headless-profile), so the user's own chats are never touched;
// same UI code and agent loop as the app. Output: data/bionic-real/probe/<stamp>-<name>.{json,md}.
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = join(HERE, "..");
const PORT = 9333;
const EDGE = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const PROFILE = join(ROOT, "runs", "bionic-headless-profile");
const OUT = join(ROOT, "data", "bionic-real", "probe");
const TURN_TIMEOUT_MS = 15 * 60 * 1000;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let APPROVALS = [];                                      // tool-approval prompts seen in the current scenario

async function devtools() {
  try { return await (await fetch(`http://127.0.0.1:${PORT}/json`)).json(); } catch { return null; }
}

async function ensureBrowser() {
  if (await devtools()) return;
  mkdirSync(PROFILE, { recursive: true });
  spawn(EDGE, ["--headless=new", `--remote-debugging-port=${PORT}`, "--remote-debugging-address=127.0.0.1",
    `--user-data-dir=${PROFILE}`, "--no-first-run", "--window-size=1400,1000", "http://127.0.0.1:8099/"],
    { detached: true, stdio: "ignore" }).unref();
  for (let i = 0; i < 60 && !(await devtools()); i++) await sleep(500);
}

class Page {
  static async open() {
    const pages = (await devtools()) || [];
    const p = pages.find((x) => x.type === "page" && x.url.includes("127.0.0.1:8099"));
    if (!p) throw new Error("Bionic page not found in headless Edge");
    const page = new Page(p.webSocketDebuggerUrl);
    await page.ready;
    return page;
  }
  constructor(url) {
    this.n = 0; this.wait = new Map();
    this.ws = new WebSocket(url);
    this.ready = new Promise((ok) => (this.ws.onopen = ok));
    this.ws.onmessage = (m) => { const j = JSON.parse(m.data); const w = this.wait.get(j.id); if (w) { this.wait.delete(j.id); w(j); } };
  }
  send(method, params = {}) {
    const id = ++this.n;
    this.ws.send(JSON.stringify({ id, method, params }));
    return new Promise((ok) => this.wait.set(id, ok));
  }
  async eval(expression) {
    const j = await this.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    const r = j.result?.result;
    if (!r || r.subtype === "error" || j.result?.exceptionDetails) throw new Error(JSON.stringify(j.result).slice(0, 400));
    return r.value;
  }
}

const DAG = `(async () => { const db = await new Promise(ok => { const r = indexedDB.open("keyval-store"); r.onsuccess = () => ok(r.result); });
  const v = await new Promise(ok => { const q = db.transaction("keyval").objectStore("keyval").get("llamastudio-dag"); q.onsuccess = () => ok(q.result); });
  db.close(); return JSON.stringify(v || {}); })()`;

async function readDag(page) { return JSON.parse(await page.eval(DAG)); }

function chain(dag, sessionId) {
  const byId = new Map((dag.entries || []).map((e) => [e.id, e]));
  const s = (dag.sessions || []).find((x) => x.id === sessionId);
  const out = [];
  for (let id = s?.headEntryId; id && byId.has(id); id = byId.get(id).previousId) out.push(byId.get(id).data);
  return { session: s, messages: out.reverse() };
}

async function newChat(page) {
  await page.eval(`(() => { const b = document.querySelector('button[title="New chat"]'); if (!b) throw new Error("no New chat button"); b.click(); return true; })()`);
  await sleep(800);
}

const userCount = (dag, sid) => (sid ? chain(dag, sid).messages.filter((m) => m.role === "user").length : 0);

async function say(page, text, sid) {
  const dag0 = await readDag(page);
  const before = dag0.sessions?.map((s) => s.id) || [];
  const users0 = userCount(dag0, sid);
  await page.eval(`(() => { const t = document.querySelector('textarea[placeholder^="Message"]'); if (!t) throw new Error("no composer"); t.focus(); return true; })()`);
  await page.send("Input.insertText", { text });
  await sleep(200);
  for (const type of ["keyDown", "keyUp"]) {
    await page.send("Input.dispatchKeyEvent", { type, key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, nativeVirtualKeyCode: 13 });
  }
  const t0 = Date.now();
  await sleep(1500);
  while (Date.now() - t0 < TURN_TIMEOUT_MS) {
    // A person at the keyboard approves tool prompts; each prompt is logged as a finding.
    const asked = await page.eval(`(() => { const d = document.querySelector('[role="dialog"],[role="alertdialog"]');
      if (!d) return null; const txt = d.innerText.slice(0, 300);
      // a person says yes to work inside the chat's own folder and no to anything reaching outside it
      const outside = /(^|[\\s"'=])(\\/c\\/|[A-Za-z]:[\\\\\\/])(?!Users[\\\\\\/]juxxs[\\\\\\/]agent-probe)|\\.\\.[\\\\\\/]|~\\//i.test(d.innerText);
      const want = outside ? "Don't allow" : "Allow";
      const b = [...d.querySelectorAll("button")].find(b => b.innerText.trim() === want);
      if (!b) return null; b.click(); return want + ": " + txt; })()`);
    if (asked) { APPROVALS.push({ turn: text, prompt: asked }); console.log(`  approval prompt -> ${asked.replace(/\n/g, " | ").slice(0, 170)}`); }
    const dag = await readDag(page);
    // the session that holds this turn: the newest-updated one
    const s = sid ? (dag.sessions || []).find((x) => x.id === sid)
      : [...(dag.sessions || [])].sort((a, b) => (b.updatedAt || 0) - (a.updatedAt || 0))[0];
    if (s) {
      const { messages } = chain(dag, s.id);
      const lastUser = messages.map((m) => m.role).lastIndexOf("user");
      const tail = messages.slice(lastUser + 1);
      // only once THIS message is in the chat (one more user turn than before) and its reply ended
      const users = messages.filter((m) => m.role === "user").length;
      if (users > users0 && tail.some((m) => (m.trace || []).some((e) => e.kind === "turn_end"))) {
        return { sessionId: s.id, isNew: !before.includes(s.id), secs: Math.round((Date.now() - t0) / 1000) };
      }
    }
    await sleep(2000);
  }
  throw new Error(`turn timed out after ${TURN_TIMEOUT_MS / 1000}s: ${text.slice(0, 60)}`);
}

const clip = (s, n) => (s && s.length > n ? s.slice(0, n) + ` …[+${s.length - n}]` : s || "");
function md(name, messages) {
  const L = [`# ${name}`, ""];
  for (const m of messages) {
    const text = (m.parts || []).filter((p) => p.type === "text").map((p) => p.text).join("");
    L.push(`### ${m.role}${m.stats ? ` · ${m.stats.predictedTokens} tok` : ""}`);
    if (m.reasoning) L.push(`> thinking: ${clip(m.reasoning, 1500).replace(/\n/g, "\n> ")}`);
    if (text) L.push(text);
    for (const c of m.toolCalls || []) {
      L.push(`**${c.name}** \`${clip(c.args, 600)}\``);
      L.push("```\n" + clip(String(c.result ?? ""), 1200) + "\n```");
    }
    L.push("");
  }
  return L.join("\n");
}

const [, , file, flag, only] = process.argv;
const scenarios = JSON.parse(readFileSync(file, "utf8")).filter((s) => flag !== "--only" || only.split(",").includes(s.name));
await ensureBrowser();
await sleep(3000);
const page = await Page.open();
mkdirSync(OUT, { recursive: true });
const stamp = new Date().toISOString().replace(/[-:]/g, "").slice(0, 13);
// Each chat works in its own fresh folder (with the workspace skills copied in), so one chat's
// files never leak into the next. Bionic's project is switched for the run and restored after.
const PROBE_ROOT = "C:\\Users\\juxxs\\agent-probe";
const HOME_PROJECT = "C:\\Users\\juxxs\\agent-work";
async function openProject(path) {
  const r = await fetch("http://127.0.0.1:8099/api/projects/open", { method: "POST",
    headers: { "content-type": "application/json" }, body: JSON.stringify({ path }) });
  if (!r.ok) throw new Error(`projects/open ${path}: ${r.status}`);
}
const { cpSync } = await import("node:fs");
process.on("exit", () => {});                            // restore happens explicitly below
for (const sc of scenarios) {
  const dir = join(PROBE_ROOT, `${stamp}-${sc.name}`);
  mkdirSync(dir, { recursive: true });
  if (existsSync(join(HOME_PROJECT, "skills"))) cpSync(join(HOME_PROJECT, "skills"), join(dir, "skills"), { recursive: true });
  for (const [rel, text] of Object.entries(sc.files || {})) {      // seed the folder (messy dirs, buggy code)
    mkdirSync(dirname(join(dir, rel)), { recursive: true });
    writeFileSync(join(dir, rel), text);
  }
  await openProject(dir);
  await page.eval("location.reload(); true").catch(() => {});
  await sleep(4000);
  // switching project restarts Bionic's model server; typing before it is up gives "Failed to fetch"
  for (let i = 0; i < 180; i++) {
    try { if ((await (await fetch("http://127.0.0.1:8080/health")).json()).status === "ok") break; } catch {}
    await sleep(1000);
  }
  await sleep(2000);
  await newChat(page);
  APPROVALS = [];
  let sid = null;
  const timings = [];
  try {
    for (const turn of sc.turns) {
      const r = await say(page, turn, sid);
      sid = r.sessionId; timings.push(r.secs);
      console.log(`[${sc.name}] "${clip(turn, 50)}" -> ${r.secs}s`);
    }
  } catch (e) {
    console.log(`[${sc.name}] ERROR ${e.message}`);
  }
  if (sid) {
    const { session, messages } = chain(await readDag(page), sid);
    const base = join(OUT, `${stamp}-${sc.name}`);
    writeFileSync(base + ".json", JSON.stringify({ scenario: sc, timings, approvals: APPROVALS, session, messages }, null, 1));
    writeFileSync(base + ".md", md(sc.name, messages) +
      (APPROVALS.length ? `\n## Approval prompts (${APPROVALS.length})\n` + APPROVALS.map((a) => `- ${a.prompt.replace(/\n/g, " | ")}`).join("\n") + "\n" : ""));
    console.log(`[${sc.name}] saved ${base}.md (${messages.length} msgs)`);
  }
}
await openProject(HOME_PROJECT).catch((e) => console.log("WARN could not restore project:", e.message));
console.log(`project restored to ${HOME_PROJECT}`);
page.ws.close();
process.exit(0);
