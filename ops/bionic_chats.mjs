// Export every Bionic (Llama Studio) conversation, in order, from the live app over the DevTools protocol.
//   node ops/bionic_chats.mjs [port=9229]     (start the app with ops/bionic_cdp.ps1 first)
// Source: IndexedDB keyval-store / "llamastudio-dag" = {entries: [{id, previousId, data: message}], sessions:
// [{id, title, headEntryId, modelPath, systemPrompt, params, createdAt, updatedAt}]}. A session's messages are
// its head entry walked back through previousId, then reversed.
// Output (overwritten each run, read-only copy of the app's data):
//   data/bionic-real/chats/<created>-<id8>.json   full session + ordered messages (parts, trace, stats)
//   data/bionic-real/chats/<created>-<id8>.md     readable transcript (tool calls, results, thinking)
//   data/bionic-real/chats/index.jsonl            one line per session, oldest first
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const port = process.argv[2] || "9229";
const OUT = join(dirname(fileURLToPath(import.meta.url)), "..", "data", "bionic-real", "chats");

const EXPR = `(async () => { const db = await new Promise((ok, no) => { const r = indexedDB.open("keyval-store");
  r.onsuccess = () => ok(r.result); r.onerror = () => no(r.error); });
  const v = await new Promise(ok => { const q = db.transaction("keyval").objectStore("keyval").get("llamastudio-dag");
  q.onsuccess = () => ok(q.result); }); db.close(); return JSON.stringify(v || {}); })()`;

async function readDag() {
  const pages = await (await fetch(`http://127.0.0.1:${port}/json`)).json();
  const page = pages.find((p) => p.type === "page" && p.url.includes("127.0.0.1:8099"));
  if (!page) throw new Error("Bionic page not found on DevTools port " + port + " (run ops/bionic_cdp.ps1)");
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  return await new Promise((ok, no) => {
    ws.onopen = () => ws.send(JSON.stringify({ id: 1, method: "Runtime.evaluate",
      params: { expression: EXPR, awaitPromise: true, returnByValue: true } }));
    ws.onmessage = (m) => { const j = JSON.parse(m.data); if (j.id !== 1) return; ws.close();
      const r = j.result?.result; if (!r || r.subtype === "error") return no(new Error(JSON.stringify(j.result)));
      ok(JSON.parse(r.value)); };
    ws.onerror = (e) => no(e);
  });
}

function chain(byId, head) {
  const out = [], seen = new Set();
  for (let id = head; id && byId.has(id) && !seen.has(id); id = byId.get(id).previousId) {
    seen.add(id); out.push(byId.get(id).data);
  }
  return out.reverse();
}

const iso = (ms) => (ms ? new Date(ms).toISOString() : "");
const clip = (s, n) => (s && s.length > n ? s.slice(0, n) + ` …[+${s.length - n} chars]` : s || "");

function partMd(p) {
  if (p.type === "text") return p.text;
  if (p.type === "reasoning" || p.type === "thinking") return `> **thinking:** ${clip(p.text, 4000).replace(/\n/g, "\n> ")}`;
  return "```json\n" + clip(JSON.stringify(p, null, 1), 4000) + "\n```";
}

function msgMd(m) {
  const lines = [`### ${m.role} · ${iso(m.createdAt)}${m.stats ? ` · ${m.stats.predictedTokens} tok @ ${m.stats.tokensPerSec} tok/s` : ""}`];
  if (m.reasoning) lines.push(`> **thinking:** ${clip(m.reasoning, 4000).replace(/\n/g, "\n> ")}`);
  for (const p of m.parts || []) lines.push(partMd(p));
  for (const c of m.toolCalls || []) {
    lines.push(`**tool ${c.name}** ${clip(typeof c.args === "string" ? c.args : JSON.stringify(c.args), 1500)}`);
    if (c.result !== undefined) lines.push("```\n" + clip(typeof c.result === "string" ? c.result : JSON.stringify(c.result), 3000) + "\n```");
  }
  return lines.join("\n\n");
}

const dag = await readDag();
const byId = new Map((dag.entries || []).map((e) => [e.id, e]));
const sessions = [...(dag.sessions || [])].sort((a, b) => (a.createdAt || 0) - (b.createdAt || 0));
mkdirSync(OUT, { recursive: true });
const index = [];
for (const s of sessions) {
  const messages = chain(byId, s.headEntryId);
  const stem = `${iso(s.createdAt).replace(/[-:]/g, "").slice(0, 15)}-${s.id.slice(0, 8)}`;
  writeFileSync(join(OUT, stem + ".json"), JSON.stringify({ ...s, messages }, null, 1));
  const head = [`# ${s.title || "(untitled)"}`, `- created ${iso(s.createdAt)} · updated ${iso(s.updatedAt)}`,
    `- model ${s.modelPath}`, `- ${messages.length} messages`, ""];
  writeFileSync(join(OUT, stem + ".md"), head.join("\n") + messages.map(msgMd).join("\n\n---\n\n") + "\n");
  index.push({ file: stem, id: s.id, title: s.title, created: iso(s.createdAt), updated: iso(s.updatedAt),
    model: (s.modelPath || "").split(/[\\/]/).pop(), messages: messages.length,
    user_turns: messages.filter((m) => m.role === "user").length });
}
writeFileSync(join(OUT, "index.jsonl"), index.map((r) => JSON.stringify(r)).join("\n") + "\n");
console.log(`exported ${sessions.length} sessions, ${byId.size} entries -> ${OUT}`);
for (const r of index.slice(-5)) console.log(`  ${r.created}  ${r.messages} msgs  ${r.model}  ${r.title}`);
