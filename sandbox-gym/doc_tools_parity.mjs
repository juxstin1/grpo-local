// Runs Bionic's OWN builtinTools.ts (office_document, make_pdf) for doc_tools_parity.py.
// Bundles $BIONIC_DIR/src/lib/builtinTools.ts with Bionic's esbuild into a temp dir (nothing
// from Bionic is copied into grpo-local) and drives each tool's execute() through
// runBuiltinTool with a stubbed fetch:
//   node doc_tools_parity.mjs specs   <out.json>
//   node doc_tools_parity.mjs collect <cases.json> <out.json>            -> [{fetched, url, body, content}]
//   node doc_tools_parity.mjs finish  <cases.json> <responses.json> <out.json> -> [content]
// `responses` are what the console answered ({status, text} or null when TS never called it).
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const BIONIC = process.env.BIONIC_DIR || "C:/Users/juxxs/bionic/llama-studio";
const require = createRequire(path.join(BIONIC, "package.json"));
const esbuild = require("esbuild");

const outDir = fs.mkdtempSync(path.join(os.tmpdir(), "bionic-doctools-"));
const outfile = path.join(outDir, "builtinTools.mjs");
await esbuild.build({
  entryPoints: [path.join(BIONIC, "src/lib/builtinTools.ts")],
  bundle: true,
  platform: "node",
  format: "esm",
  outfile,
  alias: { "@": path.join(BIONIC, "src") },
  logLevel: "error",
});
const mod = await import(pathToFileURL(outfile).href);

const [mode, a, b, c] = process.argv.slice(2);
const NAMES = ["office_document", "make_pdf"];

if (mode === "specs") {
  const specs = mod.builtinToolsAsOpenAI().filter((t) => NAMES.includes(t.function.name));
  fs.writeFileSync(a, JSON.stringify(specs));
  process.exit(0);
}

const cases = JSON.parse(fs.readFileSync(a, "utf8"));
const responses = mode === "finish" ? JSON.parse(fs.readFileSync(b, "utf8")) : null;
const out = [];
for (let i = 0; i < cases.length; i++) {
  const rec = { fetched: false, url: null, body: null };
  globalThis.fetch = async (url, init) => {
    rec.fetched = true;
    rec.url = String(url);
    rec.body = init?.body ?? null;
    const r = responses ? responses[i] : { status: 200, text: "{}" };
    const ct = r.status === 200 ? "application/json; charset=utf-8" : "text/plain; charset=utf-8";
    return new Response(r.text, { status: r.status, headers: { "content-type": ct } });
  };
  const res = await mod.runBuiltinTool(cases[i].tool, cases[i].args);
  out.push(mode === "finish" ? res.content : { ...rec, content: res.content });
}
fs.writeFileSync(mode === "finish" ? c : b, JSON.stringify(out));
