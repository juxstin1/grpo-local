"""Build one Q4_K_M GGUF for a (size, arm): locate/download base, merge the LoRA (if any),
convert to GGUF, quantize, verify, write .sha256 + manifest. Same code locally and on a pod.

  python q4/build_q4.py --size 0.8b --arm base
  python q4/build_q4.py --size 0.8b --arm sft
  python q4/build_q4.py compare q4/out/0.8b-base.Q4_K_M.gguf q4/out/0.8b-sft.Q4_K_M.gguf

Base arms run the identical pipeline with the merge step skipped (the snapshot is converted as
is), so the only difference between arms is the adapter. LoRA cannot be shipped as a separate
GGUF adapter: llama.cpp's convert_lora_to_gguf.py fails on Qwen3.5 linear-attention layers.

CPU only. Locally the quantizer is Bionic's own llama-quantize (build 8683) copied to
q4/tools/win with only CPU DLLs, so it cannot touch a GPU. The converter is llama.cpp b10034
(~/llama.cpp-source, 505b1ed): b8665 does not recognize the current Qwen3.5 tokenizer hash. It
writes pre-tokenizer "qwen35", the same tag as LM Studio's Qwen3.5 GGUFs that Bionic already
loads. On a pod, pass --llama-cpp and --quantize-exe (q4/pod_setup.sh pins the same commits).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRPO = HERE.parent
GiB = 1024 ** 3
QTYPE, QTYPE_ID = "Q4_K_M", 15          # llama_ftype LLAMA_FTYPE_MOSTLY_Q4_K_M
MODELS = {"0.8b": "Qwen/Qwen3.5-0.8B", "4b": "Qwen/Qwen3.5-4B", "9b": "Qwen/Qwen3.5-9B"}
ARMS = {"0.8b": ("base", "sft"), "4b": ("base", "r3", "r3sft"), "9b": ("base", "sft")}
ADAPTERS = {  # relative to --adapters-root
    ("0.8b", "sft"): "adapters-sft-1008/lora-Qwen3.5-0.8B-sft-hosted-distil-1007",
    ("4b", "r3"): "lora-Qwen3.5-4B-sft-r3",
    ("4b", "r3sft"): "adapters-sft-1008/lora-Qwen3.5-4B-sft-hosted-distil-1007",
    ("9b", "sft"): "adapters-sft-1008/lora-Qwen3.5-9B-sft-hosted-distil-1007",
}
WIN_LLAMA_CPP = Path.home() / "llama.cpp-source"
SNAPSHOT_PATTERNS = ["*.safetensors", "*.json", "*.jinja", "*.txt", "tokenizer*"]


def log(msg: str) -> None:
    print(f"[q4] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def dir_bytes(path: Path, pattern: str = "*") -> int:
    return sum(p.stat().st_size for p in path.rglob(pattern) if p.is_file())


# --- base -------------------------------------------------------------------------------
def base_size_and_snapshot(repo: str) -> tuple[int, Path | None]:
    """(safetensors bytes, cached snapshot dir or None) without downloading weights."""
    from huggingface_hub import HfApi, try_to_load_from_cache
    info = HfApi().model_info(repo, files_metadata=True)
    files = [s for s in (info.siblings or []) if s.rfilename.endswith(".safetensors")]
    total = sum(s.size or 0 for s in files)
    cached = [try_to_load_from_cache(repo, s.rfilename) for s in files]
    if files and all(isinstance(c, str) for c in cached):
        return total, Path(cached[0]).parent
    return total, None


def fetch_base(repo: str) -> Path:
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo, allow_patterns=SNAPSHOT_PATTERNS))


def _needed(f: Path) -> bool:
    return (f.suffix in (".safetensors", ".json", ".jinja", ".txt") or f.name.startswith("tokenizer")) \
        and f.name != "README.md"


def stage(snapshot: Path, dst: Path, weights: bool) -> None:
    """Copy the files a build reads (config, tokenizer, template; weights hard-linked when
    weights=True) into a clean dir. HF caches can hold unreadable links (WinError 1920 on
    README.md); extras are skipped, a needed file that cannot be read aborts."""
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for f in snapshot.iterdir():
        if not _needed(f):
            log(f"skip {f.name}")
            continue
        if f.suffix == ".safetensors" and not weights:
            continue
        src = f.resolve()
        try:
            if f.suffix == ".safetensors":
                try:
                    os.link(src, dst / f.name)
                except OSError:
                    shutil.copyfile(src, dst / f.name)
            else:
                shutil.copyfile(src, dst / f.name)
        except OSError as e:
            raise SystemExit(f"[q4] cannot read required base file {f.name}: {e}")


# --- disk -------------------------------------------------------------------------------
def check_disk(base_bytes: int, cached: bool, has_adapter: bool, work: Path, out: Path,
               hf_home: Path) -> dict:
    """Fail before starting if any drive lacks room. Peak per drive: download (if missing)
    + merged copy (adapter arms) + bf16 GGUF + Q4 output + 2 GiB margin."""
    need: dict[str, int] = {}
    where: dict[int, str] = {}

    def add(path: Path, n: int) -> None:
        p = path.resolve()
        while not p.exists():                # first existing ancestor decides the drive/mount
            p = p.parent
        dev = os.stat(p).st_dev
        anchor = where.setdefault(dev, str(p))
        need[anchor] = need.get(anchor, 0) + n

    if not cached:
        add(hf_home, base_bytes)
    if has_adapter:
        add(work, base_bytes)
    add(work, base_bytes)                    # bf16 GGUF ~ text weights (vision tower dropped)
    add(out, int(base_bytes * 0.35))         # Q4_K_M ~ 0.3x bf16
    report = {}
    for anchor, n in need.items():
        n += 2 * GiB
        free = shutil.disk_usage(anchor).free
        report[anchor] = {"need_gb": round(n / GiB, 1), "free_gb": round(free / GiB, 1)}
        if free < n:
            raise SystemExit(f"[q4] not enough disk on {anchor}: need {n / GiB:.1f} GB, "
                             f"free {free / GiB:.1f} GB. Free space or pass --work/--out elsewhere.")
    return report


# --- merge ------------------------------------------------------------------------------
def load_lora(adapter: Path, repo: str) -> tuple[dict, float, dict]:
    from safetensors.torch import load_file
    cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if cfg.get("peft_type") != "LORA" or cfg.get("use_dora") or cfg.get("modules_to_save"):
        raise SystemExit(f"[q4] unsupported adapter config: {cfg}")
    if cfg.get("base_model_name_or_path") != repo:
        raise SystemExit(f"[q4] adapter base {cfg.get('base_model_name_or_path')} != {repo}")
    r, alpha = cfg["r"], cfg["lora_alpha"]
    scale = alpha / (r ** 0.5) if cfg.get("use_rslora") else alpha / r
    tensors = load_file(str(adapter / "adapter_model.safetensors"))
    pairs: dict[str, dict] = {}
    for k, t in tensors.items():
        if not k.startswith("base_model.model."):
            raise SystemExit(f"[q4] unexpected adapter key {k}")
        mod, kind = k[len("base_model.model."):].rsplit(".lora_", 1)
        if kind not in ("A.weight", "B.weight"):
            raise SystemExit(f"[q4] unexpected adapter tensor {k}")
        pairs.setdefault(mod + ".weight", {})[kind[0]] = t
    bad = [m for m, p in pairs.items() if set(p) != {"A", "B"}]
    if bad:
        raise SystemExit(f"[q4] incomplete LoRA pairs: {bad[:3]}")
    return pairs, scale, cfg


def merge(snapshot: Path, adapter: Path, repo: str, dst: Path) -> dict:
    """W' = W + scale * B @ A, shard by shard (peak RAM ~ one shard). Every LoRA pair must
    land on exactly one base weight with matching shape, or the build aborts."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    pairs, scale, cfg = load_lora(adapter, repo)
    stage(snapshot, dst, weights=False)      # config, tokenizer, template, index
    done = set()
    for shard in sorted(snapshot.glob("*.safetensors")):
        out = {}
        with safe_open(str(shard), "pt") as f:
            meta = f.metadata() or {}
            for k in f.keys():
                w = f.get_tensor(k)
                if k in pairs:
                    a, b = pairs[k]["A"].float(), pairs[k]["B"].float()
                    if (b.shape[0], a.shape[1]) != tuple(w.shape):
                        raise SystemExit(f"[q4] shape mismatch on {k}: W{tuple(w.shape)} "
                                         f"B{tuple(b.shape)} A{tuple(a.shape)}")
                    w = (w.float() + scale * (b @ a)).to(w.dtype)
                    done.add(k)
                out[k] = w.contiguous()
        save_file(out, str(dst / shard.name), metadata={"format": "pt", **meta})
        del out
    missing = set(pairs) - done
    if missing:
        raise SystemExit(f"[q4] {len(missing)} LoRA pairs matched no base weight, e.g. {sorted(missing)[:3]}")
    return {"adapter": str(adapter), "adapter_sha256": sha256(adapter / "adapter_model.safetensors"),
            "scale": scale, "r": cfg["r"], "alpha": cfg["lora_alpha"], "merged_weights": len(done)}


def verify_merge(repo: str, snapshot: Path, adapter: Path, merged: Path) -> dict:
    """CPU check: logits of base+PEFT vs the merged weights on a fixed prompt. The merged
    model must sit much closer to PEFT than the base does (bf16 rounding is the only gap)."""
    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    try:
        from transformers import Qwen3_5ForConditionalGeneration as Cls
    except ImportError:
        from transformers import AutoModelForCausalLM as Cls
    tok = AutoTokenizer.from_pretrained(str(snapshot))
    ids = tok("Read facts.md first. The quarterly figure in the report was revised to",
              return_tensors="pt").input_ids
    with torch.no_grad():
        model = Cls.from_pretrained(str(snapshot), torch_dtype=torch.float32, low_cpu_mem_usage=True)
        model = PeftModel.from_pretrained(model, str(adapter)).eval()
        peft_logits = model(input_ids=ids).logits.float()
        with model.disable_adapter():
            base_logits = model(input_ids=ids).logits.float()
        del model
        merged_model = Cls.from_pretrained(str(merged), torch_dtype=torch.float32, low_cpu_mem_usage=True).eval()
        merged_logits = merged_model(input_ids=ids).logits.float()
        del merged_model
    d_merged = (merged_logits - peft_logits).abs().max().item()
    d_base = (base_logits - peft_logits).abs().max().item()
    agree = (merged_logits.argmax(-1) == peft_logits.argmax(-1)).float().mean().item()
    res = {"max_abs_merged_vs_peft": round(d_merged, 4), "max_abs_base_vs_peft": round(d_base, 4),
           "argmax_agree": round(agree, 4)}
    if not (d_merged < 0.25 * d_base and agree >= 0.9):
        raise SystemExit(f"[q4] merge verification failed: {res}")
    return res


# --- convert / quantize -----------------------------------------------------------------
def convert(src: Path, out: Path, llama_cpp: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(llama_cpp / "gguf-py") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    # --no-mtp: b10034 bundles Qwen3.5's multi-token-prediction head as an extra block by default;
    # Bionic's llama-server (b8683) reads it as a 25th layer and fails ("missing tensor
    # blk.N.ssm_conv1d.weight"). LM Studio's Qwen3.5 GGUFs carry no MTP head either.
    cmd = [sys.executable, str(llama_cpp / "convert_hf_to_gguf.py"), str(src),
           "--outtype", "bf16", "--outfile", str(out), "--no-mtp"]
    if subprocess.run(cmd, cwd=llama_cpp, env=env).returncode or not out.exists():
        raise SystemExit("[q4] convert_hf_to_gguf.py failed")


def quantize(exe: Path, src: Path, out: Path) -> None:
    if subprocess.run([str(exe), str(src), str(out), QTYPE]).returncode or not out.exists():
        raise SystemExit("[q4] llama-quantize failed")


def gguf_summary(path: Path, llama_cpp: Path) -> dict:
    sys.path.insert(0, str(llama_cpp / "gguf-py"))
    from gguf import GGUFReader
    r = GGUFReader(str(path))

    def field(name):
        f = r.fields.get(name)
        if f is None:
            return None
        v = f.parts[f.data[0]]
        return bytes(v).decode("utf-8", "replace") if f.types and f.types[0].name == "STRING" else v.tolist()[0]
    arch = field("general.architecture")
    blocks = {int(t.name.split(".")[1]) for t in r.tensors if t.name.startswith("blk.")}
    return {"arch": arch, "file_type": field("general.file_type"),
            "tensors": len(r.tensors), "has_chat_template": "tokenizer.chat_template" in r.fields,
            "block_count": field(f"{arch}.block_count"), "blk_max": max(blocks) if blocks else None}


def tool_versions(llama_cpp: Path, exe: Path) -> dict:
    def git(*a):
        p = subprocess.run(["git", "-C", str(llama_cpp), *a], capture_output=True, text=True)
        return p.stdout.strip()
    # llama-quantize has no --version (it prints usage), so pin the binary by hash
    return {"converter_commit": git("rev-parse", "HEAD"), "converter_describe": git("describe", "--tags"),
            "quantize_exe": str(exe), "quantize_sha256": sha256(exe), "python": platform.python_version()}


def default_quantize_exe(llama_cpp: Path) -> Path:
    if os.environ.get("LLAMA_QUANTIZE"):
        return Path(os.environ["LLAMA_QUANTIZE"])
    if os.name == "nt":
        return HERE / "tools/win/llama-quantize.exe"
    found = shutil.which("llama-quantize")
    return Path(found) if found else llama_cpp / "build/bin/llama-quantize"


# --- main -------------------------------------------------------------------------------
def build(a) -> None:
    repo = MODELS[a.size]
    if a.arm not in ARMS[a.size]:
        raise SystemExit(f"[q4] arms for {a.size}: {ARMS[a.size]}")
    adapter = Path(a.adapters_root) / ADAPTERS[(a.size, a.arm)] if (a.size, a.arm) in ADAPTERS else None
    if adapter and not (adapter / "adapter_model.safetensors").is_file():
        raise SystemExit(f"[q4] adapter not found: {adapter}")
    llama_cpp = Path(a.llama_cpp)
    exe = Path(a.quantize_exe) if a.quantize_exe else default_quantize_exe(llama_cpp)
    for p in (llama_cpp / "convert_hf_to_gguf.py", exe):
        if not p.exists():
            raise SystemExit(f"[q4] missing tool: {p}")
    work, out = Path(a.work), Path(a.out)
    work.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    name = f"{a.size}-{a.arm}.{QTYPE}"
    final = out / f"{name}.gguf"
    t0, times = time.time(), {}

    base_bytes, snapshot = base_size_and_snapshot(repo)
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    disk = check_disk(base_bytes, snapshot is not None, adapter is not None, work, out, hf_home)
    log(f"{name}: base {repo} {base_bytes / GiB:.1f} GiB, cached={snapshot is not None}, disk {disk}")

    t = time.time()
    snapshot = fetch_base(repo)              # no-op when cached; also ensures config/tokenizer/template
    times["base_s"] = round(time.time() - t, 1)

    src, merge_info, verify_info = snapshot, None, None
    merged_dir = work / f"{a.size}-{a.arm}-merged"
    if adapter:
        t = time.time()
        log(f"merging {adapter.name}")
        merge_info = merge(snapshot, adapter, repo, merged_dir)
        times["merge_s"] = round(time.time() - t, 1)
        if a.verify_merge:
            t = time.time()
            log("verifying merge against PEFT on CPU")
            verify_info = verify_merge(repo, snapshot, adapter, merged_dir)
            times["verify_merge_s"] = round(time.time() - t, 1)
            log(f"merge ok {verify_info}")
        src = merged_dir
    else:                                     # same pipeline, no merge: weights hard-linked
        stage(snapshot, merged_dir, weights=True)
        src = merged_dir

    bf16 = work / f"{a.size}-{a.arm}.bf16.gguf"
    t = time.time()
    log("converting to bf16 GGUF")
    convert(src, bf16, llama_cpp)
    times["convert_s"] = round(time.time() - t, 1)
    bf16_info = gguf_summary(bf16, llama_cpp)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    n_layers = (cfg.get("text_config") or cfg)["num_hidden_layers"]
    if bf16_info["block_count"] != n_layers or bf16_info["blk_max"] != n_layers - 1:
        raise SystemExit(f"[q4] GGUF has {bf16_info['block_count']} blocks (max blk.{bf16_info['blk_max']}), "
                         f"model has {n_layers} layers: extra head exported? {bf16_info}")

    tmp = out / f"{name}.gguf.partial"
    t = time.time()
    log(f"quantizing to {QTYPE}")
    quantize(exe, bf16, tmp)
    times["quantize_s"] = round(time.time() - t, 1)
    q_info = gguf_summary(tmp, llama_cpp)
    if (q_info["file_type"] != QTYPE_ID or q_info["tensors"] != bf16_info["tensors"]
            or q_info["arch"] != bf16_info["arch"] or not q_info["has_chat_template"]):
        raise SystemExit(f"[q4] quantized file failed verification: bf16 {bf16_info} q4 {q_info}")
    tmp.replace(final)

    digest = sha256(final)
    (out / f"{name}.gguf.sha256").write_text(f"{digest}  {final.name}\n", encoding="utf-8")
    sizes = {"bf16_gguf_gb": round(bf16.stat().st_size / GiB, 2), "q4_gb": round(final.stat().st_size / GiB, 2),
             "merged_gb": round(dir_bytes(merged_dir, "*.safetensors") / GiB, 2) if adapter else None}
    if not a.keep:                         # nothing downstream reads the intermediates
        bf16.unlink()
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
    times["total_s"] = round(time.time() - t0, 1)
    manifest = {"name": name, "size": a.size, "arm": a.arm, "base_repo": repo, "base_snapshot": snapshot.name,
                "base_safetensors_gb": round(base_bytes / GiB, 2), "qtype": QTYPE, "sha256": digest,
                "gguf": q_info, "merge": merge_info, "verify_merge": verify_info, "sizes": sizes,
                "times": times, "tools": tool_versions(llama_cpp, exe), "host": platform.node(),
                "built": time.strftime("%Y-%m-%d %H:%M:%S"), "kept_intermediates": a.keep}
    (out / f"{name}.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"done {final} {sizes['q4_gb']} GB sha256 {digest[:16]} in {times['total_s']} s")


def compare(a) -> None:
    """Which tensors differ between two Q4 files of the same size (byte-level). Adapter arms
    should differ from base only in LoRA-targeted layers; everything else must be identical."""
    sys.path.insert(0, str(Path(a.llama_cpp) / "gguf-py"))
    from gguf import GGUFReader
    ra, rb = GGUFReader(a.a), GGUFReader(a.b)
    ta = {t.name: t for t in ra.tensors}
    tb = {t.name: t for t in rb.tensors}
    if set(ta) != set(tb):
        raise SystemExit(f"[q4] tensor sets differ: {sorted(set(ta) ^ set(tb))[:5]}")
    diff = sorted(n for n in ta if bytes(ta[n].data) != bytes(tb[n].data))
    kinds: dict[str, int] = {}
    for n in diff:
        key = n.split(".", 2)[-1] if n.startswith("blk.") else n
        kinds[key] = kinds.get(key, 0) + 1
    print(json.dumps({"tensors": len(ta), "differ": len(diff), "by_kind": kinds}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llama-cpp", default=os.environ.get("LLAMA_CPP", str(WIN_LLAMA_CPP)))
    if len(sys.argv) > 1 and sys.argv[1] == "compare":
        ap.add_argument("cmd")
        ap.add_argument("a")
        ap.add_argument("b")
        compare(ap.parse_args())
        return
    ap.add_argument("--size", required=True, choices=MODELS)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--adapters-root", default=str(GRPO))
    ap.add_argument("--quantize-exe", default=None)
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--verify-merge", action=argparse.BooleanOptionalAction, default=None,
                    help="CPU logits check vs PEFT (default: on for 0.8b, off for larger sizes)")
    ap.add_argument("--keep", action="store_true", help="keep merged + bf16 intermediates")
    a = ap.parse_args()
    if a.verify_merge is None:
        a.verify_merge = a.size == "0.8b"
    build(a)


if __name__ == "__main__":
    main()
